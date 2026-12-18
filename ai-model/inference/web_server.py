import argparse
import asyncio
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import tornado.ioloop
import tornado.web
import tornado.websocket

INFERENCE_DIR = Path(__file__).resolve().parent
AI_MODEL_ROOT = INFERENCE_DIR.parent
if str(INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(INFERENCE_DIR))
if str(AI_MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_MODEL_ROOT))

from models.cnn_bigru import ASLCNNBiGRU, ASLStaticCNNBiGRU  # noqa: E402
from models.features import POSE_INDICES, normalize_frame_landmarks  # noqa: E402
from webcam_inference import (  # noqa: E402
    DEFAULT_STATIC_MODEL,
    DEFAULT_WORD_MODEL,
    FAST_50_WORD_MODEL,
    SWAP_HANDEDNESS,
    center_crop_4_3,
    create_detectors,
    normalize_hand_21,
    predict_static_probs,
    predict_word_probs,
    probs_to_topk,
)

ALLOWED_ORIGINS = {
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
}


class InferenceEngine:
    """Thread-safe GPU inference engine shared across web requests and WebSocket sessions."""

    def __init__(self, word_model_path: Path, static_model_path: Path, use_gpu: bool = True) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_name = (
            f"{self.device.type} ({torch.cuda.get_device_name(0)})"
            if self.device.type == "cuda"
            else "cpu"
        )

        w_ckpt = torch.load(word_model_path, map_location=self.device, weights_only=False)
        self.word_model_name = word_model_path.name
        self.word_classes = w_ckpt["classes"]
        self.word_model = ASLCNNBiGRU(num_classes=len(self.word_classes)).to(self.device)
        self.word_model.load_state_dict(w_ckpt["model_state_dict"], strict=True)
        self.word_model.eval()

        s_ckpt = torch.load(static_model_path, map_location=self.device, weights_only=False)
        self.static_model_name = static_model_path.name
        self.static_classes = s_ckpt["classes"]
        self.static_model = ASLStaticCNNBiGRU(num_classes=len(self.static_classes)).to(self.device)
        self.static_model.load_state_dict(s_ckpt["model_state_dict"], strict=True)
        self.static_model.eval()

        self.hand_det, self.pose_det = create_detectors(use_gpu=use_gpu)
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._last_ts = 0
        self._warmup()

    def _warmup(self) -> None:
        with torch.no_grad():
            dummy_word = torch.zeros((1, 48, 162), device=self.device)
            _ = self.word_model(dummy_word)
            dummy_static = torch.zeros((1, 21, 3), device=self.device)
            _ = self.static_model(dummy_static)

    def next_timestamp_ms(self) -> int:
        ts_ms = int((time.monotonic() - self._t0) * 1000) + 1
        if ts_ms <= self._last_ts:
            ts_ms = self._last_ts + 1
        self._last_ts = ts_ms
        return ts_ms

    def process_frame(self, jpeg_bytes: bytes, session: "RecognitionSession") -> dict:
        t_start = time.perf_counter()
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"error": "Invalid image frame"}

        session.frame_idx += 1
        run_pose = session.mode != "static" and (session.frame_idx % 4 == 1 or session.last_pose_xyz is None)

        with self._lock:
            ts_ms = self.next_timestamp_ms()
            flipped = cv2.flip(center_crop_4_3(frame), 1)
            if flipped.shape[1] != 256 or flipped.shape[0] != 192:
                flipped = cv2.resize(flipped, (256, 192))
            rgb = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            hand_res = self.hand_det.detect_for_video(mp_img, ts_ms)
            pose_res = self.pose_det.detect_for_video(mp_img, ts_ms) if run_pose else None

        left_xyz, right_xyz = None, None
        primary_hand_raw = None
        if hand_res.hand_landmarks and hand_res.handedness:
            for lms, cats in zip(hand_res.hand_landmarks, hand_res.handedness):
                if not cats or len(lms) != 21:
                    continue
                side = cats[0].category_name.lower()
                if SWAP_HANDEDNESS:
                    side = "right" if side == "left" else ("left" if side == "right" else side)
                arr_pts = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
                if primary_hand_raw is None:
                    primary_hand_raw = arr_pts
                if side == "left" and left_xyz is None:
                    left_xyz = arr_pts
                elif side == "right" and right_xyz is None:
                    right_xyz = arr_pts

        if pose_res is not None:
            if pose_res.pose_landmarks:
                plms = pose_res.pose_landmarks[0]
                session.last_pose_xyz = np.array(
                    [[plms[idx].x, plms[idx].y, plms[idx].z] for idx in POSE_INDICES],
                    dtype=np.float32,
                )
                session.last_pose_detected = True
            else:
                session.last_pose_xyz = None
                session.last_pose_detected = False

        pose_xyz = session.last_pose_xyz if session.mode != "static" else None
        pose_detected = session.last_pose_detected if session.mode != "static" else False

        feat_162 = normalize_frame_landmarks(left_xyz, right_xyz, pose_xyz)
        static_21 = normalize_hand_21(primary_hand_raw) if primary_hand_raw is not None else None
        wrist_xy = primary_hand_raw[0, :2] if primary_hand_raw is not None else None

        now = time.monotonic()
        hands_visible = bool(hand_res.hand_landmarks)
        hand_landmarks = [
            [[round(float(lm.x), 4), round(float(lm.y), 4)] for lm in lms]
            for lms in (hand_res.hand_landmarks or [])
        ]

        if hands_visible:
            session.last_hand_t = now
            session.word_buf.append((now, feat_162))
            if wrist_xy is not None:
                session.wrist_buf.append((now, wrist_xy))
        elif (now - session.last_hand_t) > 0.65:
            session.reset()

        while session.word_buf and (now - session.word_buf[0][0]) > 3.0:
            session.word_buf.popleft()
        while session.wrist_buf and (now - session.wrist_buf[0][0]) > 0.8:
            session.wrist_buf.popleft()

        wrist_span = 0.0
        if len(session.wrist_buf) >= 5:
            pts = np.asarray([p for _, p in session.wrist_buf], dtype=np.float32)
            wrist_span = float(np.max(np.ptp(pts, axis=0)))

        if hands_visible and (now - session.last_pred_t) >= 0.16:
            used_static = False
            mode = session.mode
            if mode == "static" and static_21 is not None:
                probs = predict_static_probs(static_21, self.static_model, self.device)
                session.smooth_static_probs = (
                    probs
                    if session.smooth_static_probs is None
                    else (0.55 * probs + 0.45 * session.smooth_static_probs)
                )
                session.smooth_word_probs = None
                session.top_preds = probs_to_topk(session.smooth_static_probs, self.static_classes, topk=3)
                session.active_source = "static"
                session.last_pred_t = now
                used_static = True
            elif (
                mode == "auto"
                and static_21 is not None
                and (not pose_detected or (len(session.wrist_buf) >= 8 and wrist_span < 0.025))
            ):
                s_probs = predict_static_probs(static_21, self.static_model, self.device)
                if float(np.max(s_probs)) >= 0.90:
                    session.smooth_static_probs = (
                        s_probs
                        if session.smooth_static_probs is None
                        else (0.55 * s_probs + 0.45 * session.smooth_static_probs)
                    )
                    session.smooth_word_probs = None
                    session.top_preds = probs_to_topk(session.smooth_static_probs, self.static_classes, topk=3)
                    session.active_source = "static"
                    session.last_pred_t = now
                    used_static = True

            if not used_static and mode in ("auto", "words") and len(session.word_buf) >= 10:
                probs = predict_word_probs([item[1] for item in session.word_buf], self.word_model, self.device)
                if probs is not None:
                    session.smooth_word_probs = (
                        probs
                        if session.smooth_word_probs is None
                        else (0.60 * probs + 0.40 * session.smooth_word_probs)
                    )
                    session.smooth_static_probs = None
                    session.top_preds = probs_to_topk(session.smooth_word_probs, self.word_classes, topk=3)
                    session.active_source = "words"
                    session.last_pred_t = now

        preds = [
            {"gloss": gloss, "confidence": round(conf, 1)}
            for gloss, conf in session.top_preds
        ]
        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

        return {
            "hands_detected": hands_visible,
            "pose_detected": pose_detected,
            "mode": session.mode,
            "active_source": session.active_source if preds else "none",
            "model_name": (
                self.static_model_name if session.active_source == "static" else self.word_model_name
            ),
            "top_prediction": preds[0] if preds else None,
            "predictions": preds,
            "hand_landmarks": hand_landmarks,
            "buffer_frames": len(session.word_buf),
            "latency_ms": latency_ms,
        }


class RecognitionSession:
    def __init__(self, mode: str = "auto") -> None:
        self.mode = mode
        self.frame_idx = 0
        self.last_pose_xyz: np.ndarray | None = None
        self.last_pose_detected = False
        self.word_buf: deque[tuple[float, np.ndarray]] = deque()
        self.wrist_buf: deque[tuple[float, np.ndarray]] = deque()
        self.smooth_word_probs: np.ndarray | None = None
        self.smooth_static_probs: np.ndarray | None = None
        self.top_preds: list[tuple[str, float]] = []
        self.active_source = "none"
        self.last_pred_t = 0.0
        self.last_hand_t = 0.0

    def reset(self) -> None:
        self.last_pose_xyz = None
        self.last_pose_detected = False
        self.word_buf.clear()
        self.wrist_buf.clear()
        self.smooth_word_probs = None
        self.smooth_static_probs = None
        self.top_preds = []
        self.active_source = "none"


def set_cors_headers(handler: tornado.web.RequestHandler) -> None:
    origin = handler.request.headers.get("Origin", "")
    allow_origin = origin if origin in ALLOWED_ORIGINS else "http://localhost:5173"
    handler.set_header("Access-Control-Allow-Origin", allow_origin)
    handler.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    handler.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization")


class HealthHandler(tornado.web.RequestHandler):
    def initialize(self, engine: InferenceEngine) -> None:
        self.engine = engine

    def set_default_headers(self) -> None:
        set_cors_headers(self)

    def options(self) -> None:
        self.set_status(204)
        self.finish()

    def get(self) -> None:
        self.set_header("Content-Type", "application/json")
        self.write(
            json.dumps(
                {
                    "status": "ok",
                    "device": self.engine.device_name,
                    "word_model": self.engine.word_model_name,
                    "word_classes": len(self.engine.word_classes),
                    "static_model": self.engine.static_model_name,
                    "static_classes": len(self.engine.static_classes),
                    "modes": ["auto", "words", "static"],
                }
            )
        )


class PredictWebSocketHandler(tornado.websocket.WebSocketHandler):
    def initialize(self, engine: InferenceEngine) -> None:
        self.engine = engine
        self.session = RecognitionSession()

    def check_origin(self, origin: str) -> bool:
        return True

    def open(self) -> None:
        self.session = RecognitionSession()
        self.write_message(
            json.dumps(
                {
                    "type": "ready",
                    "device": self.engine.device_name,
                    "word_model": self.engine.word_model_name,
                    "word_classes": len(self.engine.word_classes),
                    "static_model": self.engine.static_model_name,
                    "static_classes": len(self.engine.static_classes),
                }
            )
        )

    def on_message(self, message) -> None:
        if isinstance(message, bytes):
            result = self.engine.process_frame(message, self.session)
            self.write_message(json.dumps(result))
            return

        try:
            payload = json.loads(message)
        except Exception:
            return

        if payload.get("reset"):
            self.session.reset()
        mode = payload.get("mode")
        if mode in ("auto", "words", "static"):
            if mode != self.session.mode:
                self.session.mode = mode
                self.session.smooth_word_probs = None
                self.session.smooth_static_probs = None
                self.session.top_preds = []
                self.session.last_pred_t = 0.0
            self.write_message(json.dumps({"type": "mode_updated", "mode": self.session.mode}))


def main() -> None:
    parser = argparse.ArgumentParser(description="SignConnect AI WebSocket/HTTP Sign Recognition Server.")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--word-model", type=Path, default=DEFAULT_WORD_MODEL)
    parser.add_argument("--words-50", action="store_true")
    parser.add_argument("--static-model", type=Path, default=DEFAULT_STATIC_MODEL)
    parser.add_argument("--cpu", action="store_true", help="Force CPU delegate for MediaPipe instead of GPU.")
    args = parser.parse_args()

    word_path = FAST_50_WORD_MODEL if args.words_50 else args.word_model
    engine = InferenceEngine(word_path, args.static_model, use_gpu=not args.cpu)
    app = tornado.web.Application(
        [
            (r"/health", HealthHandler, dict(engine=engine)),
            (r"/ws/predict", PredictWebSocketHandler, dict(engine=engine)),
        ]
    )
    try:
        if args.host in ("localhost", "127.0.0.1", "::1"):
            app.listen(args.port, address="127.0.0.1")
            try:
                app.listen(args.port, address="::1")
            except OSError:
                pass
        else:
            app.listen(args.port, address=args.host)
    except OSError as exc:
        print(f"Port {args.port} is already in use ({exc}). Stop the existing process or pass --port <PORT>.")
        sys.exit(1)

    print(
        f"SignConnect AI Web Server listening on http://{args.host}:{args.port} | "
        f"Words={len(engine.word_classes)} ({engine.word_model_name}) | "
        f"Static={len(engine.static_classes)} ({engine.static_model_name}) | "
        f"Device={engine.device_name}"
    )
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    asyncio.set_event_loop(asyncio.new_event_loop())
    main()
