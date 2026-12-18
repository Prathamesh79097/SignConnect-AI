import argparse
import asyncio
import concurrent.futures
import json
import os
import queue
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
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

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
    HAND_MODEL_PATH,
    POSE_MODEL_PATH,
    SWAP_HANDEDNESS,
    center_crop_4_3,
    normalize_hand_21,
    predict_static_probs,
    predict_word_probs,
    probs_to_topk,
)

DEFAULT_ORIGINS = {
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
}


def load_allowed_origins() -> set[str]:
    env_val = os.environ.get("SIGNCONNECT_ALLOWED_ORIGINS", "").strip()
    if not env_val:
        return set(DEFAULT_ORIGINS)
    origins = {item.strip().rstrip("/") for item in env_val.split(",") if item.strip()}
    return origins or set(DEFAULT_ORIGINS)


ALLOWED_ORIGINS = load_allowed_origins()


def create_stateless_detectors(use_gpu: bool = False):
    """Create stateless IMAGE-mode Hand + Pose detectors safe for multi-user pooling."""
    delegates = (
        [python.BaseOptions.Delegate.GPU, python.BaseOptions.Delegate.CPU]
        if use_gpu
        else [python.BaseOptions.Delegate.CPU]
    )
    last_err = None
    for delegate in delegates:
        try:
            hand_det = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL_PATH), delegate=delegate),
                    running_mode=vision.RunningMode.IMAGE,
                    num_hands=2,
                    min_hand_detection_confidence=0.35,
                    min_hand_presence_confidence=0.35,
                )
            )
            pose_det = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=python.BaseOptions(model_asset_path=str(POSE_MODEL_PATH), delegate=delegate),
                    running_mode=vision.RunningMode.IMAGE,
                    num_poses=1,
                    min_pose_detection_confidence=0.35,
                    min_pose_presence_confidence=0.35,
                )
            )
            return hand_det, pose_det
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not initialize MediaPipe: {last_err}")


class RecognitionSession:
    """Isolated per-client rolling buffers and smoothing state."""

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
        self.lock = threading.Lock()

    def reset(self) -> None:
        self.last_pose_xyz = None
        self.last_pose_detected = False
        self.word_buf.clear()
        self.wrist_buf.clear()
        self.smooth_word_probs = None
        self.smooth_static_probs = None
        self.top_preds = []
        self.active_source = "none"


class InferenceEngine:
    """Concurrent multi-user inference engine backed by a stateless MediaPipe worker pool and GPU models."""

    def __init__(
        self,
        word_model_path: Path,
        static_model_path: Path,
        workers: int = 4,
        max_sessions: int = 64,
        use_gpu_mediapipe: bool = False,
    ) -> None:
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

        self.workers = max(1, workers)
        self.max_sessions = max(1, max_sessions)
        self._detector_pool: queue.Queue = queue.Queue(maxsize=self.workers)
        for _ in range(self.workers):
            self._detector_pool.put(create_stateless_detectors(use_gpu=use_gpu_mediapipe))

        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.workers,
            thread_name_prefix="signconnect-worker",
        )
        self._torch_lock = threading.Lock()
        self._session_lock = threading.Lock()
        self.active_sessions = 0
        self._warmup()

    def _warmup(self) -> None:
        with torch.no_grad():
            dummy_word = torch.zeros((1, 48, 162), device=self.device)
            _ = self.word_model(dummy_word)
            dummy_static = torch.zeros((1, 21, 3), device=self.device)
            _ = self.static_model(dummy_static)

    def acquire_session_slot(self) -> bool:
        with self._session_lock:
            if self.active_sessions >= self.max_sessions:
                return False
            self.active_sessions += 1
            return True

    def release_session_slot(self) -> None:
        with self._session_lock:
            self.active_sessions = max(0, self.active_sessions - 1)

    def process_frame(self, jpeg_bytes: bytes, session: RecognitionSession) -> dict:
        t_start = time.perf_counter()
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"error": "Invalid image frame"}

        flipped = cv2.flip(center_crop_4_3(frame), 1)
        if flipped.shape[1] != 256 or flipped.shape[0] != 192:
            flipped = cv2.resize(flipped, (256, 192))
        rgb = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        with session.lock:
            session.frame_idx += 1
            run_pose = session.mode != "static" and (
                session.frame_idx % 4 == 1 or session.last_pose_xyz is None
            )

        det_pair = self._detector_pool.get()
        try:
            hand_det, pose_det = det_pair
            hand_res = hand_det.detect(mp_img)
            pose_res = pose_det.detect(mp_img) if run_pose else None
        finally:
            self._detector_pool.put(det_pair)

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

        hands_visible = bool(hand_res.hand_landmarks)
        hand_landmarks = [
            [[round(float(lm.x), 4), round(float(lm.y), 4)] for lm in lms]
            for lms in (hand_res.hand_landmarks or [])
        ]

        with session.lock:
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
                    with self._torch_lock:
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
                    with self._torch_lock:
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
                    seq_copy = [item[1] for item in session.word_buf]
                    with self._torch_lock:
                        probs = predict_word_probs(seq_copy, self.word_model, self.device)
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

            preds = [{"gloss": gloss, "confidence": round(conf, 1)} for gloss, conf in session.top_preds]
            mode_out = session.mode
            active_source_out = session.active_source if preds else "none"
            buf_len = len(session.word_buf)

        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        return {
            "hands_detected": hands_visible,
            "pose_detected": pose_detected,
            "mode": mode_out,
            "active_source": active_source_out,
            "model_name": (
                self.static_model_name if active_source_out == "static" else self.word_model_name
            ),
            "top_prediction": preds[0] if preds else None,
            "predictions": preds,
            "hand_landmarks": hand_landmarks,
            "buffer_frames": buf_len,
            "latency_ms": latency_ms,
        }


def _origin_allowed(origin: str) -> bool:
    if not origin:
        return True
    cleaned = origin.rstrip("/")
    return cleaned in ALLOWED_ORIGINS or "*" in ALLOWED_ORIGINS


def set_cors_headers(handler: tornado.web.RequestHandler) -> None:
    origin = handler.request.headers.get("Origin", "").rstrip("/")
    allow_origin = origin if (origin and _origin_allowed(origin)) else next(iter(ALLOWED_ORIGINS))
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
                    "workers": self.engine.workers,
                    "active_sessions": self.engine.active_sessions,
                    "max_sessions": self.engine.max_sessions,
                    "modes": ["auto", "words", "static"],
                }
            )
        )


class PredictWebSocketHandler(tornado.websocket.WebSocketHandler):
    def initialize(self, engine: InferenceEngine) -> None:
        self.engine = engine
        self.session = RecognitionSession()
        self._processing = False
        self._closed = False
        self._slot_held = False

    def check_origin(self, origin: str) -> bool:
        return _origin_allowed(origin)

    def open(self) -> None:
        if not self.engine.acquire_session_slot():
            self.close(code=1013, reason="Server busy; please retry shortly.")
            return
        self._slot_held = True
        self.session = RecognitionSession()
        self._processing = False
        self._closed = False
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

    async def on_message(self, message) -> None:
        if self._closed:
            return
        if isinstance(message, bytes):
            if self._processing:
                return
            self._processing = True
            try:
                loop = tornado.ioloop.IOLoop.current()
                result = await loop.run_in_executor(
                    self.engine.executor,
                    self.engine.process_frame,
                    message,
                    self.session,
                )
                if not self._closed:
                    self.write_message(json.dumps(result))
            except tornado.websocket.WebSocketClosedError:
                self._closed = True
            finally:
                self._processing = False
            return

        try:
            payload = json.loads(message)
        except Exception:
            return

        with self.session.lock:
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
                if not self._closed:
                    self.write_message(json.dumps({"type": "mode_updated", "mode": self.session.mode}))

    def on_close(self) -> None:
        self._closed = True
        if self._slot_held:
            self.engine.release_session_slot()
            self._slot_held = False


def main() -> None:
    parser = argparse.ArgumentParser(description="SignConnect AI Multi-User WebSocket/HTTP Server.")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--word-model", type=Path, default=DEFAULT_WORD_MODEL)
    parser.add_argument("--words-50", action="store_true")
    parser.add_argument("--static-model", type=Path, default=DEFAULT_STATIC_MODEL)
    parser.add_argument("--workers", type=int, default=4, help="Parallel stateless MediaPipe worker count.")
    parser.add_argument("--max-sessions", type=int, default=64, help="Max concurrent WebSocket sessions.")
    parser.add_argument("--mediapipe-gpu", action="store_true", help="Use GPU delegate for MediaPipe (CPU IMAGE pool is recommended for multi-user).")
    parser.add_argument("--cpu", action="store_true", help="Alias kept for compatibility (CPU IMAGE pool is default).")
    args = parser.parse_args()

    word_path = FAST_50_WORD_MODEL if args.words_50 else args.word_model
    engine = InferenceEngine(
        word_path,
        args.static_model,
        workers=args.workers,
        max_sessions=args.max_sessions,
        use_gpu_mediapipe=args.mediapipe_gpu and not args.cpu,
    )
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
        f"Workers={engine.workers} | MaxSessions={engine.max_sessions} | "
        f"Words={len(engine.word_classes)} ({engine.word_model_name}) | "
        f"Static={len(engine.static_classes)} ({engine.static_model_name}) | "
        f"Device={engine.device_name}"
    )
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    asyncio.set_event_loop(asyncio.new_event_loop())
    main()
