import argparse
import os
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

AI_MODEL_ROOT = Path(__file__).resolve().parent.parent
if str(AI_MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_MODEL_ROOT))

from models.cnn_bigru import ASLCNNBiGRU, ASLStaticCNNBiGRU  # noqa: E402
from models.features import POSE_INDICES, TARGET_FRAMES, normalize_frame_landmarks, resample_sequence  # noqa: E402

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

MODELS_DIR = Path(os.environ.get("SIGNCONNECT_MODELS_DIR", r"E:\SignConnectAI_Data\models"))
DEFAULT_WORD_MODEL = MODELS_DIR / "asl_cnn_bigru_3343.pth"
FAST_50_WORD_MODEL = MODELS_DIR / "asl_cnn_bigru_realtime.pth"
DEFAULT_STATIC_MODEL = MODELS_DIR / "asl_static_36.pth"

HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker_lite.task"
SWAP_HANDEDNESS = True


def center_crop_4_3(frame: np.ndarray) -> np.ndarray:
    """Keep 4:3 proportions to match training videos."""
    h, w = frame.shape[:2]
    target_ratio = 4.0 / 3.0
    curr_ratio = w / max(1, h)
    if curr_ratio > target_ratio + 0.02:
        new_w = int(round(h * target_ratio))
        x0 = (w - new_w) // 2
        return frame[:, x0 : x0 + new_w]
    if curr_ratio < target_ratio - 0.02:
        new_h = int(round(w / target_ratio))
        y0 = (h - new_h) // 2
        return frame[y0 : y0 + new_h, :]
    return frame


def create_detectors(use_gpu: bool = True):
    """Create MediaPipe Hand + Pose detectors (GPU with CPU fallback)."""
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
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.35,
                    min_hand_presence_confidence=0.35,
                    min_tracking_confidence=0.35,
                )
            )
            pose_det = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=python.BaseOptions(model_asset_path=str(POSE_MODEL_PATH), delegate=delegate),
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=1,
                    min_pose_detection_confidence=0.35,
                    min_pose_presence_confidence=0.35,
                    min_tracking_confidence=0.35,
                )
            )
            return hand_det, pose_det
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not initialize MediaPipe: {last_err}")


def normalize_hand_21(pts: np.ndarray) -> np.ndarray:
    """Wrist-centered, hand-scale-normalized (21, 3) handshape for A-Z and 0-9."""
    rel = pts - pts[0:1, :]
    scale = max(float(np.linalg.norm(rel[9, :2])), 0.04)
    return np.clip(rel / scale, -4.0, 4.0).astype(np.float32)


def extract_live_features(frame: np.ndarray, hand_det, pose_det, ts_ms: int):
    """Extract both 162-dim word landmarks and 21-point wrist-relative static handshape."""
    flipped = cv2.flip(center_crop_4_3(frame), 1)
    rgb = cv2.cvtColor(cv2.resize(flipped, (320, 240)), cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    hand_res = hand_det.detect_for_video(mp_img, ts_ms)
    pose_res = pose_det.detect_for_video(mp_img, ts_ms)

    left_xyz, right_xyz = None, None
    primary_hand_raw = None
    if hand_res.hand_landmarks and hand_res.handedness:
        for lms, cats in zip(hand_res.hand_landmarks, hand_res.handedness):
            if not cats or len(lms) != 21:
                continue
            side = cats[0].category_name.lower()
            if SWAP_HANDEDNESS:
                side = "right" if side == "left" else ("left" if side == "right" else side)
            arr = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
            if primary_hand_raw is None:
                primary_hand_raw = arr
            if side == "left" and left_xyz is None:
                left_xyz = arr
            elif side == "right" and right_xyz is None:
                right_xyz = arr

    pose_xyz = None
    pose_detected = False
    if pose_res.pose_landmarks:
        plms = pose_res.pose_landmarks[0]
        pose_xyz = np.array([[plms[idx].x, plms[idx].y, plms[idx].z] for idx in POSE_INDICES], dtype=np.float32)
        pose_detected = True

    feat_162 = normalize_frame_landmarks(left_xyz, right_xyz, pose_xyz)
    static_21 = normalize_hand_21(primary_hand_raw) if primary_hand_raw is not None else None
    wrist_xy = primary_hand_raw[0, :2] if primary_hand_raw is not None else None
    return flipped, feat_162, static_21, wrist_xy, pose_detected, hand_res


def predict_word_probs(raw_frames, model: ASLCNNBiGRU, device: torch.device) -> np.ndarray | None:
    seq = np.asarray(raw_frames, dtype=np.float32)
    if len(seq) < 10:
        return None
    if len(seq) >= 30:
        lo = int(len(seq) * 0.05)
        hi = max(lo + 1, int(len(seq) * 0.95))
        seq = seq[lo:hi]
    if len(seq) > 24:
        seq = seq[np.linspace(0, len(seq) - 1, 24).astype(int)]
    if int(np.sum((seq[:, 159] > 0.5) | (seq[:, 160] > 0.5))) < 3:
        return None

    resampled = resample_sequence(seq, target_frames=TARGET_FRAMES)
    x = torch.from_numpy(resampled).unsqueeze(0).to(device)
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)
        return torch.softmax(logits.float(), dim=-1)[0].cpu().numpy()


def predict_static_probs(pts_21: np.ndarray, model: ASLStaticCNNBiGRU, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(pts_21).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        return torch.softmax(logits.float(), dim=-1)[0].cpu().numpy()


def probs_to_topk(probs: np.ndarray, classes: list[str], topk: int = 3) -> list[tuple[str, float]]:
    idxs = np.argsort(-probs)[:topk]
    return [(classes[int(i)], float(probs[int(i)]) * 100.0) for i in idxs]


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time ASL Sign Recognition (Words + Digits 0-9 + Letters A-Z).")
    parser.add_argument("--word-model", type=Path, default=DEFAULT_WORD_MODEL)
    parser.add_argument("--words-50", action="store_true", help="Use fast 50-word WLASL+ASL Citizen model.")
    parser.add_argument("--static-model", type=Path, default=DEFAULT_STATIC_MODEL)
    parser.add_argument("--mode", choices=("auto", "static", "words"), default="auto")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", help="Force CPU for MediaPipe instead of GPU.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    word_path = FAST_50_WORD_MODEL if args.words_50 else args.word_model
    w_ckpt = torch.load(word_path, map_location=device, weights_only=False)
    word_classes = w_ckpt["classes"]
    word_model = ASLCNNBiGRU(num_classes=len(word_classes)).to(device)
    word_model.load_state_dict(w_ckpt["model_state_dict"], strict=True)
    word_model.eval()

    s_ckpt = torch.load(args.static_model, map_location=device, weights_only=False)
    static_classes = s_ckpt["classes"]
    static_model = ASLStaticCNNBiGRU(num_classes=len(static_classes)).to(device)
    static_model.load_state_dict(s_ckpt["model_state_dict"], strict=True)
    static_model.eval()

    print(f"Loaded Words ({len(word_classes)}) + Letters/Digits ({len(static_classes)}) on {device}")
    print("Keys: [1] Auto (Words + A-Z + 0-9) | [2] Letters & Digits | [3] Words | [Q] Quit")

    hand_det, pose_det = create_detectors(use_gpu=not args.cpu)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    mode = args.mode
    word_buf: deque[tuple[float, np.ndarray]] = deque()
    wrist_buf: deque[tuple[float, np.ndarray]] = deque()
    smooth_word_probs: np.ndarray | None = None
    smooth_static_probs: np.ndarray | None = None
    top_preds: list[tuple[str, float]] = []
    last_pred_t = 0.0
    last_hand_t = 0.0
    t0 = time.monotonic()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now = time.monotonic()
            ts_ms = int((now - t0) * 1000) + 1
            display, feat_162, static_21, wrist_xy, pose_detected, hand_res = extract_live_features(
                frame, hand_det, pose_det, ts_ms
            )
            hands_visible = (feat_162[159] > 0.5) or (feat_162[160] > 0.5)

            h, w, _ = display.shape
            if hand_res.hand_landmarks:
                for lms in hand_res.hand_landmarks:
                    pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
                    for start, end in HAND_CONNECTIONS:
                        cv2.line(display, pts[start], pts[end], (0, 255, 0), 2)
                    for px, py in pts:
                        cv2.circle(display, (px, py), 4, (0, 255, 0), -1)

            word_buf.append((now, feat_162))
            while word_buf and (now - word_buf[0][0]) > 2.0:
                word_buf.popleft()

            if wrist_xy is not None:
                wrist_buf.append((now, wrist_xy))
            while wrist_buf and (now - wrist_buf[0][0]) > 0.8:
                wrist_buf.popleft()

            if hands_visible:
                last_hand_t = now
            elif (now - last_hand_t) > 0.8:
                smooth_word_probs = None
                smooth_static_probs = None

            # Measure spatial wrist travel span over 0.8s; prioritize ASL Citizen + WLASL Words
            wrist_span = 0.0
            if len(wrist_buf) >= 5:
                pts = np.asarray([p for _, p in wrist_buf], dtype=np.float32)
                wrist_span = float(np.max(np.ptp(pts, axis=0)))

            if hands_visible and (now - last_pred_t) >= 0.20:
                # Primary focus: ASL Citizen + WLASL words.
                # Route to static A-Z/0-9 only when user selects static mode, or hand is clearly held still with high static confidence.
                used_static = False
                if mode == "static" and static_21 is not None:
                    probs = predict_static_probs(static_21, static_model, device)
                    smooth_static_probs = probs if smooth_static_probs is None else (0.55 * probs + 0.45 * smooth_static_probs)
                    smooth_word_probs = None
                    top_preds = probs_to_topk(smooth_static_probs, static_classes, topk=3)
                    last_pred_t = now
                    used_static = True
                elif mode == "auto" and static_21 is not None and (not pose_detected or (len(wrist_buf) >= 8 and wrist_span < 0.025)):
                    s_probs = predict_static_probs(static_21, static_model, device)
                    if float(np.max(s_probs)) >= 0.90:
                        smooth_static_probs = s_probs if smooth_static_probs is None else (0.55 * s_probs + 0.45 * smooth_static_probs)
                        smooth_word_probs = None
                        top_preds = probs_to_topk(smooth_static_probs, static_classes, topk=3)
                        last_pred_t = now
                        used_static = True

                if not used_static and len(word_buf) >= 12:
                    probs = predict_word_probs([item[1] for item in word_buf], word_model, device)
                    if probs is not None:
                        smooth_word_probs = probs if smooth_word_probs is None else (0.60 * probs + 0.40 * smooth_word_probs)
                        smooth_static_probs = None
                        top_preds = probs_to_topk(smooth_word_probs, word_classes, topk=3)
                        last_pred_t = now

            if top_preds:
                y_off = 35
                for rank, (gloss, conf) in enumerate(top_preds, start=1):
                    color = (0, 255, 180) if rank == 1 else (220, 220, 220)
                    cv2.putText(
                        display,
                        f"{rank}. {gloss}: {conf:.1f}%",
                        (18, y_off),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.85 if rank == 1 else 0.75,
                        color,
                        2,
                    )
                    y_off += 34
            else:
                cv2.putText(
                    display,
                    "Show hands to predict (Q to quit)",
                    (18, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 220, 100),
                    2,
                )

            cv2.imshow("SignConnect AI - ASL Recognition (Q to quit)", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("1"):
                mode = "auto"
            elif key == ord("2"):
                mode = "static"
            elif key == ord("3"):
                mode = "words"
    finally:
        cap.release()
        cv2.destroyAllWindows()
        hand_det.close()
        pose_det.close()


if __name__ == "__main__":
    main()
