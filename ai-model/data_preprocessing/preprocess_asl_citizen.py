import argparse
import atexit
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Suppress verbose C++/TFLite logs in worker processes
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tqdm import tqdm

AI_MODEL_ROOT = Path(__file__).resolve().parent.parent
if str(AI_MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_MODEL_ROOT))

from models.features import (  # noqa: E402
    FEATURE_LAYOUT,
    POSE_INDICES,
    RAW_FEATURE_COUNT,
    TARGET_FRAMES,
    normalize_frame_landmarks,
    resample_sequence,
)

DATASET_ROOT = Path(r"E:\SignConnectAI_Data\datasets\ASL_Citizen_Full\ASL_Citizen")
HAND_MODEL_PATH = Path(r"E:\SignConnectAI_Data\models\hand_landmarker.task")
POSE_MODEL_PATH = Path(r"E:\SignConnectAI_Data\models\pose_landmarker_lite.task")
OUTPUT_ROOT = Path(r"E:\SignConnectAI_Data\processed\sequences")
WORK_ROOT = OUTPUT_ROOT / "asl_citizen_full_162_work"
FINAL_NPZ_PATH = OUTPUT_ROOT / "asl_citizen_full_2731_162features.npz"

SPLITS = ("train", "val", "test")
SWAP_HANDEDNESS = True
CONFIDENCE = 0.35

_HAND_DETECTOR = None
_POSE_DETECTOR = None
_SAMPLE_FRAMES = 24
_TIMESTAMP_COUNTER = 0


def _close_detectors() -> None:
    global _HAND_DETECTOR, _POSE_DETECTOR
    if _HAND_DETECTOR is not None:
        _HAND_DETECTOR.close()
        _HAND_DETECTOR = None
    if _POSE_DETECTOR is not None:
        _POSE_DETECTOR.close()
        _POSE_DETECTOR = None


def init_worker(delegate_mode: str, sample_frames: int) -> None:
    global _HAND_DETECTOR, _POSE_DETECTOR, _SAMPLE_FRAMES, _TIMESTAMP_COUNTER
    cv2.setNumThreads(1)
    _SAMPLE_FRAMES = sample_frames
    _TIMESTAMP_COUNTER = os.getpid() * 10_000_000

    delegate = (
        python.BaseOptions.Delegate.GPU
        if delegate_mode == "gpu"
        else python.BaseOptions.Delegate.CPU
    )

    _HAND_DETECTOR = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(HAND_MODEL_PATH),
                delegate=delegate,
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=CONFIDENCE,
            min_hand_presence_confidence=CONFIDENCE,
            min_tracking_confidence=CONFIDENCE,
        )
    )
    _POSE_DETECTOR = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(POSE_MODEL_PATH),
                delegate=delegate,
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=CONFIDENCE,
            min_pose_presence_confidence=CONFIDENCE,
            min_tracking_confidence=CONFIDENCE,
        )
    )
    atexit.register(_close_detectors)


def _extract_frame_features(frame: np.ndarray) -> np.ndarray:
    global _TIMESTAMP_COUNTER
    _TIMESTAMP_COUNTER += 33

    resized = cv2.resize(cv2.flip(frame, 1), (320, 240))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    hand_res = _HAND_DETECTOR.detect_for_video(mp_img, _TIMESTAMP_COUNTER)
    pose_res = _POSE_DETECTOR.detect_for_video(mp_img, _TIMESTAMP_COUNTER)

    left_xyz = None
    right_xyz = None
    if hand_res.hand_landmarks and hand_res.handedness:
        for lms, cats in zip(hand_res.hand_landmarks, hand_res.handedness):
            if not cats or len(lms) != 21:
                continue
            side = cats[0].category_name.lower()
            if SWAP_HANDEDNESS:
                side = "right" if side == "left" else ("left" if side == "right" else side)
            arr = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
            if side == "left" and left_xyz is None:
                left_xyz = arr
            elif side == "right" and right_xyz is None:
                right_xyz = arr

    pose_xyz = None
    if pose_res.pose_landmarks and len(pose_res.pose_landmarks) > 0:
        plms = pose_res.pose_landmarks[0]
        pose_xyz = np.array(
            [[plms[idx].x, plms[idx].y, plms[idx].z] for idx in POSE_INDICES],
            dtype=np.float32,
        )

    return normalize_frame_landmarks(left_xyz, right_xyz, pose_xyz)


def process_video_worker(job: tuple[int, str]) -> tuple[int, np.ndarray | None, str]:
    index, video_path = job
    if not video_path:
        return index, None, "Video path not found"

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return index, None, "Cannot open video"

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return index, None, "Invalid frame count"

        # Trim dead 6% margins if video has enough frames, otherwise read all
        if total_frames >= 30:
            lo = int(total_frames * 0.06)
            hi = max(lo + 1, int(total_frames * 0.94))
        else:
            lo, hi = 0, total_frames - 1

        sample_count = min(_SAMPLE_FRAMES, max(1, hi - lo + 1))
        indices = set(np.unique(np.linspace(lo, min(total_frames - 1, hi), sample_count).astype(int)).tolist())

        seq = []
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx in indices:
                seq.append(_extract_frame_features(frame))
            if frame_idx >= hi:
                break
            frame_idx += 1

        if not seq:
            return index, None, "No readable frames"

        arr = np.asarray(seq, dtype=np.float32)
        resampled = resample_sequence(arr, target_frames=TARGET_FRAMES)
        if not np.isfinite(resampled).all():
            return index, None, "Non-finite values"

        return index, resampled.astype(np.float16), ""
    except Exception as exc:
        return index, None, str(exc)
    finally:
        cap.release()


def load_splits() -> dict[str, pd.DataFrame]:
    split_root = DATASET_ROOT / "splits"
    splits = {}
    for split in SPLITS:
        path = split_root / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        df["Gloss"] = df["Gloss"].astype(str).str.strip()
        splits[split] = df.reset_index(drop=True)
    return splits


def build_video_index() -> dict[str, str]:
    video_root = DATASET_ROOT / "videos"
    index = {}
    for root, _, files in os.walk(video_root):
        for fname in files:
            if fname.lower().endswith(".mp4"):
                index[fname.lower()] = os.path.join(root, fname)
    return index


def open_memmaps(split: str, count: int):
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    x_path = WORK_ROOT / f"X_{split}.npy"
    y_path = WORK_ROOT / f"y_{split}.npy"
    done_path = WORK_ROOT / f"done_{split}.npy"
    shape = (count, TARGET_FRAMES, RAW_FEATURE_COUNT)

    if x_path.exists() and y_path.exists() and done_path.exists():
        X = np.load(x_path, mmap_mode="r+")
        y = np.load(y_path, mmap_mode="r+")
        done = np.load(done_path, mmap_mode="r+")
        if X.shape != shape or y.shape != (count,) or done.shape != (count,):
            raise RuntimeError(f"Checkpoint shape mismatch for {split}: {X.shape} vs {shape}")
        return X, y, done

    X = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float16, shape=shape)
    y = np.lib.format.open_memmap(y_path, mode="w+", dtype=np.int64, shape=(count,))
    done = np.lib.format.open_memmap(done_path, mode="w+", dtype=np.uint8, shape=(count,))
    done[:] = 0
    done.flush()
    return X, y, done


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract normalized Hand+Pose landmarks for ASL Citizen.")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel worker processes.")
    parser.add_argument("--delegate", choices=("cpu", "gpu"), default="cpu", help="MediaPipe inference delegate.")
    parser.add_argument("--sample-frames", type=int, default=24, help="Frames sampled per video before resampling.")
    parser.add_argument("--batch-size", type=int, default=256, help="Checkpoint flush batch size.")
    args = parser.parse_args()

    t0 = time.time()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)

    split_data = load_splits()
    classes = sorted(set().union(*[set(df["Gloss"].unique()) for df in split_data.values()]))
    class_to_id = {name: i for i, name in enumerate(classes)}
    video_index = build_video_index()

    print("=" * 70)
    print("ASL CITIZEN FULL PREPROCESSING (162 NORMALIZED HAND + POSE FEATURES)")
    print("=" * 70)
    print(f"Classes: {len(classes)} | Indexed videos: {len(video_index)}")
    print(f"Workers: {args.workers} | Delegate: {args.delegate} | Sample frames: {args.sample_frames} -> {TARGET_FRAMES}")

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(args.delegate, args.sample_frames),
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        for split in SPLITS:
            df = split_data[split]
            X, y, done = open_memmaps(split, len(df))
            pending = np.flatnonzero(done[:] == 0).tolist()
            print(f"\n[{split.upper()}] Total: {len(df)} | Pending: {len(pending)} | Done: {int((done[:] == 1).sum())}")

            if not pending:
                continue

            jobs = []
            for idx in pending:
                fname = Path(str(df.iloc[idx]["Video file"]).replace("\\", "/")).name
                jobs.append((idx, video_index.get(fname.lower(), "")))

            failed_log = []
            processed = 0
            pbar = tqdm(
                executor.map(process_video_worker, jobs, chunksize=4),
                total=len(jobs),
                desc=f"Extracting {split}",
                smoothing=0.05,
                mininterval=10.0,
                file=sys.stdout,
            )
            for idx, seq, err in pbar:
                gloss = str(df.iloc[idx]["Gloss"]).strip()
                label = class_to_id[gloss]
                if seq is not None:
                    X[idx] = seq
                    y[idx] = label
                    done[idx] = 1
                else:
                    y[idx] = label
                    done[idx] = 2
                    failed_log.append((idx, str(df.iloc[idx]["Video file"]), gloss, err))

                processed += 1
                if processed % args.batch_size == 0:
                    X.flush()
                    y.flush()
                    done.flush()

            X.flush()
            y.flush()
            done.flush()

            if failed_log:
                fail_path = WORK_ROOT / f"failed_{split}.csv"
                pd.DataFrame(failed_log, columns=["index", "video_file", "gloss", "error"]).to_csv(fail_path, index=False)
                print(f"[{split.upper()}] Warning: {len(failed_log)} videos failed (logged to {fail_path}).")

    print("\nAssembling final NPZ archive...")
    arrays = {
        "classes": np.asarray(classes, dtype=str),
        "feature_layout": np.asarray(FEATURE_LAYOUT),
        "target_frames": np.asarray(TARGET_FRAMES, dtype=np.int64),
        "pose_indices": np.asarray(POSE_INDICES, dtype=np.int64),
    }

    for split in SPLITS:
        X = np.load(WORK_ROOT / f"X_{split}.npy", mmap_mode="r")
        y = np.load(WORK_ROOT / f"y_{split}.npy", mmap_mode="r")
        done = np.load(WORK_ROOT / f"done_{split}.npy", mmap_mode="r")
        valid_mask = done[:] == 1
        arrays[f"X_{split}"] = np.asarray(X[valid_mask], dtype=np.float16)
        arrays[f"y_{split}"] = np.asarray(y[valid_mask], dtype=np.int64)
        print(f"  {split.upper()}: valid={int(valid_mask.sum())} / {len(done)} -> shape {arrays[f'X_{split}'].shape}")

    tmp_path = FINAL_NPZ_PATH.with_name(FINAL_NPZ_PATH.stem + "_building.npz")
    np.savez(tmp_path, **arrays)
    os.replace(tmp_path, FINAL_NPZ_PATH)

    elapsed_min = (time.time() - t0) / 60.0
    print(f"\nSaved dataset: {FINAL_NPZ_PATH} ({FINAL_NPZ_PATH.stat().st_size / (1024**3):.2f} GB) in {elapsed_min:.1f} min")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
