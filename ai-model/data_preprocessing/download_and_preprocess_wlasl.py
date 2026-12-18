import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from huggingface_hub import hf_hub_download, snapshot_download
from tqdm import tqdm

AI_MODEL_ROOT = Path(__file__).resolve().parent.parent
if str(AI_MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_MODEL_ROOT))

from data_preprocessing.preprocess_asl_citizen import init_worker, process_video_worker  # noqa: E402
from models.features import FEATURE_LAYOUT, POSE_INDICES, RAW_FEATURE_COUNT, TARGET_FRAMES  # noqa: E402

WLASL_ROOT = Path(r"E:\SignConnectAI_Data\datasets\WLASL")
WORK_ROOT = Path(r"E:\SignConnectAI_Data\processed\sequences\wlasl_full_162_work")
OUTPUT_NPZ = Path(r"E:\SignConnectAI_Data\processed\sequences\wlasl_full_2000_162features.npz")


def normalize_gloss(gloss: str) -> str:
    return gloss.strip().upper().replace(" ", "")


def download_full_wlasl() -> list[tuple[str, str]]:
    WLASL_ROOT.mkdir(parents=True, exist_ok=True)
    samples_json = WLASL_ROOT / "samples.json"
    if not samples_json.exists():
        hf_hub_download(repo_id="Voxel51/WLASL", filename="samples.json", repo_type="dataset", local_dir=str(WLASL_ROOT))

    with open(samples_json, "r", encoding="utf-8") as f:
        samples = json.load(f)["samples"]

    missing = [s["filepath"] for s in samples if not (WLASL_ROOT / s["filepath"]).exists()]
    print(f"WLASL total clips: {len(samples)} | Already on disk: {len(samples) - len(missing)} | To download: {len(missing)}")

    if missing:
        if len(missing) > 2500:
            print("Downloading remaining WLASL MP4 files from HuggingFace (Voxel51/WLASL)...")
            try:
                snapshot_download(
                    repo_id="Voxel51/WLASL",
                    repo_type="dataset",
                    local_dir=str(WLASL_ROOT),
                    allow_patterns=["samples.json", "data/*.mp4", "data/**/*.mp4"],
                    max_workers=6,
                )
            except Exception as exc:
                print(f"snapshot_download interrupted ({exc}); resuming missing files individually...")

        still_missing = [s["filepath"] for s in samples if not (WLASL_ROOT / s["filepath"]).exists()]
        if still_missing:
            print(f"Downloading {len(still_missing)} remaining files with retries...")

            def _dl(fp: str):
                for attempt in range(5):
                    try:
                        hf_hub_download(repo_id="Voxel51/WLASL", filename=fp, repo_type="dataset", local_dir=str(WLASL_ROOT))
                        return fp, True
                    except Exception:
                        time.sleep(1.5 * (attempt + 1))
                return fp, False

            with ThreadPoolExecutor(max_workers=4) as tex:
                results = list(
                    tqdm(
                        tex.map(_dl, still_missing),
                        total=len(still_missing),
                        desc="Downloading missing",
                        mininterval=5.0,
                        file=sys.stdout,
                    )
                )
            failed_dl = sum(1 for _, ok in results if not ok)
            if failed_dl:
                print(f"Warning: {failed_dl} files could not be downloaded after retries.")

    records = []
    for s in samples:
        vp = WLASL_ROOT / s["filepath"]
        if vp.exists():
            records.append((str(vp), normalize_gloss(s["gloss"]["label"])))
    print(f"Verified WLASL videos on disk: {len(records)} / {len(samples)}")
    return records


def split_per_class(X: np.ndarray, y: np.ndarray, seed: int = 42):
    rng = np.random.default_rng(seed)
    tr_idx, va_idx, te_idx = [], [], []
    for cls_id in np.unique(y):
        idxs = np.flatnonzero(y == cls_id)
        rng.shuffle(idxs)
        n = len(idxs)
        if n >= 5:
            n_val = max(1, int(round(n * 0.1)))
            n_test = max(1, int(round(n * 0.1)))
            va_idx.extend(idxs[:n_val].tolist())
            te_idx.extend(idxs[n_val : n_val + n_test].tolist())
            tr_idx.extend(idxs[n_val + n_test :].tolist())
        elif n >= 3:
            va_idx.append(int(idxs[0]))
            te_idx.append(int(idxs[1]))
            tr_idx.extend(idxs[2:].tolist())
        elif n == 2:
            te_idx.append(int(idxs[0]))
            tr_idx.append(int(idxs[1]))
        else:
            tr_idx.extend(idxs.tolist())
    return (X[tr_idx], y[tr_idx]), (X[va_idx], y[va_idx]), (X[te_idx], y[te_idx])


def main() -> None:
    t0 = time.time()
    records = download_full_wlasl()

    classes = sorted({g for _, g in records})
    class_to_id = {g: i for i, g in enumerate(classes)}
    count = len(records)

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    x_path = WORK_ROOT / "X_all.npy"
    y_path = WORK_ROOT / "y_all.npy"
    done_path = WORK_ROOT / "done_all.npy"
    shape = (count, TARGET_FRAMES, RAW_FEATURE_COUNT)

    if x_path.exists() and y_path.exists() and done_path.exists():
        X_mm = np.load(x_path, mmap_mode="r+")
        y_mm = np.load(y_path, mmap_mode="r+")
        done_mm = np.load(done_path, mmap_mode="r+")
        if X_mm.shape != shape:
            raise RuntimeError(f"Checkpoint shape mismatch: {X_mm.shape} vs {shape}")
    else:
        X_mm = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float16, shape=shape)
        y_mm = np.lib.format.open_memmap(y_path, mode="w+", dtype=np.int64, shape=(count,))
        done_mm = np.lib.format.open_memmap(done_path, mode="w+", dtype=np.uint8, shape=(count,))
        done_mm[:] = 0
        done_mm.flush()

    pending = np.flatnonzero(done_mm[:] == 0).tolist()
    print(f"Extracting 162-dim Hand+Pose features: {len(pending)} pending / {count} total ({len(classes)} classes)")

    if pending:
        jobs = [(idx, records[idx][0]) for idx in pending]
        with ProcessPoolExecutor(
            max_workers=10,
            initializer=init_worker,
            initargs=("cpu", 24),
            mp_context=multiprocessing.get_context("spawn"),
        ) as ex:
            processed = 0
            for idx, seq, _ in tqdm(
                ex.map(process_video_worker, jobs, chunksize=4),
                total=len(jobs),
                desc="Extracting WLASL",
                mininterval=10.0,
                file=sys.stdout,
            ):
                lbl = class_to_id[records[idx][1]]
                if seq is not None:
                    X_mm[idx] = seq
                    y_mm[idx] = lbl
                    done_mm[idx] = 1
                else:
                    y_mm[idx] = lbl
                    done_mm[idx] = 2
                processed += 1
                if processed % 256 == 0:
                    X_mm.flush()
                    y_mm.flush()
                    done_mm.flush()
            X_mm.flush()
            y_mm.flush()
            done_mm.flush()

    valid_mask = done_mm[:] == 1
    X_valid = np.asarray(X_mm[valid_mask], dtype=np.float16)
    y_valid = np.asarray(y_mm[valid_mask], dtype=np.int64)
    print(f"WLASL extraction complete: {len(X_valid)} / {count} valid videos")

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_per_class(X_valid, y_valid)
    OUTPUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUTPUT_NPZ,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        classes=np.asarray(classes, dtype=str),
        feature_layout=np.asarray(FEATURE_LAYOUT),
        target_frames=np.asarray(TARGET_FRAMES, dtype=np.int64),
        pose_indices=np.asarray(POSE_INDICES, dtype=np.int64),
    )
    print(f"Saved {OUTPUT_NPZ} ({OUTPUT_NPZ.stat().st_size / (1024**2):.1f} MB) in {(time.time() - t0)/60:.1f} min | Train={X_train.shape} Val={X_val.shape} Test={X_test.shape}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
