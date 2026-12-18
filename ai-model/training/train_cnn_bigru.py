import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

AI_MODEL_ROOT = Path(__file__).resolve().parent.parent
if str(AI_MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_MODEL_ROOT))

from models.cnn_bigru import ASLCNNBiGRU  # noqa: E402
from models.features import (  # noqa: E402
    FEATURE_LAYOUT,
    POSE_INDICES,
    RAW_FEATURE_COUNT,
    TARGET_FRAMES,
    augment_sequence_batch,
)

DEFAULT_DATA_FILE = Path(r"E:\SignConnectAI_Data\processed\sequences\asl_citizen_full_2731_162features.npz")
DEFAULT_MODEL_DIR = Path(r"E:\SignConnectAI_Data\models")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SequenceDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(labels).long()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.features[idx], self.labels[idx]


def temporal_warp_batch(x: torch.Tensor, prob: float = 0.65) -> torch.Tensor:
    """Random temporal speed/crop perturbation for signing-speed invariance."""
    if torch.rand(1, device=x.device).item() > prob:
        return x
    b, t, _ = x.shape
    ratio = float(torch.empty(1).uniform_(0.78, 0.96).item())
    crop_len = max(12, int(round(t * ratio)))
    start = int(torch.randint(0, max(1, t - crop_len + 1), (1,)).item())
    sub = x[:, start : start + crop_len, :].transpose(1, 2)  # (B, C, L)
    warped = F.interpolate(sub, size=t, mode="linear", align_corners=False).transpose(1, 2).contiguous()
    # Re-binarize visibility flags after interpolation
    warped[:, :, 159:162] = (warped[:, :, 159:162] > 0.5).float()
    return warped


def topk_correct(logits: torch.Tensor, targets: torch.Tensor, ks: tuple[int, ...] = (1, 5)) -> dict[int, int]:
    max_k = min(max(ks), logits.size(1))
    _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    return {k: int(correct[: min(k, max_k)].reshape(-1).sum().item()) for k in ks}


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    use_tta: bool = False,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    top1_hits = 0
    top5_hits = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True).float()
        y = y.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x)
            if use_tta:
                t = x.size(1)
                # Center 88% crop and shifted crops preserve handedness while stabilizing timing
                s1 = int(round(t * 0.06))
                e1 = t - s1
                c1 = F.interpolate(x[:, s1:e1, :].transpose(1, 2), size=t, mode="linear", align_corners=False).transpose(1, 2)
                c1[:, :, 159:162] = (c1[:, :, 159:162] > 0.5).float()
                logits = 0.6 * logits + 0.4 * model(c1)
            loss = criterion(logits, y)

        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        hits = topk_correct(logits, y, ks=(1, 5))
        top1_hits += hits[1]
        top5_hits += hits[5]

    return {
        "loss": total_loss / max(1, total_samples),
        "top1_acc": 100.0 * top1_hits / max(1, total_samples),
        "top5_acc": 100.0 * top5_hits / max(1, total_samples),
        "samples": total_samples,
    }


def filter_top_classes(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    classes: list[str],
    max_classes: int | None,
):
    if max_classes is None or max_classes >= len(classes):
        return X_train, y_train, X_val, y_val, X_test, y_test, classes

    counts = np.bincount(y_train, minlength=len(classes))
    keep_ids = sorted(np.argsort(-counts)[:max_classes].tolist())
    remap = {old_id: new_id for new_id, old_id in enumerate(keep_ids)}
    new_classes = [classes[i] for i in keep_ids]

    def _apply(X, y):
        mask = np.isin(y, keep_ids)
        return X[mask], np.array([remap[int(lbl)] for lbl in y[mask]], dtype=np.int64)

    X_train, y_train = _apply(X_train, y_train)
    X_val, y_val = _apply(X_val, y_val)
    X_test, y_test = _apply(X_test, y_test)
    return X_train, y_train, X_val, y_val, X_test, y_test, new_classes


def load_pretrained_backbone(
    model: ASLCNNBiGRU,
    ckpt_path: Path,
    device: torch.device,
    target_classes: list[str] | None = None,
) -> None:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    src_state = ckpt["model_state_dict"]
    dst_state = model.state_dict()
    loaded = []
    for k, v in src_state.items():
        if not k.startswith("classifier.") and k in dst_state and dst_state[k].shape == v.shape:
            dst_state[k] = v
            loaded.append(k)

    if target_classes is not None and "classes" in ckpt and "classifier.weight" in src_state and "classifier.weight" in dst_state:
        src_map = {c: i for i, c in enumerate(ckpt["classes"])}
        copied_cls = 0
        for new_i, cls_name in enumerate(target_classes):
            if cls_name in src_map:
                dst_state["classifier.weight"][new_i] = src_state["classifier.weight"][src_map[cls_name]]
                copied_cls += 1
        if "classifier.scale" in src_state and "classifier.scale" in dst_state:
            dst_state["classifier.scale"] = src_state["classifier.scale"]
        print(f"Warm-started {copied_cls}/{len(target_classes)} classifier rows from {ckpt_path.name}")

    model.load_state_dict(dst_state)
    print(f"Loaded pretrained weights ({len(loaded)} backbone tensors) from {ckpt_path.name}")


def merge_extra_dataset(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    classes: list[str],
    extra_path: Path,
    extra_repeat: int = 3,
):
    """Merge an additional dataset (e.g., WLASL) into the primary splits by canonical gloss name."""
    class_to_id = {c: i for i, c in enumerate(classes)}
    with np.load(extra_path, allow_pickle=False) as ex:
        ex_classes = ex["classes"].tolist()
        ex_to_merged = {}
        for idx, g in enumerate(ex_classes):
            if g in class_to_id:
                ex_to_merged[idx] = class_to_id[g]
            elif (g + "1") in class_to_id:
                ex_to_merged[idx] = class_to_id[g + "1"]
            else:
                class_to_id[g] = len(classes)
                classes.append(g)
                ex_to_merged[idx] = class_to_id[g]

        def _remap_concat(base_X, base_y, kx, ky, repeat=1):
            eX = ex[kx]
            ey = np.array([ex_to_merged[int(lbl)] for lbl in ex[ky]], dtype=np.int64)
            eX_raw, ey_raw = eX, ey
            if repeat > 1:
                eX = np.repeat(eX, repeat, axis=0)
                ey = np.repeat(ey, repeat, axis=0)
            return np.concatenate([base_X, eX], axis=0), np.concatenate([base_y, ey], axis=0), eX_raw, ey_raw

        X_train, y_train, _, _ = _remap_concat(X_train, y_train, "X_train", "y_train", repeat=extra_repeat)
        X_val, y_val, _, _ = _remap_concat(X_val, y_val, "X_val", "y_val", repeat=1)
        X_test, y_test, ex_X_te, ex_y_te = _remap_concat(X_test, y_test, "X_test", "y_test", repeat=1)
    return X_train, y_train, X_val, y_val, X_test, y_test, classes, (ex_X_te, ex_y_te)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ASL CNN-BiGRU model on RTX 3050 6GB GPU.")
    parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA_FILE)
    parser.add_argument("--extra-data", type=Path, default=None, help="Optional extra NPZ (e.g. WLASL) to merge.")
    parser.add_argument("--extra-repeat", type=int, default=3, help="Train repeat factor for --extra-data.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-name", type=str, default=None, help="Output checkpoint stem name.")
    parser.add_argument("--pretrained-ckpt", type=Path, default=None, help="Optional pretrained backbone checkpoint.")
    parser.add_argument("--resume-full", type=Path, default=None, help="Fine-tune from full checkpoint including classifier.")
    parser.add_argument("--max-classes", type=int, default=None, help="Optional limit on number of classes.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1.5e-2)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--tta", action="store_true", help="Enable temporal multi-crop TTA during test eval.")
    parser.add_argument("--balanced-sampler", action="store_true", help="Use class-balanced WeightedRandomSampler.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True

    if not args.data_file.exists():
        raise FileNotFoundError(f"Dataset not found: {args.data_file}")

    print("=" * 70)
    print("SIGNCONNECT AI - CNN + Bi-GRU TRAINING")
    print("=" * 70)
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if use_amp else ""))
    print(f"Loading dataset: {args.data_file}")

    with np.load(args.data_file, allow_pickle=False) as data:
        X_train = data["X_train"]
        y_train = data["y_train"].astype(np.int64)
        X_val = data["X_val"]
        y_val = data["y_val"].astype(np.int64)
        X_test = data["X_test"]
        y_test = data["y_test"].astype(np.int64)
        classes = data["classes"].tolist()
        has_asl_test = "X_test_asl_citizen" in data.files
        word_count = int(data["word_count"]) if "word_count" in data.files else None
        if has_asl_test:
            X_test_asl = data["X_test_asl_citizen"]
            y_test_asl = data["y_test_asl_citizen"].astype(np.int64)

    extra_test = None
    if args.extra_data is not None:
        print(f"Merging extra dataset: {args.extra_data} (repeat={args.extra_repeat}x)")
        X_train, y_train, X_val, y_val, X_test, y_test, classes, extra_test = merge_extra_dataset(
            X_train, y_train, X_val, y_val, X_test, y_test, classes, args.extra_data, args.extra_repeat
        )

    X_train, y_train, X_val, y_val, X_test, y_test, classes = filter_top_classes(
        X_train, y_train, X_val, y_val, X_test, y_test, classes, args.max_classes
    )
    if has_asl_test and args.max_classes is not None and args.max_classes < len(data["classes"]):
        has_asl_test = False

    num_classes = len(classes)
    print(f"Classes: {num_classes} | Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

    train_sampler = None
    if args.balanced_sampler:
        counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
        cls_weights = 1.0 / np.maximum(counts, 1.0) ** 0.85
        sample_weights = torch.from_numpy(cls_weights[y_train]).double()
        train_sampler = WeightedRandomSampler(sample_weights, num_samples=len(y_train), replacement=True)

    train_loader = DataLoader(
        SequenceDataset(X_train, y_train),
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=0,
        pin_memory=use_amp,
    )
    val_loader = DataLoader(
        SequenceDataset(X_val, y_val),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=use_amp,
    )
    test_loader = DataLoader(
        SequenceDataset(X_test, y_test),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=use_amp,
    )

    model = ASLCNNBiGRU(num_classes=num_classes, dropout=args.dropout).to(device)
    if args.resume_full is not None and args.resume_full.exists():
        prev = torch.load(args.resume_full, map_location=device, weights_only=False)
        model.load_state_dict(prev["model_state_dict"], strict=True)
        print(f"Resumed full checkpoint from {args.resume_full.name}")
    elif args.pretrained_ckpt is not None and args.pretrained_ckpt.exists():
        load_pretrained_backbone(model, args.pretrained_ckpt, device, target_classes=classes)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: ASLCNNBiGRU | Parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    warmup_epochs = min(5, max(1, args.epochs // 10))
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.2, total_iters=warmup_epochs),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs - warmup_epochs), eta_min=1e-5
            ),
        ],
        milestones=[warmup_epochs],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    args.model_dir.mkdir(parents=True, exist_ok=True)
    tag = args.output_name or f"asl_cnn_bigru_{num_classes}"
    model_path = args.model_dir / f"{tag}.pth"
    metrics_path = args.model_dir / f"{tag}_metrics.json"

    best_val_top1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history = []

    train_start = time.time()
    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        running_samples = 0
        running_top1 = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True).float()
            y = y.to(device, non_blocking=True)
            x = temporal_warp_batch(x, prob=0.65)
            x = augment_sequence_batch(x, flip_prob=0.5, noise_std=0.018)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            bs = y.size(0)
            running_loss += float(loss.item()) * bs
            running_samples += bs
            running_top1 += topk_correct(logits.detach(), y, ks=(1,))[1]

        scheduler.step()
        train_loss = running_loss / max(1, running_samples)
        train_top1 = 100.0 * running_top1 / max(1, running_samples)
        val_stats = evaluate_split(model, val_loader, criterion, device, use_amp, use_tta=args.tta)
        ep_sec = time.time() - ep_t0
        lr_now = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "epoch": epoch,
                "lr": lr_now,
                "train_loss": round(train_loss, 4),
                "train_top1": round(train_top1, 2),
                "val_loss": round(val_stats["loss"], 4),
                "val_top1": round(val_stats["top1_acc"], 2),
                "val_top5": round(val_stats["top5_acc"], 2),
                "seconds": round(ep_sec, 2),
            }
        )

        improved = (val_stats["top1_acc"] > best_val_top1) or (
            val_stats["top1_acc"] == best_val_top1 and val_stats["loss"] < best_val_loss
        )
        if improved:
            best_val_top1 = val_stats["top1_acc"]
            best_val_loss = val_stats["loss"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "architecture": "ASLCNNBiGRU",
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "num_classes": num_classes,
                    "raw_input_features": RAW_FEATURE_COUNT,
                    "target_frames": TARGET_FRAMES,
                    "feature_layout": FEATURE_LAYOUT,
                    "pose_indices": list(POSE_INDICES),
                    "dropout": args.dropout,
                    "best_epoch": best_epoch,
                    "best_val_top1": best_val_top1,
                    "best_val_top5": val_stats["top5_acc"],
                    "best_val_loss": best_val_loss,
                },
                model_path,
            )
        else:
            epochs_no_improve += 1

        print(
            f"Epoch {epoch:02d}/{args.epochs} ({ep_sec:.1f}s) | lr={lr_now:.5f} | "
            f"train_loss={train_loss:.4f} top1={train_top1:.2f}% | "
            f"val_loss={val_stats['loss']:.4f} top1={val_stats['top1_acc']:.2f}% top5={val_stats['top5_acc']:.2f}%"
            + (" *" if improved else "")
        )

        if epochs_no_improve >= args.patience:
            print(f"Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
            break

    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    test_stats = evaluate_split(model, test_loader, criterion, device, use_amp, use_tta=args.tta)
    total_minutes = (time.time() - train_start) / 60.0

    print("\n" + "=" * 70)
    print(f"TRAINING COMPLETE ({total_minutes:.2f} min)")
    print(f"Best Val Top-1: {best_val_top1:.2f}% (epoch {best_epoch})")
    print(f"Test Top-1: {test_stats['top1_acc']:.2f}% | Test Top-5: {test_stats['top5_acc']:.2f}% | Test Loss: {test_stats['loss']:.4f}")

    asl_test_stats = None
    if has_asl_test:
        asl_loader = DataLoader(SequenceDataset(X_test_asl, y_test_asl), batch_size=args.batch_size * 2, shuffle=False, pin_memory=use_amp)
        asl_test_stats = evaluate_split(model, asl_loader, criterion, device, use_amp, use_tta=args.tta)
        print(f"ASL-Citizen Unseen-Signer Test Top-1: {asl_test_stats['top1_acc']:.2f}% | Top-5: {asl_test_stats['top5_acc']:.2f}%")

    if word_count is not None and args.max_classes is None:
        w_mask = y_test < word_count
        a_mask = y_test >= word_count
        w_loader = DataLoader(SequenceDataset(X_test[w_mask], y_test[w_mask]), batch_size=args.batch_size * 2, shuffle=False, pin_memory=use_amp)
        a_loader = DataLoader(SequenceDataset(X_test[a_mask], y_test[a_mask]), batch_size=args.batch_size * 2, shuffle=False, pin_memory=use_amp)
        w_stats = evaluate_split(model, w_loader, criterion, device, use_amp, use_tta=args.tta)
        a_stats = evaluate_split(model, a_loader, criterion, device, use_amp, use_tta=args.tta)
        print(f"Words (50 classes) Test Top-1: {w_stats['top1_acc']:.2f}% | Top-5: {w_stats['top5_acc']:.2f}%")
        print(f"Alpha+Digits (35 classes) Test Top-1: {a_stats['top1_acc']:.2f}% | Top-5: {a_stats['top5_acc']:.2f}%")

    if extra_test is not None and args.max_classes is None:
        ex_loader = DataLoader(SequenceDataset(extra_test[0], extra_test[1]), batch_size=args.batch_size * 2, shuffle=False, pin_memory=use_amp)
        ex_stats = evaluate_split(model, ex_loader, criterion, device, use_amp, use_tta=args.tta)
        print(f"Extra Dataset (WLASL) Test Top-1: {ex_stats['top1_acc']:.2f}% | Top-5: {ex_stats['top5_acc']:.2f}%")

    print(f"Saved model: {model_path}")
    print("=" * 70)

    metrics = {
        "architecture": "ASLCNNBiGRU",
        "device": torch.cuda.get_device_name(0) if use_amp else "cpu",
        "num_classes": num_classes,
        "parameters": total_params,
        "best_epoch": best_epoch,
        "best_val_top1": round(best_val_top1, 2),
        "best_val_loss": round(best_val_loss, 4),
        "test_top1": round(test_stats["top1_acc"], 2),
        "test_top5": round(test_stats["top5_acc"], 2),
        "test_loss": round(test_stats["loss"], 4),
        "asl_citizen_test_top1": round(asl_test_stats["top1_acc"], 2) if asl_test_stats else None,
        "training_minutes": round(total_minutes, 2),
        "history": history,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
