import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

AI_MODEL_ROOT = Path(__file__).resolve().parent.parent
if str(AI_MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_MODEL_ROOT))

from models.cnn_bigru import ASLCNNBiGRU  # noqa: E402

DEFAULT_DATA_FILE = Path(r"E:\SignConnectAI_Data\processed\sequences\asl_citizen_full_2731_162features.npz")
DEFAULT_MODEL_PATH = Path(r"E:\SignConnectAI_Data\models\asl_cnn_bigru_2731.pth")


class EvalDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    classes: list[str],
    device: torch.device,
    use_amp: bool,
) -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    all_targets = []
    all_preds = []
    top5_hits = 0
    top10_hits = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True).float()
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)

        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        k_max = min(10, logits.size(1))
        _, topk = logits.topk(k_max, dim=1)
        preds = topk[:, 0]

        all_targets.append(y.cpu().numpy())
        all_preds.append(preds.cpu().numpy())

        y_col = y.view(-1, 1)
        top5_hits += int((topk[:, : min(5, k_max)] == y_col).any(dim=1).sum().item())
        top10_hits += int((topk[:, :k_max] == y_col).any(dim=1).sum().item())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    n = len(y_true)

    top1_acc = float(np.mean(y_true == y_pred) * 100.0)
    top5_acc = float(top5_hits / n * 100.0)
    top10_acc = float(top10_hits / n * 100.0)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0)
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0)

    # Per-class accuracy summary
    per_class = []
    for cls_idx, cls_name in enumerate(classes):
        mask = y_true == cls_idx
        support = int(mask.sum())
        if support > 0:
            acc = float(np.mean(y_pred[mask] == cls_idx) * 100.0)
            per_class.append({"gloss": cls_name, "accuracy": round(acc, 2), "support": support})

    per_class_sorted = sorted(per_class, key=lambda r: (-r["accuracy"], -r["support"], r["gloss"]))

    return {
        "samples": n,
        "loss": round(total_loss / max(1, n), 4),
        "top1_accuracy": round(top1_acc, 2),
        "top5_accuracy": round(top5_acc, 2),
        "top10_accuracy": round(top10_acc, 2),
        "macro_f1": round(macro_f1, 2),
        "weighted_f1": round(weighted_f1, 2),
        "top_20_classes": per_class_sorted[:20],
        "bottom_20_classes": per_class_sorted[-20:],
    }


def _map_split(
    data: np.lib.npyio.NpzFile,
    split: str,
    dataset_classes: list[str],
    classes: list[str],
    class_to_new: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    X = data[f"X_{split}"]
    y_orig = data[f"y_{split}"].astype(np.int64)
    if dataset_classes == classes:
        return X, y_orig

    mapped = []
    keep_idx = []
    for i, lbl in enumerate(y_orig):
        g = dataset_classes[int(lbl)]
        if g in class_to_new:
            keep_idx.append(i)
            mapped.append(class_to_new[g])
        elif (g + "1") in class_to_new:
            keep_idx.append(i)
            mapped.append(class_to_new[g + "1"])
    return X[keep_idx], np.array(mapped, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained ASL CNN-BiGRU model.")
    parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA_FILE)
    parser.add_argument("--extra-data", type=Path, default=None, help="Optional extra NPZ (e.g. WLASL) to include.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    ckpt = torch.load(args.model_path, map_location=device, weights_only=False)
    classes = ckpt["classes"]
    num_classes = len(classes)

    model = ASLCNNBiGRU(num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    class_to_new = {c: i for i, c in enumerate(classes)}
    results = {
        "model_path": str(args.model_path),
        "data_file": str(args.data_file),
        "extra_data": str(args.extra_data) if args.extra_data is not None else None,
        "num_classes": num_classes,
        "device": torch.cuda.get_device_name(0) if use_amp else "cpu",
    }

    extra_npz = np.load(args.extra_data, allow_pickle=False) if args.extra_data is not None else None
    try:
        extra_classes = extra_npz["classes"].tolist() if extra_npz is not None else None
        with np.load(args.data_file, allow_pickle=False) as data:
            dataset_classes = data["classes"].tolist()

            for split in ("val", "test"):
                X, y = _map_split(data, split, dataset_classes, classes, class_to_new)
                if extra_npz is not None and extra_classes is not None:
                    eX, ey = _map_split(extra_npz, split, extra_classes, classes, class_to_new)
                    X = np.concatenate([X, eX], axis=0)
                    y = np.concatenate([y, ey], axis=0)

                loader = DataLoader(
                    EvalDataset(X, y),
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=0,
                    pin_memory=use_amp,
                )
                stats = evaluate_split(model, loader, classes, device, use_amp)
                results[split] = stats
                print(
                    f"[{split.upper()}] samples={stats['samples']} | loss={stats['loss']:.4f} | "
                    f"Top-1={stats['top1_accuracy']:.2f}% | Top-5={stats['top5_accuracy']:.2f}% | "
                    f"Top-10={stats['top10_accuracy']:.2f}% | Macro-F1={stats['macro_f1']:.2f}%"
                )

            if extra_npz is not None and extra_classes is not None:
                for split in ("val", "test"):
                    eX, ey = _map_split(extra_npz, split, extra_classes, classes, class_to_new)
                    if len(ey) == 0:
                        continue
                    loader = DataLoader(
                        EvalDataset(eX, ey),
                        batch_size=args.batch_size,
                        shuffle=False,
                        num_workers=0,
                        pin_memory=use_amp,
                    )
                    stats = evaluate_split(model, loader, classes, device, use_amp)
                    results[f"extra_{split}"] = stats
                    print(
                        f"[EXTRA_{split.upper()}] samples={stats['samples']} | loss={stats['loss']:.4f} | "
                        f"Top-1={stats['top1_accuracy']:.2f}% | Top-5={stats['top5_accuracy']:.2f}% | "
                        f"Top-10={stats['top10_accuracy']:.2f}% | Macro-F1={stats['macro_f1']:.2f}%"
                    )
    finally:
        if extra_npz is not None:
            extra_npz.close()

    out_path = args.model_path.with_name(args.model_path.stem + "_evaluation.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved evaluation report: {out_path}")


if __name__ == "__main__":
    main()
