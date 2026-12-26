"""Evaluate a trained checkpoint on a held-out split and write the results table.

    python evaluate.py --data data/crops --ckpt runs/cnn/best.pt --split test

Writes results/<model>_<split>.json, results/<model>_<split>_confusion.png, and
regenerates results/summary.md comparing every model evaluated so far.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets

from models import build_model
from train import build_transforms, pick_device


def restore_model(ckpt: dict, device: torch.device) -> torch.nn.Module:
    """Consume the saved weights on CPU before moving the single model to the device."""
    model = build_model(ckpt["model"], len(ckpt["classes"]),
                        freeze=not ckpt.get("unfrozen", False), pretrained=False)
    model.load_state_dict(ckpt.pop("state_dict"))
    return model.to(device)


def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for images, targets in loader:
            preds.append(model(images.to(device)).argmax(1).cpu().numpy())
            trues.append(targets.numpy())
    return np.concatenate(trues), np.concatenate(preds)


def plot_confusion(cm: np.ndarray, classes: list[str], title: str, path: pathlib.Path) -> None:
    """Row-normalized confusion matrix (per-class recall on the diagonal)."""
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    size = max(6.0, len(classes) * 0.42)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(norm, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), classes, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="fraction of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_summary(results_dir: pathlib.Path) -> None:
    """Rebuild summary.md from every results JSON on disk."""
    rows = [json.loads(p.read_text()) for p in sorted(results_dir.glob("*_*.json"))]
    if not rows:
        return
    lines = ["| model | split | crops | accuracy | macro F1 | weighted F1 | trainable params |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['split']} | {r['num_samples']} | {r['accuracy']:.4f} | "
                     f"{r['macro_f1']:.4f} | {r['weighted_f1']:.4f} | {r.get('trainable_params', 0):,} |")
    (results_dir / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--results", type=pathlib.Path, default=pathlib.Path("results"))
    args = ap.parse_args()

    device = pick_device(args.device)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]

    _, eval_tf = build_transforms(ckpt["img_size"])
    dataset = datasets.ImageFolder(args.data / args.split, eval_tf)
    assert dataset.classes == classes, "checkpoint classes do not match the evaluation split"
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = restore_model(ckpt, device)

    y_true, y_pred = predict(model, loader, device)
    report = classification_report(y_true, y_pred, labels=range(len(classes)),
                                   target_names=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))

    args.results.mkdir(parents=True, exist_ok=True)
    stem = f"{ckpt['model']}_{args.split}"
    plot_confusion(cm, classes, f"{ckpt['model']} - {args.split} (row-normalized)",
                   args.results / f"{stem}_confusion.png")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    out = {
        "model": ckpt["model"], "split": args.split, "checkpoint": str(args.ckpt),
        "trained_epoch": ckpt.get("epoch"), "val_acc_at_checkpoint": ckpt.get("val_acc"),
        "num_samples": int(len(dataset)), "num_classes": len(classes),
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "trainable_params": trainable,
        "per_class": {c: report[c] for c in classes},
        "confusion_matrix": cm.tolist(),
    }
    (args.results / f"{stem}.json").write_text(json.dumps(out, indent=2))
    write_summary(args.results)

    print(f"{ckpt['model']} on {args.split}: acc {out['accuracy']:.4f}  "
          f"macro-F1 {out['macro_f1']:.4f}  weighted-F1 {out['weighted_f1']:.4f}  (n={len(dataset)})")
    print(classification_report(y_true, y_pred, labels=range(len(classes)),
                                target_names=classes, zero_division=0, digits=3))


if __name__ == "__main__":
    main()
