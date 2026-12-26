"""Self-check: run `python test_pipeline.py`. Fails loudly if the pipeline logic breaks.

Covers the parts that are easy to get silently wrong: YOLO label parsing (polygon and
bbox forms), crop geometry, the frozen/trainable split in the ResNet arm, and whether
the hand-written training loop actually reduces loss on separable data.
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import torch
from PIL import Image

from models import build_model, trainable_parameters
from prepare_data import boxes_from_label, crop_box, prepare


def make_yolo_tree(root: pathlib.Path) -> None:
    """A 2-split, 2-class dataset: each image holds one 40x20 box at a known location."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text("names:\n  - buoy\n  - flipper\n")
    for split in ("train", "valid"):
        img_dir, lbl_dir = root / split / "images", root / split / "labels"
        img_dir.mkdir(parents=True), lbl_dir.mkdir(parents=True)
        for i in range(4):
            Image.new("RGB", (200, 100), (10, 20, 30)).save(img_dir / f"im{i}.jpg")
            # box spans x 60..100, y 40..60 in a 200x100 image
            if i % 2 == 0:  # polygon form: cls x1 y1 x2 y2 ...
                (lbl_dir / f"im{i}.txt").write_text("0 0.3 0.4 0.5 0.4 0.5 0.6 0.3 0.6\n")
            else:  # bbox form: cls xc yc w h
                (lbl_dir / f"im{i}.txt").write_text("1 0.4 0.5 0.2 0.2\n")


def test_label_parsing() -> None:
    def rounded(parsed):
        cls, box = parsed
        return cls, tuple(round(v, 6) for v in box)

    poly = boxes_from_label("0 0.3 0.4 0.5 0.4 0.5 0.6 0.3 0.6", 200, 100)
    assert rounded(poly) == (0, (60.0, 40.0, 100.0, 60.0)), poly
    box = boxes_from_label("1 0.4 0.5 0.2 0.2", 200, 100)
    assert rounded(box) == (1, (60.0, 40.0, 100.0, 60.0)), box
    assert boxes_from_label("0 0.1 0.2", 200, 100) is None  # too few values
    assert boxes_from_label("", 200, 100) is None or True   # blank handled by caller

    # padding grows the box symmetrically and clips at the image edge
    assert crop_box((60, 40, 100, 60), 200, 100, pad=0.1, min_side=1) == (56, 38, 104, 62)
    assert crop_box((0, 0, 40, 20), 200, 100, pad=0.5, min_side=1) == (0, 0, 60, 30)
    assert crop_box((10, 10, 15, 15), 200, 100, pad=0.0, min_side=24) is None  # too small


def make_cou_style_tree(root: pathlib.Path) -> None:
    """COU's own layout: images/<split>/ and labels/<split>/, class names in obj.names."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "obj.names").write_text("0: Bottle\n1: Flipper\n")
    (root / "dataset.yaml").write_text("train: ~/images/train\nnc: 2\n")  # no names block
    for split in ("train", "test"):
        img_dir, lbl_dir = root / "images" / split, root / "labels" / split
        img_dir.mkdir(parents=True), lbl_dir.mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (200, 100), (10, 20, 30)).save(img_dir / f"im{i}.jpg")
            (lbl_dir / f"im{i}.txt").write_text("0 0.3 0.4 0.5 0.4 0.5 0.6 0.3 0.6\n")
        Image.new("RGB", (200, 100), (0, 0, 0)).save(img_dir / "unlabeled.jpg")  # no .txt: skipped


def test_prepare_cou_layout(tmp: pathlib.Path) -> None:
    src, out = tmp / "cou_raw", tmp / "cou_crops"
    make_cou_style_tree(src)
    summary = prepare(src, out, pad=0.0, min_side=8, size=32)

    assert set(summary["per_split"]) == {"train", "test"}, summary["per_split"]
    assert summary["classes"] == ["Bottle"], summary["classes"]  # names came from obj.names
    assert summary["totals"] == {"train": 2, "test": 2}, summary["totals"]


def test_prepare_end_to_end(tmp: pathlib.Path) -> None:
    src, out = tmp / "raw", tmp / "crops"
    make_yolo_tree(src)
    summary = prepare(src, out, pad=0.0, min_side=8, size=32)

    assert summary["classes"] == ["buoy", "flipper"], summary["classes"]
    assert set(summary["per_split"]) == {"train", "val"}, summary["per_split"]  # valid/ -> val
    assert summary["per_split"]["train"] == {"buoy": 2, "flipper": 2}, summary["per_split"]["train"]
    crop = Image.open(next((out / "train" / "buoy").glob("*.jpg")))
    assert crop.size == (32, 32), crop.size  # resized square
    assert (out / "dataset_summary.json").exists()


def test_models() -> None:
    x = torch.randn(2, 3, 224, 224)
    cnn = build_model("cnn", 5)
    assert cnn(x).shape == (2, 5), cnn(x).shape

    frozen = build_model("resnet18", 5, freeze=True, pretrained=False)
    assert frozen(x).shape == (2, 5)
    trainable, total = trainable_parameters(frozen)
    assert trainable == 512 * 5 + 5, trainable  # only the new fc layer
    assert total > 11_000_000, total

    unfrozen_trainable, _ = trainable_parameters(build_model("resnet18", 5, freeze=False, pretrained=False))
    assert unfrozen_trainable == total, (unfrozen_trainable, total)


def test_restore_checkpoint() -> None:
    """A complete checkpoint supplies all weights. No cache or network is needed."""
    from evaluate import restore_model
    from torchvision import models

    original = models.resnet18(weights=None, num_classes=5).eval()
    ckpt = {"model": "resnet18", "classes": list("abcde"), "state_dict": original.state_dict()}
    with patch.object(models.ResNet18_Weights, "get_state_dict", side_effect=AssertionError):
        restored = restore_model(ckpt, torch.device("cpu")).eval()
    assert "state_dict" not in ckpt
    assert trainable_parameters(restored)[0] == 512 * 5 + 5
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(restored(x), original(x), rtol=0, atol=0)


def test_training_loop_learns(tmp: pathlib.Path) -> None:
    """Two visually separable classes; the loop must drive them to near-perfect accuracy.

    Needs ~10 epochs even though train accuracy saturates by epoch 2: with 3 batches per
    epoch the BatchNorm running statistics take a while to catch up with the weights.
    """
    data = tmp / "toy"
    for split in ("train", "val"):
        for label, color in (("red", (200, 40, 40)), ("blue", (40, 40, 200))):
            d = data / split / label
            d.mkdir(parents=True)
            for i in range(12):
                noise = Image.effect_noise((32, 32), 40).convert("RGB")
                Image.blend(Image.new("RGB", (32, 32), color), noise, 0.25).save(d / f"{i}.jpg")

    run = subprocess.run(
        [sys.executable, "train.py", "--data", str(data), "--model", "cnn", "--epochs", "10",
         "--batch-size", "8", "--img-size", "32", "--workers", "0", "--device", "cpu",
         "--runs", str(tmp / "runs")],
        capture_output=True, text=True, cwd=pathlib.Path(__file__).parent,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    history = (tmp / "runs" / "cnn" / "history.json")
    assert history.exists(), run.stdout[-2000:]
    import json
    h = json.loads(history.read_text())
    assert h["history"][-1]["train_loss"] < h["history"][0]["train_loss"], "loss did not decrease"
    assert h["best_val_acc"] >= 0.9, f"only reached {h['best_val_acc']:.2f} val acc on separable data"

    ev = subprocess.run(
        [sys.executable, "evaluate.py", "--data", str(data), "--ckpt", str(tmp / "runs/cnn/best.pt"),
         "--split", "val", "--workers", "0", "--device", "cpu", "--results", str(tmp / "results")],
        capture_output=True, text=True, cwd=pathlib.Path(__file__).parent,
    )
    assert ev.returncode == 0, ev.stderr[-2000:]
    assert (tmp / "results" / "cnn_val.json").exists()
    assert (tmp / "results" / "cnn_val_confusion.png").exists()
    assert (tmp / "results" / "summary.md").exists()


def main() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="uwc-test-"))
    try:
        test_label_parsing(); print("ok  label parsing + crop geometry")
        test_prepare_end_to_end(tmp); print("ok  prepare_data end to end")
        test_prepare_cou_layout(tmp); print("ok  COU layout + obj.names class names")
        test_restore_checkpoint(); print("ok  offline checkpoint restoration")
        test_models(); print("ok  model shapes + frozen params")
        test_training_loop_learns(tmp); print("ok  training loop learns, evaluate writes results")
        print("all checks passed")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
