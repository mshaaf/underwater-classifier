"""Turn a YOLO-format detection/segmentation dataset into an ImageFolder of object crops.

COU ships as YOLO polygon segmentation labels (class + normalized polygon points).
Classification needs one object per image, so every annotation becomes one cropped patch
filed under its class name. Split directories are preserved.

    python prepare_data.py --src data/COU --out data/crops
"""
import argparse
import collections
import json
import pathlib
import sys

from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {"train": "train", "val": "val", "valid": "val", "test": "test"}


def load_class_names(root: pathlib.Path) -> list[str] | None:
    """Class names from data.yaml (names: list or index map) or classes.txt, else None."""
    for yml in sorted(root.rglob("*.yaml")) + sorted(root.rglob("*.yml")):
        text = yml.read_text(errors="ignore")
        if "names" not in text:
            continue
        names, in_block = [], False
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("names:"):
                in_block = True
                inline = stripped[len("names:"):].strip()
                if inline.startswith("["):  # names: [a, b, c]
                    return [n.strip(" '\"") for n in inline.strip("[]").split(",") if n.strip()]
                continue
            if in_block:
                if stripped.startswith("-"):  # - name
                    names.append(stripped[1:].strip(" '\""))
                elif ":" in stripped and stripped.split(":")[0].strip().isdigit():  # 0: name
                    names.append(stripped.split(":", 1)[1].strip(" '\""))
                else:
                    break
        if names:
            return names
    # obj.names / classes.txt: either "0: name" per line or a bare name per line
    for cand in list(root.rglob("obj.names")) + list(root.rglob("classes.txt")):
        names = []
        for line in cand.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            head, _, tail = line.partition(":")
            names.append(tail.strip() if head.strip().isdigit() and tail.strip() else line)
        if names:
            return names
    return None


def find_split_dirs(root: pathlib.Path) -> dict[str, tuple[pathlib.Path, pathlib.Path]]:
    """Map split name -> (images dir, labels dir) for every `labels/` dir with a sibling `images/`."""
    out = {}
    for labels in root.rglob("labels"):
        images = labels.parent / "images"
        if not (labels.is_dir() and images.is_dir()):
            continue
        # layout A (COU): images/train, labels/train - split directories sit inside the pair
        inner = {d.name: d for d in labels.iterdir() if d.is_dir() and d.name.lower() in SPLIT_ALIASES}
        if inner:
            for name, lbl_dir in inner.items():
                img_dir = images / name
                split = SPLIT_ALIASES[name.lower()]
                if img_dir.is_dir() and split not in out:
                    out[split] = (img_dir, lbl_dir)
            continue
        # layout B: train/images, train/labels - split directory sits above the pair
        parts = [p.lower() for p in labels.relative_to(root).parts] + [labels.parent.name.lower()]
        split = next((SPLIT_ALIASES[p] for p in parts if p in SPLIT_ALIASES), None)
        if split and split not in out:
            out[split] = (images, labels)
    return out


def boxes_from_label(line: str, w: int, h: int) -> tuple[int, tuple[float, float, float, float]] | None:
    """Parse one YOLO line -> (class_id, (x0, y0, x1, y1)) in pixels.

    Handles both `cls xc yc w h` (bbox) and `cls x1 y1 x2 y2 ...` (polygon segmentation).
    """
    parts = line.split()
    if len(parts) < 5:
        return None
    cls = int(float(parts[0]))
    vals = [float(v) for v in parts[1:]]
    if len(vals) == 4:
        xc, yc, bw, bh = vals
        x0, y0, x1, y1 = xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2
    else:
        xs, ys = vals[0::2], vals[1::2]
        if len(xs) < 3 or len(xs) != len(ys):
            return None
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    return cls, (x0 * w, y0 * h, x1 * w, y1 * h)


def crop_box(box, w: int, h: int, pad: float, min_side: int):
    """Pad the box by `pad` on each side and clip to the image; None if too small."""
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    x0, y0 = max(0.0, x0 - dx), max(0.0, y0 - dy)
    x1, y1 = min(float(w), x1 + dx), min(float(h), y1 + dy)
    if x1 - x0 < min_side or y1 - y0 < min_side:
        return None
    return int(x0), int(y0), int(round(x1)), int(round(y1))


def prepare(src: pathlib.Path, out: pathlib.Path, pad: float, min_side: int, size: int) -> dict:
    names = load_class_names(src)
    splits = find_split_dirs(src)
    if not splits:
        sys.exit(f"no images/ + labels/ pair found under {src}")

    counts: dict[str, collections.Counter] = {}
    skipped = 0
    for split, (img_dir, lbl_dir) in sorted(splits.items()):
        counts[split] = collections.Counter()
        for img_path in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            try:
                with Image.open(img_path) as im:
                    im = im.convert("RGB")
                    w, h = im.size
                    for i, line in enumerate(lbl_path.read_text().splitlines()):
                        parsed = boxes_from_label(line, w, h) if line.strip() else None
                        if parsed is None:
                            continue
                        cls, box = parsed
                        rect = crop_box(box, w, h, pad, min_side)
                        if rect is None:
                            skipped += 1
                            continue
                        label = names[cls] if names and cls < len(names) else f"class_{cls}"
                        dest = out / split / label
                        dest.mkdir(parents=True, exist_ok=True)
                        patch = im.crop(rect)
                        if size:
                            patch = patch.resize((size, size), Image.BILINEAR)
                        patch.save(dest / f"{img_path.stem}_{i}.jpg", quality=92)
                        counts[split][label] += 1
            except OSError as e:  # unreadable/corrupt source image: skip, don't kill the run
                print(f"skip {img_path.name}: {e}", file=sys.stderr)

    summary = {
        "source": str(src),
        "classes": sorted({c for s in counts.values() for c in s}),
        "per_split": {s: dict(sorted(c.items())) for s, c in counts.items()},
        "totals": {s: sum(c.values()) for s, c in counts.items()},
        "skipped_too_small": skipped,
    }
    (out / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=pathlib.Path, required=True, help="root of the YOLO-format dataset")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="output ImageFolder root")
    ap.add_argument("--pad", type=float, default=0.1, help="fraction of box size added as context on each side")
    ap.add_argument("--min-side", type=int, default=24, help="drop crops smaller than this many pixels")
    ap.add_argument("--size", type=int, default=256, help="square resize for saved crops (0 = keep original)")
    args = ap.parse_args()

    s = prepare(args.src, args.out, args.pad, args.min_side, args.size)
    print(f"classes: {len(s['classes'])}  crops: {s['totals']}  dropped(<{args.min_side}px): {s['skipped_too_small']}")
    for split, per_class in s["per_split"].items():
        rare = sorted(per_class.items(), key=lambda kv: kv[1])[:5]
        print(f"  {split}: {sum(per_class.values())} crops, rarest {rare}")


if __name__ == "__main__":
    main()
