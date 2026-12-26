"""Train one architecture on the cropped underwater dataset.

The training loop is written out by hand (forward, loss, backward, step) rather than
handed to a framework trainer, since being able to explain and modify it is the point.

    python train.py --data data/crops --model cnn --epochs 30
    python train.py --data data/crops --model resnet18 --epochs 30
"""
import argparse
import json
import pathlib
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import build_model, trainable_parameters

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_transforms(img_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.75, 1.33)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def run_epoch(model, loader, device, criterion, optimizer=None) -> tuple[float, float]:
    """One pass over `loader`. Trains when `optimizer` is given, else evaluates. Returns (loss, accuracy)."""
    training = optimizer is not None
    model.train(training)
    # Reading scalars on each batch forces the CPU to wait for the accelerator.
    # Keep detached scalars only and preserve Python's loss accumulation order.
    losses, matches, sizes = [], [], []
    total_loss, correct, seen = 0.0, 0, 0

    def collect_metrics():
        nonlocal total_loss, correct
        for value, size in zip(torch.stack(losses).tolist(), sizes):
            total_loss += value * size
        correct += torch.stack(matches).sum().item()
        losses.clear()
        matches.clear()
        sizes.clear()

    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            losses.append(loss.detach())
            matches.append((outputs.argmax(1) == targets).sum())
            sizes.append(targets.size(0))
            seen += targets.size(0)
            if len(sizes) == 64:  # bound temporary storage even for very long epochs
                collect_metrics()
    if sizes:
        collect_metrics()
    return total_loss / seen, correct / seen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=pathlib.Path, required=True, help="ImageFolder root with train/ val/ test/")
    ap.add_argument("--model", choices=["cnn", "resnet18"], required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-3 for cnn, 3e-3 for the resnet head")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--unfreeze", action="store_true", help="resnet18: fine-tune the whole backbone")
    ap.add_argument("--class-weights", action="store_true", help="weight the loss by inverse class frequency")
    ap.add_argument("--runs", type=pathlib.Path, default=pathlib.Path("runs"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    train_tf, eval_tf = build_transforms(args.img_size)

    train_set = datasets.ImageFolder(args.data / "train", train_tf)
    val_set = datasets.ImageFolder(args.data / "val", eval_tf)
    assert train_set.classes == val_set.classes, "train/ and val/ have different class folders"
    classes = train_set.classes

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=device.type == "cuda", drop_last=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = build_model(args.model, len(classes), freeze=not args.unfreeze).to(device)
    trainable, total = trainable_parameters(model)

    weight = None
    if args.class_weights:
        counts = torch.bincount(torch.tensor(train_set.targets), minlength=len(classes)).float()
        weight = (counts.sum() / (len(classes) * counts.clamp(min=1))).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)

    lr = args.lr if args.lr is not None else (1e-3 if args.model == "cnn" else 3e-3)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    run_dir = args.runs / args.model
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"{args.model}: {len(classes)} classes | {len(train_set)} train / {len(val_set)} val crops | "
          f"{trainable:,}/{total:,} trainable params | device={device.type} | lr={lr}")

    history, best_acc, best_epoch = [], 0.0, -1
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, device, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, device, criterion)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "lr": scheduler.get_last_lr()[0],
                        "seconds": time.time() - t0})
        flag = ""
        if val_acc > best_acc:
            best_acc, best_epoch, flag = val_acc, epoch, "  <- best"
            torch.save({"model": args.model, "classes": classes, "img_size": args.img_size,
                        "state_dict": model.state_dict(), "epoch": epoch, "val_acc": val_acc,
                        "unfrozen": args.unfreeze}, run_dir / "best.pt")
        print(f"epoch {epoch:3d}/{args.epochs}  train {train_loss:.4f}/{train_acc:.3f}  "
              f"val {val_loss:.4f}/{val_acc:.3f}  {time.time() - t0:.1f}s{flag}")

    (run_dir / "history.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(args).items()},
        "classes": classes, "trainable_params": trainable, "total_params": total,
        "best_val_acc": best_acc, "best_epoch": best_epoch,
        "total_minutes": (time.time() - start) / 60, "history": history,
    }, indent=2))
    print(f"best val acc {best_acc:.4f} at epoch {best_epoch} -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
