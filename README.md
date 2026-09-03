# Underwater Object Classification: Custom CNN vs. ResNet-18 Transfer Learning

Two image classifiers trained and compared on cropped objects from the
[Common Objects Underwater (COU) dataset](https://conservancy.umn.edu/handle/11299/270146)
([paper](https://arxiv.org/abs/2502.20651)) — a public underwater-robotics dataset of ~9,757
images across 24 object classes, collected during AUV field trials in pools, lakes, and oceans.

The point of the project is the comparison, not the leaderboard: one network is written layer
by layer and learns its features from ~10k underwater crops, the other reuses ImageNet features
and retrains only its final layer. Both see the same crops, the same split, and the same
evaluation, so the difference between them is attributable to the architecture choice.

The training loop is hand-written — forward pass, loss, backward pass, optimizer step, LR
schedule, checkpointing — rather than delegated to a framework trainer.

## Results

_Pending — populated from `results/summary.md` once both models have been trained and evaluated
on the held-out test split. No numbers are recorded here before they are actually measured._

## Method

**Detection labels to classification data.** COU ships YOLO polygon-segmentation labels, so
`prepare_data.py` turns every annotated instance into one training example: the polygon's
bounding box, padded 10% on each side for context, cropped and resized to 256x256, filed under
its class name. Crops with a side under 24px are dropped as too degraded to classify. The
dataset's own train/test/val directories are preserved, so no image contributes crops to more
than one split.

**Model A — custom CNN** (`models.py: SmallCNN`, ~1.17M parameters, all trainable). Four
convolutional stages, each `conv3x3 -> BN -> ReLU -> conv3x3 -> BN -> ReLU -> maxpool`, taking
224x224 down to 14x14 while widening 32 -> 256 channels, then global average pooling, dropout,
and a single fully connected layer. No pretrained weights.

**Model B — ResNet-18 transfer** (`models.py: resnet18_transfer`). ImageNet-pretrained
ResNet-18 with the backbone frozen and `fc` replaced by a fresh linear layer, so only
`512 x num_classes + num_classes` parameters are trained. `--unfreeze` fine-tunes the whole
backbone instead.

**Training.** AdamW, cosine-annealed LR, batch size 64, 224x224 inputs, ImageNet normalization.
Augmentation: random resized crop (scale 0.7-1.0), horizontal flip, and mild color jitter —
kept mild on purpose, since hue and saturation carry real signal underwater. The checkpoint with
the best validation accuracy is kept; per-epoch loss, accuracy, LR, and wall-clock go to
`runs/<model>/history.json`.

**Evaluation.** `evaluate.py` scores a checkpoint on the untouched test split: overall accuracy,
macro-F1 (every class weighted equally, which is the honest metric on an imbalanced set),
weighted-F1, full per-class precision/recall/F1, and a row-normalized confusion matrix.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# 1. COU (download the archive from the link above) -> object crops
python prepare_data.py --src data/COU --out data/crops

# 2. Train each arm
python train.py --data data/crops --model cnn      --epochs 30
python train.py --data data/crops --model resnet18 --epochs 30

# 3. Score both on the held-out test split
python evaluate.py --data data/crops --ckpt runs/cnn/best.pt      --split test
python evaluate.py --data data/crops --ckpt runs/resnet18/best.pt --split test
```

Results land in `results/`: one JSON per model, a confusion-matrix PNG per model, and
`summary.md` comparing every model scored so far.

## Self-check

```bash
python test_pipeline.py
```

Covers YOLO label parsing (both polygon and bbox forms), crop geometry and clipping, output
class-folder layout, model output shapes, the frozen/trainable parameter split in the transfer
arm, and an end-to-end train-and-evaluate run on synthetic separable data that must reach
>=90% validation accuracy — so a broken training loop fails the check rather than quietly
producing a bad number.

## Data provenance

COU is published by the University of Minnesota's Interactive Robotics and Vision Lab under
open-source licenses and is used here as-is. No data from any robotics team, competition, or
private source is used in this project. Raw data and crops are gitignored; run
`prepare_data.py` against your own COU download to reproduce.
