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

Measured on the held-out COU test split — 1,451 object crops across 23 classes, never seen
during training or model selection. Apple M3 Pro, PyTorch MPS backend.

| Model | Test accuracy | Macro F1 | Weighted F1 | Trainable params | Epochs | Train time |
|---|---|---|---|---|---|---|
| Custom CNN (from scratch) | **0.9456** | 0.9167 | 0.9450 | 1,179,127 | 30 | 72 min |
| ResNet-18 (frozen, head only) | 0.9304 | **0.9188** | 0.9304 | 11,799 | 8 | 10 min |

The two models effectively tie, which is the interesting part. The from-scratch CNN wins overall
accuracy by 1.5 points, while the transfer model edges it on macro F1 — the metric that weights a
3-sample class the same as a 178-sample one. So the CNN is better on the common classes and the
transfer model holds up slightly better across the rare tail, which is what frozen ImageNet
features are supposed to buy.

The cost side is lopsided. The transfer model reaches 0.880 validation accuracy after a single
epoch, where the CNN needs 15 epochs to pass that mark; it trains 100x fewer parameters and
finishes in 10 minutes against 72. If accuracy per unit of compute is the criterion, transfer
learning wins outright, and the from-scratch network only catches up by spending 7x the time.

Neither model has converged to its ceiling: the CNN was still improving when its 30-epoch cosine
schedule ended, and the ResNet head was still improving at epoch 8. The numbers above are what
those budgets produced, not a tuned best.

**Per-class behavior.** Both models fail on the same things. Spoon is the worst common class for
both (CNN F1 0.761, ResNet 0.747) and is confused mainly with Fork — the two are similar in
silhouette, and underwater blur removes the detail that separates them. The rest of the weak
classes are simply starved: Case (5 test crops), Plastic Bag (3), Aqua (8). At that support, one
misclassification moves F1 by 0.2, so those per-class numbers say more about the class sizes than
about either model. Classes with real support are near-solved — Lure 0.997, Bottle 0.994, Tripod
0.987 for the CNN.

Full per-class precision/recall/F1 tables are in `results/*.json`; confusion matrices are in
`results/*_confusion.png`.

### Honest limitations

- **The split is per-image, not per-object.** COU's own train/val/test division is preserved, so
  no image contributes crops to two splits — but consecutive video frames of the same physical
  object can land in different splits. Some test crops are therefore easier than a truly
  independent sample would be, and the absolute accuracies should be read as optimistic.
- **Crops come from ground-truth boxes.** This measures classification given a correct detection,
  not end-to-end detection performance.
- **23 classes, not 24.** The released YOLO split contains no Metal Rod instances.
- **904 crops were dropped** for having a side under 24px, which removes the hardest (smallest,
  most distant) objects from both training and evaluation.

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
python train.py --data data/crops --model resnet18 --epochs 8

# 3. Score both on the held-out test split
python evaluate.py --data data/crops --ckpt runs/cnn/best.pt      --split test
python evaluate.py --data data/crops --ckpt runs/resnet18/best.pt --split test
```

Evaluation uses the checkpoint's complete weights and works offline. It restores the model
on CPU before moving it to the selected device. Only ResNet training needs ImageNet weights.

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
