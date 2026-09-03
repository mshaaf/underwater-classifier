#!/bin/bash
# Full experiment: train both arms, score both on the held-out test split.
set -e
P=.venv/bin/python
$P train.py --data data/crops --model cnn --epochs 30
$P train.py --data data/crops --model resnet18 --epochs 08
$P evaluate.py --data data/crops --ckpt runs/cnn/best.pt --split test
$P evaluate.py --data data/crops --ckpt runs/resnet18/best.pt --split test
