#!/usr/bin/env bash
set -e

python train.py --config configs/baseline_resnet18.yaml
python train.py --config configs/scratch_resnet18.yaml
python train.py --config configs/se_resnet18.yaml
python train.py --config configs/baseline_resnet18_lr_small.yaml
python train.py --config configs/baseline_resnet18_epoch50.yaml
