from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from tqdm import tqdm


def _macro_map_from_probs(probs: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute macro mAP for single-label multi-class classification.

    Each class is treated as a one-vs-rest binary problem. This metric is optional
    in this task; Top-1 Accuracy remains the primary metric.
    """
    try:
        from sklearn.metrics import average_precision_score
        num_classes = probs.shape[1]
        y_true = np.eye(num_classes, dtype=np.int32)[targets.numpy()]
        return float(average_precision_score(y_true, probs.numpy(), average="macro"))
    except Exception:
        return float("nan")


@torch.no_grad()
def accuracy_top1(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    correct = (preds == targets).sum().item()
    total = targets.numel()
    return correct / max(total, 1)


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> Dict[str, float]:
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    progress = tqdm(loader, desc=f"Train Epoch {epoch}", leave=False)
    for images, targets in progress:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        running_correct += (torch.argmax(logits, dim=1) == targets).sum().item()
        running_total += batch_size

        progress.set_postfix({
            "loss": running_loss / max(running_total, 1),
            "acc": running_correct / max(running_total, 1),
        })

    return {
        "loss": running_loss / max(running_total, 1),
        "acc": running_correct / max(running_total, 1),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    desc: str = "Eval",
) -> Tuple[Dict[str, float], torch.Tensor, torch.Tensor]:
    model.eval()
    running_loss = 0.0
    running_correct = 0
    running_total = 0
    all_preds = []
    all_targets = []
    all_probs = []

    progress = tqdm(loader, desc=desc, leave=False)
    for images, targets in progress:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        running_correct += (preds == targets).sum().item()
        running_total += batch_size
        all_preds.append(preds.cpu())
        all_targets.append(targets.cpu())
        all_probs.append(probs.cpu())

        progress.set_postfix({
            "loss": running_loss / max(running_total, 1),
            "acc": running_correct / max(running_total, 1),
        })

    preds_tensor = torch.cat(all_preds)
    targets_tensor = torch.cat(all_targets)
    probs_tensor = torch.cat(all_probs)
    metrics = {
        "loss": running_loss / max(running_total, 1),
        "acc": running_correct / max(running_total, 1),
        "mAP": _macro_map_from_probs(probs_tensor, targets_tensor),
    }
    return metrics, preds_tensor, targets_tensor
