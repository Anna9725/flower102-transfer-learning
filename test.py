from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn

from src.data import get_dataloaders
from src.engine import evaluate
from src.models import build_model
from src.utils import ensure_dir, get_device, load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained checkpoint.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config. If omitted, use checkpoint config.")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = load_config(args.config) if args.config else checkpoint["config"]
    device = get_device()

    _, _, test_loader = get_dataloaders(
        data_root=config.get("data_root", "./data"),
        image_size=int(config.get("image_size", 224)),
        batch_size=int(config.get("batch_size", 32)),
        num_workers=int(config.get("num_workers", 4)),
        download=False,
    )

    model = build_model(
        model_name=config.get("model_name", "resnet18"),
        num_classes=int(config.get("num_classes", 102)),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    metrics, preds, targets = evaluate(model, test_loader, criterion, device, desc="Test")
    print(f"Test loss: {metrics['loss']:.4f}")
    print(f"Test acc : {metrics['acc']:.4f}")
    print(f"Test mAP : {metrics.get('mAP', float('nan')):.4f}")

    exp_name = config["experiment_name"]
    output_dir = ensure_dir(Path(config.get("output_dir", "./outputs")) / exp_name)

    report = classification_report(targets.numpy(), preds.numpy(), output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(output_dir / "test_classification_report.csv", encoding="utf-8-sig")

    cm = confusion_matrix(targets.numpy(), preds.numpy())
    pd.DataFrame(cm).to_csv(output_dir / "test_confusion_matrix.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame([{"test_loss": metrics["loss"], "test_acc": metrics["acc"], "test_mAP": metrics.get("mAP", float("nan"))}]).to_csv(
        output_dir / "test_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(f"Saved test reports to {output_dir}")


if __name__ == "__main__":
    main()
