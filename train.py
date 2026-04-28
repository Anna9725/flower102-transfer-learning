from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from src.data import get_dataloaders
from src.engine import evaluate, train_one_epoch
from src.models import build_model, get_parameter_groups
from src.utils import ExperimentLogger, ensure_dir, get_device, load_config, save_json, set_seed


def build_optimizer(config, model):
    param_groups = get_parameter_groups(
        model,
        backbone_lr=float(config["backbone_lr"]),
        head_lr=float(config["head_lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    name = config.get("optimizer", "adamw").lower()
    if name == "adamw":
        return torch.optim.AdamW(param_groups)
    if name == "sgd":
        return torch.optim.SGD(param_groups, momentum=0.9)
    raise ValueError(f"Unsupported optimizer: {name}")


def build_scheduler(config, optimizer):
    name = config.get("scheduler", "cosine").lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(config["epochs"]))
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    if name == "none":
        return None
    raise ValueError(f"Unsupported scheduler: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(int(config.get("seed", 42)))
    device = get_device()

    exp_name = config["experiment_name"]
    output_dir = ensure_dir(Path(config.get("output_dir", "./outputs")) / exp_name)
    save_dir = ensure_dir(config.get("save_dir", "./checkpoints"))
    save_json(config, output_dir / "config.json")

    train_loader, val_loader, _ = get_dataloaders(
        data_root=config.get("data_root", "./data"),
        image_size=int(config.get("image_size", 224)),
        batch_size=int(config.get("batch_size", 32)),
        num_workers=int(config.get("num_workers", 4)),
        download=False,
    )

    model = build_model(
        model_name=config.get("model_name", "resnet18"),
        num_classes=int(config.get("num_classes", 102)),
        pretrained=bool(config.get("pretrained", True)),
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=float(config.get("label_smoothing", 0.0)))
    optimizer = build_optimizer(config, model)
    scheduler = build_scheduler(config, optimizer)
    logger = ExperimentLogger(
        logger_name=config.get("logger", "none"),
        project_name=config.get("project_name", "flower102-transfer-learning"),
        experiment_name=exp_name,
        config=config,
    )

    best_val_acc = 0.0
    history = []
    best_path = save_dir / f"{exp_name}_best.pth"

    for epoch in range(1, int(config["epochs"]) + 1):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_metrics, _, _ = evaluate(model, val_loader, criterion, device, desc=f"Val Epoch {epoch}")

        if scheduler is not None:
            scheduler.step()

        current_lrs = [group["lr"] for group in optimizer.param_groups]
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "val_mAP": val_metrics.get("mAP", float("nan")),
            "backbone_lr": current_lrs[0],
            "head_lr": current_lrs[1] if len(current_lrs) > 1 else current_lrs[0],
        }
        history.append(row)
        logger.log(row, step=epoch)
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False, encoding="utf-8-sig")

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={row['train_loss']:.4f}, train_acc={row['train_acc']:.4f}, "
            f"val_loss={row['val_loss']:.4f}, val_acc={row['val_acc']:.4f}, val_mAP={row['val_mAP']:.4f}"
        )

        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "best_val_acc": best_val_acc,
                },
                best_path,
            )
            print(f"Saved best checkpoint to {best_path} with val_acc={best_val_acc:.4f}")

    logger.finish()
    print(f"Training finished. Best val_acc={best_val_acc:.4f}. Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
