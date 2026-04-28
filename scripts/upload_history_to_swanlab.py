from pathlib import Path
import json
import pandas as pd
import swanlab

project_name = "flower102-transfer-learning"

experiments = [
    "baseline_resnet18",
    "scratch_resnet18",
    "se_resnet18",
    "baseline_resnet18_lr_small",
    "baseline_resnet18_epoch50",
]

for exp in experiments:
    history_path = Path("outputs") / exp / "history.csv"
    config_path = Path("outputs") / exp / "config.json"
    metrics_path = Path("outputs") / exp / "test_metrics.csv"

    if not history_path.exists():
        print(f"跳过 {exp}: 没有找到 {history_path}")
        continue

    config = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

    run = swanlab.init(
        project=project_name,
        experiment_name=exp,
        description=f"History upload for {exp}",
        config=config,
    )

    df = pd.read_csv(history_path)

    for _, row in df.iterrows():
        swanlab.log({
            "epoch": int(row["epoch"]),
            "train_loss": float(row["train_loss"]),
            "val_loss": float(row["val_loss"]),
            "train_acc": float(row["train_acc"]),
            "val_acc": float(row["val_acc"]),
            "val_mAP": float(row["val_mAP"]),
            "backbone_lr": float(row["backbone_lr"]),
            "head_lr": float(row["head_lr"]),
        })

    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path).iloc[0].to_dict()
        swanlab.log({
            "test_loss": float(metrics.get("test_loss", 0)),
            "test_acc": float(metrics.get("test_acc", 0)),
            "test_mAP": float(metrics.get("test_mAP", 0)),
        })

    swanlab.finish()
    print(f"已上传 {exp}")

print("全部实验已上传到 SwanLab。")