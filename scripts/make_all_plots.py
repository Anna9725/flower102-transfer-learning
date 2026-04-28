from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

experiments = [
    "baseline_resnet18",
    "scratch_resnet18",
    "se_resnet18",
    "baseline_resnet18_lr_small",
    "baseline_resnet18_epoch50",
]

for exp in experiments:
    history_path = Path("outputs") / exp / "history.csv"
    output_dir = Path("outputs") / exp
    output_dir.mkdir(parents=True, exist_ok=True)

    if not history_path.exists():
        print(f"Skip {exp}: history.csv not found")
        continue

    df = pd.read_csv(history_path)

    plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["train_loss"], label="train_loss")
    plt.plot(df["epoch"], df["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{exp} - Loss Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["train_acc"], label="train_acc")
    plt.plot(df["epoch"], df["val_acc"], label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{exp} - Accuracy Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["val_mAP"], label="val_mAP")
    plt.xlabel("Epoch")
    plt.ylabel("mAP")
    plt.title(f"{exp} - Validation mAP Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "map_curve.png", dpi=200)
    plt.close()

    print(f"Saved plots for {exp}")

print("All plots generated.")