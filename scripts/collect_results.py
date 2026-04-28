from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", type=str, default="outputs")
    parser.add_argument("--save", type=str, default="outputs/summary_results.csv")
    args = parser.parse_args()

    rows = []
    for exp_dir in sorted(Path(args.outputs).glob("*")):
        metrics_path = exp_dir / "test_metrics.csv"
        history_path = exp_dir / "history.csv"
        if not history_path.exists():
            continue
        hist = pd.read_csv(history_path)
        row = {
            "experiment_name": exp_dir.name,
            "best_val_acc": hist["val_acc"].max(),
            "best_val_epoch": int(hist.loc[hist["val_acc"].idxmax(), "epoch"]),
            "final_val_acc": hist["val_acc"].iloc[-1],
            "final_train_acc": hist["train_acc"].iloc[-1],
        }
        if metrics_path.exists():
            test_metrics = pd.read_csv(metrics_path).iloc[0].to_dict()
            row.update(test_metrics)
        rows.append(row)

    out = pd.DataFrame(rows)
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.save, index=False, encoding="utf-8-sig")
    print(out)


if __name__ == "__main__":
    main()
