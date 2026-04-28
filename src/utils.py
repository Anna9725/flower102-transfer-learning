from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ExperimentLogger:
    """A thin wrapper supporting none, wandb and swanlab."""

    def __init__(self, logger_name: str, project_name: str, experiment_name: str, config: Dict[str, Any]):
        self.logger_name = (logger_name or "none").lower()
        self.run = None

        if self.logger_name == "wandb":
            import wandb
            self.run = wandb.init(project=project_name, name=experiment_name, config=config)
        elif self.logger_name == "swanlab":
            import swanlab
            self.run = swanlab.init(project=project_name, experiment_name=experiment_name, config=config)
        elif self.logger_name == "none":
            self.run = None
        else:
            raise ValueError(f"Unsupported logger: {logger_name}")

    def log(self, metrics: Dict[str, Any], step: int | None = None) -> None:
        if self.logger_name == "wandb" and self.run is not None:
            import wandb
            wandb.log(metrics, step=step)
        elif self.logger_name == "swanlab" and self.run is not None:
            import swanlab
            swanlab.log(metrics, step=step)

    def finish(self) -> None:
        if self.logger_name == "wandb" and self.run is not None:
            import wandb
            wandb.finish()
        elif self.logger_name == "swanlab" and self.run is not None:
            import swanlab
            swanlab.finish()
