from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def build_transforms(image_size: int = 224):
    """Build train and evaluation transforms for ImageNet-style fine-tuning."""
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])
    return train_transform, eval_transform


def get_dataloaders(
    data_root: str = "./data",
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    download: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Return train, val and test dataloaders for Oxford Flowers102."""
    data_root = str(Path(data_root))
    train_transform, eval_transform = build_transforms(image_size)

    train_dataset = datasets.Flowers102(
        root=data_root,
        split="train",
        transform=train_transform,
        download=download,
    )
    val_dataset = datasets.Flowers102(
        root=data_root,
        split="val",
        transform=eval_transform,
        download=download,
    )
    test_dataset = datasets.Flowers102(
        root=data_root,
        split="test",
        transform=eval_transform,
        download=download,
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
