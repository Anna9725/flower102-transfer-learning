from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, ResNet34_Weights, resnet18, resnet34
from torchvision.models.resnet import BasicBlock, ResNet


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden_dim = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, hidden_dim, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, channels, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, _, _ = x.shape
        scale = self.avg_pool(x)
        scale = self.fc(scale).view(batch, channels, 1, 1)
        return x * scale


class SEBasicBlock(BasicBlock):
    """ResNet BasicBlock with an SE module inserted before residual addition."""

    def __init__(self, *args, reduction: int = 16, **kwargs):
        super().__init__(*args, **kwargs)
        self.se = SEBlock(self.bn2.num_features, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


def _replace_classifier(model: nn.Module, num_classes: int) -> nn.Module:
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def _load_resnet18_weights_into_se_model(model: nn.Module) -> None:
    """Load ImageNet ResNet-18 weights into compatible layers of SE-ResNet18.

    The SE layers and the 102-class classifier remain randomly initialized.
    """
    base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    pretrained_state = base.state_dict()
    model_state = model.state_dict()
    compatible_state = {
        k: v for k, v in pretrained_state.items()
        if k in model_state and model_state[k].shape == v.shape and not k.startswith("fc.")
    }
    model_state.update(compatible_state)
    model.load_state_dict(model_state, strict=True)


def build_model(
    model_name: str = "resnet18",
    num_classes: int = 102,
    pretrained: bool = True,
) -> nn.Module:
    """Build ResNet or SE-ResNet model for Flowers102 classification."""
    model_name = model_name.lower()

    if model_name == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet18(weights=weights)
        model = _replace_classifier(model, num_classes)
        return model

    if model_name == "resnet34":
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet34(weights=weights)
        model = _replace_classifier(model, num_classes)
        return model

    if model_name == "se_resnet18":
        model = ResNet(SEBasicBlock, [2, 2, 2, 2], num_classes=num_classes)
        if pretrained:
            _load_resnet18_weights_into_se_model(model)
        return model

    raise ValueError(f"Unsupported model_name: {model_name}")


def get_parameter_groups(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> Tuple[Dict, Dict]:
    """Return parameter groups with smaller lr for backbone and larger lr for classifier."""
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("fc."):
            head_params.append(param)
        else:
            backbone_params.append(param)

    return (
        {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay},
        {"params": head_params, "lr": head_lr, "weight_decay": weight_decay},
    )
