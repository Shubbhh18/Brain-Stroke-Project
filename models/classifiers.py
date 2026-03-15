from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import timm
import torch
import torch.nn as nn


@dataclass(frozen=True)
class ClassifierSpec:
    model_name: str
    input_size: int


def create_timm_classifier(model_name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    return model


def freeze_backbone(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = False

    # keep classifier head trainable for common timm models
    for attr in ["classifier", "fc", "head"]:
        if hasattr(model, attr):
            head = getattr(model, attr)
            if isinstance(head, nn.Module):
                for p in head.parameters():
                    p.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = True

