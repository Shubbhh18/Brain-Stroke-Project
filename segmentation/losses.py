from __future__ import annotations

import torch
import torch.nn as nn


def dice_coef(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    pred, target: (N,1,H,W) in [0,1] for pred; {0,1} for target
    """
    pred = pred.contiguous()
    target = target.contiguous()
    inter = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2 * inter + eps) / (union + eps)
    return dice.mean()


def iou_coef(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inter = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) - inter
    iou = (inter + eps) / (union + eps)
    return iou.mean()


class DiceBCELoss(nn.Module):
    def __init__(self, dice_weight: float = 0.6):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = self.bce(logits, target)
        prob = torch.sigmoid(logits)
        dice = 1.0 - dice_coef(prob, target)
        return (1 - self.dice_weight) * bce + self.dice_weight * dice

