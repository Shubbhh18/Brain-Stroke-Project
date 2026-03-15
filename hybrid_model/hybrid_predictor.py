from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn

from utils.seed import get_device


@dataclass(frozen=True)
class ModelBundle:
    model: nn.Module
    input_size: int
    model_key: str
    checkpoint_path: Path


def _load_timm_from_ckpt(checkpoint_path: Path, model_name: str, num_classes: int, device: torch.device) -> nn.Module:
    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model


class HybridPredictor:
    def __init__(self, hybrid_cfg: Dict[str, Any], device_pref: str = "auto"):
        self.hybrid_cfg = hybrid_cfg
        self.class_names = list(hybrid_cfg["class_names"])
        self.device = get_device(device_pref)
        self.strategy = hybrid_cfg["strategy"]
        self.w_a = float(hybrid_cfg["weights"]["model_a"])
        self.w_b = float(hybrid_cfg["weights"]["model_b"])

        a = hybrid_cfg["model_a"]
        b = hybrid_cfg["model_b"]
        self.model_a = ModelBundle(
            model=_load_timm_from_ckpt(Path(a["checkpoint"]), a["model_name"], len(self.class_names), self.device),
            input_size=int(a["input_size"]),
            model_key=str(a["model_key"]),
            checkpoint_path=Path(a["checkpoint"]),
        )
        self.model_b = ModelBundle(
            model=_load_timm_from_ckpt(Path(b["checkpoint"]), b["model_name"], len(self.class_names), self.device),
            input_size=int(b["input_size"]),
            model_key=str(b["model_key"]),
            checkpoint_path=Path(b["checkpoint"]),
        )

    @torch.no_grad()
    def predict_proba(self, x_a: torch.Tensor, x_b: torch.Tensor) -> np.ndarray:
        """
        x_a: (1,3,H,W) preprocessed for model A size
        x_b: (1,3,H,W) preprocessed for model B size
        """
        logits_a = self.model_a.model(x_a.to(self.device))
        logits_b = self.model_b.model(x_b.to(self.device))
        p_a = torch.softmax(logits_a, dim=1).cpu().numpy()[0]
        p_b = torch.softmax(logits_b, dim=1).cpu().numpy()[0]
        if self.strategy != "weighted_averaging":
            # default to weighted averaging for now
            pass
        p = self.w_a * p_a + self.w_b * p_b
        p = p / (p.sum() + 1e-8)
        return p

