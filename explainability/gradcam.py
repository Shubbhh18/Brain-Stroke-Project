from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn


@dataclass
class GradCamResult:
    heatmap: np.ndarray  # HxW float in [0,1]
    overlay: np.ndarray  # HxWx3 uint8 RGB


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        def fwd_hook(_, __, output):
            self.activations = output.detach()

        def bwd_hook(_, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(fwd_hook)
        self.target_layer.register_full_backward_hook(bwd_hook)

    def __call__(self, x: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """
        Returns heatmap for a single image tensor (1,C,H,W) in [0,1].
        """
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(torch.argmax(logits, dim=1).item())
        score = logits[:, class_idx].sum()
        score.backward(retain_graph=True)

        acts = self.activations  # (1,C,h,w)
        grads = self.gradients  # (1,C,h,w)
        weights = grads.mean(dim=(2, 3), keepdim=True)  # (1,C,1,1)
        cam = (weights * acts).sum(dim=1, keepdim=False)  # (1,h,w)
        cam = torch.relu(cam)
        cam = cam.squeeze(0)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy()


def overlay_heatmap_on_image(img_rgb_uint8: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """
    img_rgb_uint8: HxWx3 uint8 RGB
    heatmap: HxW float in [0,1]
    """
    h, w = img_rgb_uint8.shape[:2]
    hm = cv2.resize(heatmap, (w, h))
    hm_color = cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    hm_color = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)
    overlay = (alpha * hm_color + (1 - alpha) * img_rgb_uint8).astype(np.uint8)
    return overlay


def find_last_conv_layer(model: nn.Module) -> nn.Module:
    """
    Best-effort: return the last Conv2d module found.
    Works well for ResNet/EfficientNet-style CNNs.
    """
    last = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise ValueError("No Conv2d layer found for Grad-CAM. Provide target_layer manually.")
    return last

