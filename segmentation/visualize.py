from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def overlay_mask(img_rgb_uint8: np.ndarray, mask01: np.ndarray, color: Tuple[int, int, int] = (255, 0, 0), alpha: float = 0.35) -> np.ndarray:
    """
    img_rgb_uint8: HxWx3 RGB uint8
    mask01: HxW (0/1)
    """
    overlay = img_rgb_uint8.copy()
    c = np.array(color, dtype=np.uint8).reshape(1, 1, 3)
    overlay[mask01.astype(bool)] = (alpha * c + (1 - alpha) * overlay[mask01.astype(bool)]).astype(np.uint8)
    return overlay


def highlight_lesion(img_rgb_uint8: np.ndarray, mask01: np.ndarray) -> np.ndarray:
    """
    Simple visualization: lesion kept bright, background slightly dimmed.
    """
    out = img_rgb_uint8.copy().astype(np.float32)
    out *= 0.75
    out[mask01.astype(bool)] = img_rgb_uint8[mask01.astype(bool)].astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)

