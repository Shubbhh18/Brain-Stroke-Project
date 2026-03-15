from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from dataset.label_mapping import ENGLISH_CLASS_ORDER, TURKISH_TO_ENGLISH
from dataset.path_resolver import resolve_dataset_path


def _read_grayscale(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return img


@dataclass(frozen=True)
class Sample:
    path: Path
    label_name: str
    label_idx: int


class StrokeClassificationDataset(Dataset):
    def __init__(
        self,
        samples: List[Sample],
        transform=None,
        to_rgb: bool = True,
    ):
        self.samples = samples
        self.transform = transform
        self.to_rgb = to_rgb

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = _read_grayscale(s.path)
        if self.to_rgb:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if self.transform is not None:
            out = self.transform(image=img)
            img = out["image"]
        # Albumentations returns HWC, convert to CHW float tensor
        if isinstance(img, np.ndarray):
            img = img.transpose(2, 0, 1).astype(np.float32)
            img = torch.from_numpy(img)
        y = torch.tensor(s.label_idx, dtype=torch.long)
        return img, y, str(s.path)


def build_classification_samples(dataset_root: Path, class_dirs_cfg: Dict[str, str]) -> List[Sample]:
    """
    class_dirs_cfg:
      normal: "Inme Yok"
      ischemic: "Iskemi/PNG"
      hemorrhagic: "Kanama/PNG"
    """
    out: List[Sample] = []
    # Map config keys to English label names
    key_to_label = {"normal": "Normal", "ischemic": "Ischemic", "hemorrhagic": "Hemorrhagic"}
    class_to_idx = {c: i for i, c in enumerate(ENGLISH_CLASS_ORDER)}
    for key, rel in class_dirs_cfg.items():
        label = key_to_label.get(key, key)
        label = TURKISH_TO_ENGLISH.get(label, label)
        label_idx = class_to_idx[label]
        p = resolve_dataset_path(dataset_root, rel)
        files = []
        for ext in [".png", ".jpg", ".jpeg"]:
            files.extend(list(p.rglob(f"*{ext}")))
        for f in sorted(files):
            out.append(Sample(path=f, label_name=label, label_idx=label_idx))
    return out

