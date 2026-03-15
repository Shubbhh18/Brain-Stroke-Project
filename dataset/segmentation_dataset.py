from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from dataset.path_resolver import resolve_dataset_path


def _read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def _read_mask(path: Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Failed to read mask: {path}")
    # ensure binary-ish 0/1
    m = (m > 0).astype(np.uint8)
    return m


@dataclass(frozen=True)
class SegSample:
    image_path: Path
    mask_path: Path


class StrokeSegmentationDataset(Dataset):
    def __init__(self, samples: List[SegSample], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = _read_rgb(s.image_path)
        mask = _read_mask(s.mask_path)
        if self.transform is not None:
            out = self.transform(image=img, mask=mask)
            img, mask = out["image"], out["mask"]

        if isinstance(img, np.ndarray):
            img = img.transpose(2, 0, 1).astype(np.float32)
            img = torch.from_numpy(img)

        if isinstance(mask, np.ndarray):
            mask = mask.astype(np.float32)
            mask = torch.from_numpy(mask).unsqueeze(0)  # 1xHxW

        return img, mask, str(s.image_path)


def build_segmentation_samples(dataset_root: Path, image_rel_dirs: List[str], mask_rel_dirs: List[str]) -> List[SegSample]:
    samples: List[SegSample] = []
    for img_rel, m_rel in zip(image_rel_dirs, mask_rel_dirs):
        try:
            img_dir = resolve_dataset_path(dataset_root, img_rel)
            mask_dir = resolve_dataset_path(dataset_root, m_rel)
        except FileNotFoundError:
            continue
        img_files = sorted(list(img_dir.glob("*.png")))
        for img_path in img_files:
            mask_path = mask_dir / img_path.name
            if mask_path.exists():
                samples.append(SegSample(image_path=img_path, mask_path=mask_path))
    return samples

