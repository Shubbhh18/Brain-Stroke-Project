from __future__ import annotations

from typing import Tuple

import albumentations as A


def build_classification_transforms(
    input_size: int,
    is_train: bool,
    rotate_limit: int,
    hflip_p: float,
    contrast_limit: float,
    gauss_noise_var_limit: Tuple[float, float],
):
    if is_train:
        return A.Compose(
            [
                A.Resize(input_size, input_size),
                A.Rotate(limit=rotate_limit, p=0.7),
                A.HorizontalFlip(p=hflip_p),
                A.RandomBrightnessContrast(contrast_limit=contrast_limit, p=0.5),
                A.GaussNoise(var_limit=gauss_noise_var_limit, p=0.35),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
    return A.Compose(
        [
            A.Resize(input_size, input_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def build_segmentation_transforms(input_size: int, is_train: bool):
    if is_train:
        return A.Compose(
            [
                A.Resize(input_size, input_size),
                A.Rotate(limit=15, p=0.7),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(contrast_limit=0.15, p=0.5),
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.35),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
    return A.Compose(
        [
            A.Resize(input_size, input_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

