from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def _infer_group_from_filename(path: Path, prefix_digits: int = 3) -> str:
    """
    Best-effort grouping to reduce slice leakage.
    Uses leading digits from filename as a pseudo patient/study id if present.
    Falls back to parent directory name.
    """
    stem = path.stem
    m = re.match(r"^(\d+)", stem)
    if m:
        digits = m.group(1)
        return digits[: max(1, prefix_digits)]
    return path.parent.name


@dataclass(frozen=True)
class SplitResult:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def group_split(
    items: Sequence[Path],
    train: float,
    val: float,
    test: float,
    seed: int,
    group_strategy: str = "filename_prefix",
    filename_prefix_digits: int = 3,
) -> SplitResult:
    assert abs((train + val + test) - 1.0) < 1e-6
    n = len(items)
    idx = np.arange(n)

    if group_strategy == "none":
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
        n_train = int(train * n)
        n_val = int(val * n)
        train_idx = idx[:n_train]
        val_idx = idx[n_train : n_train + n_val]
        test_idx = idx[n_train + n_val :]
        return SplitResult(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)

    if group_strategy == "parent_dir":
        groups = np.array([p.parent.name for p in items])
    else:
        groups = np.array([_infer_group_from_filename(p, prefix_digits=filename_prefix_digits) for p in items])

    gss1 = GroupShuffleSplit(n_splits=1, test_size=test, random_state=seed)
    train_val_idx, test_idx = next(gss1.split(idx, groups=groups))

    # split train_val into train/val
    val_frac_of_trainval = val / (train + val)
    groups_tv = groups[train_val_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_frac_of_trainval, random_state=seed + 1)
    train_idx_rel, val_idx_rel = next(gss2.split(train_val_idx, groups=groups_tv))
    train_idx = train_val_idx[train_idx_rel]
    val_idx = train_val_idx[val_idx_rel]
    return SplitResult(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)

