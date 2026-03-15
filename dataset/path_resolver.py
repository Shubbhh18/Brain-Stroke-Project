from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List


DATASET_PATH_ALIASES: Dict[str, List[str]] = {
    "normal": ["normal", "Inme Yok", "İnme Yok"],
    "ischemic": ["ischemic", "Iskemi", "İskemi"],
    "ischemic/png": ["ischemic/PNG", "Iskemi/PNG", "İskemi/PNG"],
    "hemorrhagic": ["hemorrhagic", "Kanama"],
    "hemorrhagic/png": ["hemorrhagic/PNG", "Kanama/PNG"],
    "segmentation/session_1/images": [
        "segmentation/session_1/images",
        "YarismaVeriSeti_1_Oturum/PNG",
        "YarısmaVeriSeti_1_Oturum/PNG",
    ],
    "segmentation/session_1/masks": [
        "segmentation/session_1/masks",
        "YarismaVeriSeti_1_Oturum/MASKS",
        "YarısmaVeriSeti_1_Oturum/MASKS",
    ],
    "segmentation/session_2/images": [
        "segmentation/session_2/images",
        "YarismaVeriSeti_2_Oturum/PNG",
        "YarısmaVeriSeti_2_Oturum/PNG",
    ],
    "segmentation/session_2/masks": [
        "segmentation/session_2/masks",
        "YarismaVeriSeti_2_Oturum/MASKS",
        "YarısmaVeriSeti_2_Oturum/MASKS",
    ],
}


def iter_candidate_paths(dataset_root: Path, logical_rel_path: str) -> Iterable[Path]:
    seen = set()
    for candidate in [logical_rel_path, *DATASET_PATH_ALIASES.get(logical_rel_path, [])]:
        normalized = candidate.replace("\\", "/").strip("/")
        if normalized in seen:
            continue
        seen.add(normalized)
        yield dataset_root / Path(normalized)


def resolve_dataset_path(dataset_root: Path, logical_rel_path: str) -> Path:
    for candidate in iter_candidate_paths(dataset_root, logical_rel_path):
        if candidate.exists():
            return candidate

    tried = ", ".join(str(path.relative_to(dataset_root)) for path in iter_candidate_paths(dataset_root, logical_rel_path))
    raise FileNotFoundError(
        f"Could not resolve dataset path '{logical_rel_path}' under '{dataset_root}'. Tried: {tried}"
    )
