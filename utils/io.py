from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def load_yaml(path: str | os.PathLike) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(path: str | os.PathLike, data: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str | os.PathLike) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    outputs: Path
    checkpoints: Path
    logs: Path
    plots: Path
    metrics: Path
    reports: Path


def make_project_paths(project_root: str | os.PathLike, output_dir: str) -> ProjectPaths:
    root = Path(project_root).resolve()
    outputs = (root / output_dir).resolve()
    checkpoints = outputs / "checkpoints"
    logs = outputs / "logs"
    plots = outputs / "plots"
    metrics = outputs / "metrics"
    reports = outputs / "reports"
    for p in [outputs, checkpoints, logs, plots, metrics, reports]:
        p.mkdir(parents=True, exist_ok=True)
    return ProjectPaths(
        root=root,
        outputs=outputs,
        checkpoints=checkpoints,
        logs=logs,
        plots=plots,
        metrics=metrics,
        reports=reports,
    )

