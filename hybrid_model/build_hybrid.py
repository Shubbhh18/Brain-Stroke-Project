from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from utils.io import load_json, load_yaml, make_project_paths, save_json
from utils.logging_utils import setup_logger


def _load_metrics(metrics_path: Path) -> Dict[str, Any]:
    d = load_json(metrics_path)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--metrics_dir", default=None, help="Override metrics dir (default outputs/metrics)")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    paths = make_project_paths(Path(".").resolve(), cfg["project"]["output_dir"])
    run_name = f"hybrid_build_{time.strftime('%Y%m%d_%H%M%S')}"
    logger = setup_logger(run_name, paths.logs / f"{run_name}.log")

    metrics_dir = Path(args.metrics_dir) if args.metrics_dir else paths.metrics
    metric_files = sorted(metrics_dir.glob("clf_*_metrics.json"))
    if not metric_files:
        raise FileNotFoundError(f"No classifier metrics found under: {metrics_dir}")

    selection_metric = cfg["hybrid"]["selection_metric"]
    rows = []
    for f in metric_files:
        d = _load_metrics(f)
        score = float(d["val"].get(selection_metric, float("nan")))
        rows.append((score, d))

    rows = [r for r in rows if not np.isnan(r[0])]
    rows.sort(key=lambda x: x[0], reverse=True)
    if len(rows) < 2:
        raise RuntimeError("Need at least 2 completed classifier runs with valid selection metric.")

    best_a = rows[0][1]
    best_b = rows[1][1]
    logger.info(f"Selected models: A={best_a['model_key']} ({rows[0][0]:.4f}) | B={best_b['model_key']} ({rows[1][0]:.4f})")

    hybrid = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "selection_metric": selection_metric,
        "strategy": cfg["hybrid"]["strategy"],
        "weights": cfg["hybrid"]["weights"],
        "model_a": {
            "model_key": best_a["model_key"],
            "model_name": best_a["model_name"],
            "checkpoint": best_a["checkpoint"],
            "input_size": best_a["input_size"],
        },
        "model_b": {
            "model_key": best_b["model_key"],
            "model_name": best_b["model_name"],
            "checkpoint": best_b["checkpoint"],
            "input_size": best_b["input_size"],
        },
        "class_names": cfg["classification"]["class_names"],
    }

    out_path = paths.outputs / "hybrid" / "hybrid_config.json"
    save_json(out_path, hybrid)
    logger.info(f"Saved hybrid config: {out_path}")


if __name__ == "__main__":
    main()

