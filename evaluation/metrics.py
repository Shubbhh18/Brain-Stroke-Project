from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    roc_auc_ovr: float
    confusion_matrix: np.ndarray


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray, num_classes: int) -> ClassificationMetrics:
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    # multiclass ROC-AUC
    try:
        auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr"))
    except Exception:
        auc = float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    return ClassificationMetrics(
        accuracy=acc,
        precision_macro=prec,
        recall_macro=rec,
        f1_macro=f1,
        roc_auc_ovr=auc,
        confusion_matrix=cm,
    )


def compute_roc_curves_ovr(y_true: np.ndarray, y_proba: np.ndarray, class_names: List[str]) -> Dict[str, Dict[str, np.ndarray]]:
    roc_data: Dict[str, Dict[str, np.ndarray]] = {}
    y_true_oh = np.eye(len(class_names))[y_true]
    for i, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true_oh[:, i], y_proba[:, i])
        try:
            auc = roc_auc_score(y_true_oh[:, i], y_proba[:, i])
        except Exception:
            auc = float("nan")
        roc_data[name] = {"fpr": fpr, "tpr": tpr, "auc": auc}
    return roc_data

