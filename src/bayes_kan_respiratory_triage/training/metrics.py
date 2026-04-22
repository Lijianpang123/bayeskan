from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


def compute_patient_level_metrics(
    *,
    y_true: list[int],
    y_pred: list[int],
    y_prob: np.ndarray,
) -> dict[str, float]:
    metrics = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    try:
        metrics["macro_auroc"] = float(
            roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        )
    except ValueError:
        metrics["macro_auroc"] = math.nan
    return metrics
