"""Evaluation metrics, with the emphasis on occlusion *recall* (safety)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)

from .occlusion import OCCLUDER_KINDS

COVERAGE_BINS = ((0.05, 0.15), (0.15, 0.30), (0.30, 1.01))


def threshold_for_recall(y_true: np.ndarray, probs: np.ndarray, target_recall: float) -> float:
    """Highest threshold whose recall is >= ``target_recall`` (keeps precision as high as possible)."""
    _, recall, thresholds = precision_recall_curve(y_true, probs)
    ok = np.where(recall[:-1] >= target_recall)[0]
    return float(thresholds[ok[-1]]) if len(ok) else float(thresholds[0])


def occlusion_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) == 2
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "false_negative_rate": float(fn / max(fn + tp, 1)),
        "false_positive_rate": float(fp / max(fp + tn, 1)),
        "roc_auc": float(roc_auc_score(y_true, probs)) if has_both else None,
        "average_precision": float(average_precision_score(y_true, probs)) if has_both else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def classification_metrics(y_true: np.ndarray, pred: np.ndarray, occluded: np.ndarray) -> dict:
    """Sign accuracy overall and split by clean / occluded images."""
    correct = pred == y_true

    def acc(mask: np.ndarray) -> float | None:
        return float(correct[mask].mean()) if mask.any() else None

    return {
        "accuracy": float(correct.mean()),
        "accuracy_clean": acc(occluded == 0),
        "accuracy_occluded": acc(occluded == 1),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
    }


def recall_breakdown(probs: np.ndarray, threshold: float, occluded: np.ndarray, kind: np.ndarray, coverage: np.ndarray) -> dict:
    """Recall on occluded samples only, by occluder type and by coverage bucket."""
    detected = probs >= threshold
    by_kind, by_cov = {}, {}
    for k, name in enumerate(OCCLUDER_KINDS):
        mask = (occluded == 1) & (kind == k)
        by_kind[name] = {"n": int(mask.sum()), "recall": float(detected[mask].mean()) if mask.any() else None}
    for lo, hi in COVERAGE_BINS:
        mask = (occluded == 1) & (coverage >= lo) & (coverage < hi)
        by_cov[f"{lo:.2f}-{min(hi, 1.0):.2f}"] = {"n": int(mask.sum()), "recall": float(detected[mask].mean()) if mask.any() else None}
    return {"by_occluder": by_kind, "by_coverage": by_cov}
