"""Classification metrics, implemented from the confusion matrix → precision/recall/F1/log-loss.

Dependency-free (NumPy only) by design: deriving precision, recall, and F1 directly from the confusion matrix
provides full transparency and granular inspection of class-level errors without black-box wrappers, 
while keeping the runtime lightweight for both local execution and potential server deployment. 
All functions are vectorized.

Convention: confusion[true_class, predicted_class] = number of windows.

summarize() is used in Stage 4 (train.py), Stage 5 (evaluate.py), tests/test_unseen.py
"""
from __future__ import annotations

import numpy as np

from src.config import (
    ACTIVITIES, 
    CLASS_COUNT
)


def confusion_matrix(
    true_labels: np.ndarray, predicted_labels: np.ndarray
) -> np.ndarray:
    """Labels - Shape: [windows] int in [0, 6). Returns - Shape: [6, 6]."""
    assert true_labels.shape == predicted_labels.shape
    flat_cells = (
        true_labels.astype(np.int64) * CLASS_COUNT + predicted_labels.astype(np.int64)
    )                                                      # Shape: [windows]
    return np.bincount(flat_cells, minlength=CLASS_COUNT * CLASS_COUNT).reshape(
        CLASS_COUNT, CLASS_COUNT
    )


def per_class_metrics(confusion: np.ndarray) -> dict[str, dict[str, float]]:
    """Precision, recall, F1 and support per class. Zero-safe divisions."""
    true_positives = np.diag(confusion).astype(np.float64)   # Shape: [6]
    predicted_totals = confusion.sum(axis=0).astype(np.float64)  # Shape: [6] columns
    true_totals = confusion.sum(axis=1).astype(np.float64)     # Shape: [6] rows

    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(
            predicted_totals > 0, true_positives / predicted_totals, 0.0
        )                                                    # Shape: [6]
        recall = np.where(
            true_totals > 0, true_positives / true_totals, 0.0
        )                                                    # Shape: [6]
        precision_plus_recall = precision + recall
        f1_score = np.where(
            precision_plus_recall > 0,
            2 * precision * recall / precision_plus_recall,
            0.0
        )                                                    # Shape: [6]

    return {
        activity: {
            "precision": round(float(precision[class_id]), 4),
            "recall": round(float(recall[class_id]), 4),
            "f1": round(float(f1_score[class_id]), 4),
            "support": int(true_totals[class_id])
        }
        for class_id, activity in enumerate(ACTIVITIES)
    }


def summarize(
    true_labels: np.ndarray, predicted_labels: np.ndarray, probabilities: np.ndarray
) -> dict:
    """Full report: accuracy, macro/weighted F1, log-loss, per-class, confusion.

    probabilities - Shape: [windows, 6], rows sum to 1 (softmax output).
    """
    confusion = confusion_matrix(true_labels, predicted_labels)   # Shape: [6, 6]
    per_class = per_class_metrics(confusion)
    f1_scores = np.array(
        [per_class[activity]["f1"] for activity in ACTIVITIES]
    )                                                        # Shape: [6]
    support = np.array(
        [per_class[activity]["support"] for activity in ACTIVITIES]
    )                                                        # Shape: [6]

    epsilon = 1e-12
    true_class_probabilities = probabilities[
        np.arange(len(true_labels)), true_labels
    ]                                                        # Shape: [windows]
    log_loss = float(
        -np.log(np.clip(true_class_probabilities, epsilon, 1.0)).mean()
    )

    return {
        "accuracy": round(float((true_labels == predicted_labels).mean()), 4),
        "macro_f1": round(float(f1_scores.mean()), 4),
        "weighted_f1": round(float((f1_scores * support).sum() / support.sum()), 4),
        "log_loss": round(log_loss, 4),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist()  # rows = true, columns = predicted
    }
