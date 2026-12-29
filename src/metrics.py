"""Evaluation metrics used in the report."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def compute_ece(probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error with equal-width confidence bins."""
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lower, upper in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lower) & (confidences <= upper)
        if not np.any(mask):
            continue
        ece += mask.mean() * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece)


def summarize_predictions(probabilities: np.ndarray, labels: np.ndarray,
                          class_names: list[str]) -> dict:
    """Compute accuracy, macro precision/recall/F1, ECE and Brier score."""
    predictions = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=list(range(len(class_names))),
        average=None, zero_division=0)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0)
    cm = confusion_matrix(labels, predictions, labels=list(range(len(class_names))))
    one_hot = np.eye(len(class_names))[labels]
    brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    return {
        "accuracy": float((predictions == labels).mean()),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f_macro),
        "ece": compute_ece(probabilities, labels),
        "brier": brier,
        "per_class": [
            {"class": name, "precision": float(p), "recall": float(r),
             "f1": float(f), "support": int(s)}
            for name, p, r, f, s in zip(class_names, precision, recall, f1, support)
        ],
        "confusion_matrix": cm.tolist(),
    }
