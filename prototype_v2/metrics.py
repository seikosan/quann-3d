"""Evaluation metrics: accuracy, AUROC, ECE."""
from __future__ import annotations

import numpy as np
import torch


def accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Fraction of correct predictions.

    Args:
        pred: (N,) predicted class indices.
        target: (N,) true class indices.

    Returns:
        Accuracy in [0, 1]; 0.0 for empty input.
    """
    if pred.numel() == 0:
        return 0.0
    return float((pred == target).float().mean().item())


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve (label 1 = OOD, 0 = in-distribution).

    Args:
        scores: (N,) higher = more OOD.
        labels: (N,) 0/1.

    Returns:
        AUROC in [0, 1]; NaN if only one class is present.
    """
    from sklearn.metrics import roc_auc_score

    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def expected_calibration_error(conf: torch.Tensor, correct: torch.Tensor, n_bins: int = 15) -> float:
    """ECE = sum_b (n_b/n) * |acc_b - conf_b| over equal-width bins on [0, 1].

    Args:
        conf: (N,) confidence values in [0, 1].
        correct: (N,) bool, whether the prediction was correct.
        n_bins: number of equal-width bins.

    Returns:
        ECE in [0, 1]; 0.0 for empty input.
    """
    conf = conf.float().cpu()
    correct = correct.float().cpu()
    if conf.numel() == 0:
        return 0.0
    edges = torch.linspace(0.0, 1.0, n_bins + 1)
    idx = torch.bucketize(conf, edges[1:-1])
    ece = 0.0
    for b in range(n_bins):
        sel = idx == b
        if bool(sel.any()):
            ece += float(sel.float().mean().item() * (correct[sel].mean() - conf[sel].mean()).abs().item())
    return ece
