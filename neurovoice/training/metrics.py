"""Scoring. Everything here works on one row per person, not per segment."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, roc_auc_score


def sigmoid(z):
    # The clip just stops exp() from overflowing.
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Find the single number to divide logits by so probabilities are honest.

    Fit it on validation data. With only a handful of people it's very shaky.
    """
    def negative_log_likelihood(log_t):
        p = np.clip(sigmoid(logits / np.exp(log_t)), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    # Searching over log(T) keeps the temperature positive.
    result = minimize_scalar(negative_log_likelihood, bounds=(-2.0, 3.0), method="bounded")
    return float(np.exp(result.x))


def threshold_for_sensitivity(p: np.ndarray, y: np.ndarray, target: float) -> float:
    """The strictest cut-off that still catches `target` of the patients."""
    patient_scores = np.sort(p[y == 1])[::-1]  # highest first
    if not len(patient_scores):
        return 0.5
    needed = int(np.ceil(target * len(patient_scores)))
    return float(patient_scores[min(len(patient_scores) - 1, needed - 1)])


def expected_calibration_error(p, y, bins: int = 10) -> float:
    """When the model says 70%, is it right about 70% of the time?"""
    edges = np.linspace(0, 1, bins + 1)
    bin_of = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)

    error = 0
    for b in range(bins):
        in_bin = bin_of == b
        if in_bin.any():
            gap = abs(p[in_bin].mean() - y[in_bin].mean())
            error += in_bin.mean() * gap  # weighted by how full the bin is
    return float(error)


def evaluate(y: np.ndarray, p: np.ndarray, decision: np.ndarray) -> dict:
    """All the headline numbers for one set of predictions."""
    tp = int(((decision == 1) & (y == 1)).sum())
    tn = int(((decision == 0) & (y == 0)).sum())
    fp = int(((decision == 1) & (y == 0)).sum())
    fn = int(((decision == 0) & (y == 1)).sum())
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)

    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "brier": float(np.mean((p - y) ** 2)),
        "ece": expected_calibration_error(p, y),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def bootstrap_ci(y, p, decision, n: int = 1000, seed: int = 0) -> dict:
    """95% confidence intervals, by resampling people with replacement."""
    rng = np.random.default_rng(seed)
    keys = ("roc_auc", "sensitivity", "specificity", "balanced_accuracy")
    draws = {key: [] for key in keys}

    while len(draws["roc_auc"]) < n:
        sample = rng.integers(0, len(y), len(y))
        # AUC is undefined if a resample happens to contain only one class.
        if len(np.unique(y[sample])) < 2:
            continue
        scores = evaluate(y[sample], p[sample], decision[sample])
        for key in keys:
            draws[key].append(scores[key])

    return {
        key: [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
        for key, values in draws.items()
    }
