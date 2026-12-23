"""Metrics, uncertainty, threshold choice and the model-selection rule."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)


def confusion(y: ArrayLike, p: ArrayLike, threshold: float) -> dict[str, int]:
    """Confusion counts with malignant as the positive class."""
    tn, fp, fn, tp = confusion_matrix(y, np.asarray(p) >= threshold, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def score(y: ArrayLike, p: ArrayLike, threshold: float = 0.5) -> dict[str, float]:
    """Ranking, probability and decision metrics in one record."""
    c = confusion(y, p, threshold)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "sensitivity": c["tp"] / (c["tp"] + c["fn"]),
        "specificity": c["tn"] / (c["tn"] + c["fp"]),
        "accuracy": (c["tp"] + c["tn"]) / sum(c.values()),
    }


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% interval for a proportion that stays honest near 0% and 100%."""
    if n == 0:
        raise ValueError("n must be positive")
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_auc(
    y: ArrayLike, p: ArrayLike, *, seed: int, n_boot: int = 2000
) -> tuple[float, float]:
    """Percentile bootstrap 95% interval for ROC AUC, resampling within each class."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    values = []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, pos.size), rng.choice(neg, neg.size)]
        values.append(roc_auc_score(y[idx], p[idx]))
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def pick_threshold(y: ArrayLike, p: ArrayLike, target_sensitivity: float) -> float:
    """Highest threshold that still reaches the target sensitivity."""
    if not 0 < target_sensitivity <= 1:
        raise ValueError("target_sensitivity must be in (0, 1]")
    positives = np.sort(np.asarray(p)[np.asarray(y) == 1])[::-1]
    if positives.size == 0:
        raise ValueError("No positive cases to choose a threshold from")
    needed = math.ceil(target_sensitivity * positives.size - 1e-9)
    # Round down so the case that defines the threshold is still caught.
    return math.floor(float(positives[needed - 1]) * 1e4) / 1e4


def select_model(folds: pd.DataFrame, complexity: dict[str, int]) -> str:
    """One-standard-error rule on log loss.

    Among models whose mean log loss is within one standard error of the best, take the one
    that is easiest to explain.
    """
    stats = folds.groupby("model")["log_loss"].agg(["mean", "sem"]).sort_values("mean")
    limit = stats["mean"].iloc[0] + stats["sem"].iloc[0]
    eligible = stats.index[stats["mean"] <= limit]
    return str(min(eligible, key=lambda name: complexity[name]))


def summarise_test(y: ArrayLike, p: ArrayLike, threshold: float, *, seed: int) -> dict[str, Any]:
    """Hold-out report: point estimates, counts and 95% intervals."""
    c = confusion(y, p, threshold)
    return {
        "n": sum(c.values()),
        "metrics": score(y, p, threshold),
        "confusion": c,
        "ci95": {
            "roc_auc": bootstrap_auc(y, p, seed=seed),
            "sensitivity": wilson_interval(c["tp"], c["tp"] + c["fn"]),
            "specificity": wilson_interval(c["tn"], c["tn"] + c["fp"]),
        },
    }
