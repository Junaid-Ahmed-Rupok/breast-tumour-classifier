from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from breast_cancer_dx.evaluation import (
    bootstrap_auc,
    confusion,
    pick_threshold,
    select_model,
    wilson_interval,
)


def test_confusion_treats_malignant_as_positive():
    assert confusion([0, 0, 1, 1], [0.1, 0.9, 0.2, 0.8], 0.5) == {
        "tn": 1,
        "fp": 1,
        "fn": 1,
        "tp": 1,
    }


@pytest.mark.parametrize("target", [0.5, 0.9, 0.97, 1.0])
def test_threshold_reaches_target_and_is_not_needlessly_low(target):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1)
    threshold = pick_threshold(y, p, target)
    assert (p[y == 1] >= threshold).mean() >= target
    assert (p[y == 1] >= threshold + 0.02).mean() < target


def test_threshold_rejects_impossible_requests():
    with pytest.raises(ValueError, match="target_sensitivity"):
        pick_threshold([1], [0.5], 0)
    with pytest.raises(ValueError, match="No positive"):
        pick_threshold([0], [0.5], 0.9)


def test_wilson_interval_matches_reference_values():
    # Newcombe (1998), Table I: 81 of 263.
    assert wilson_interval(81, 263) == pytest.approx((0.2553, 0.3662), abs=1e-4)
    low, high = wilson_interval(40, 40)
    assert low < 1 and high == pytest.approx(1)


def test_bootstrap_interval_contains_estimate():
    y = np.array([0, 0, 0, 1, 1, 1] * 10)
    p = np.linspace(0, 1, 60) * 0.5 + y * 0.3
    low, high = bootstrap_auc(y, p, seed=0, n_boot=200)
    assert 0.5 < low < high <= 1


def test_selection_prefers_simplest_within_one_standard_error():
    folds = pd.DataFrame(
        {
            "model": ["complex"] * 4 + ["simple"] * 4 + ["trivial"] * 4,
            "log_loss": [0.08, 0.10, 0.12, 0.10, 0.10, 0.105, 0.11, 0.105, 0.4, 0.5, 0.4, 0.5],
        }
    )
    assert select_model(folds, {"trivial": 1, "simple": 2, "complex": 3}) == "simple"
