"""Candidate models.

Each candidate is one ``Pipeline``, so scaling and feature selection are refitted inside every
fold and travel with the saved model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class Candidate:
    """A model family, its search grid and how hard it is to explain (1 = easiest)."""

    name: str
    complexity: int
    pipeline: Pipeline
    grid: dict[str, list[Any]] = field(default_factory=dict)


def _top_features(estimator: Any, k: int = 10) -> SelectFromModel:
    return SelectFromModel(estimator, max_features=k, threshold=-np.inf)


def candidates(seed: int) -> list[Candidate]:
    """The model families under comparison."""
    from xgboost import XGBClassifier  # needed for training only, not for serving

    penalties = [0.3, 1.0, 3.0, 10.0]
    boost = {"n_estimators": 200, "learning_rate": 0.2, "random_state": seed}
    return [
        Candidate(
            "Logistic regression (L1)",
            1,
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(l1_ratio=1.0, solver="newton-cd"),
                    ),
                ]
            ),
            {"model__alpha": penalties},
        ),
        Candidate(
            "Logistic regression (L2)",
            2,
            Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=2000))]),
            {"model__alpha": penalties},
        ),
        Candidate(
            "Decision tree",
            3,
            Pipeline([("model", DecisionTreeClassifier(random_state=seed))]),
            {"model__max_depth": [3, 5, None], "model__min_samples_leaf": [1, 5]},
        ),
        Candidate(
            "SVM (RBF)",
            4,
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("model", CalibratedClassifierCV(SVC(), cv=4, ensemble=False)),
                ]
            ),
            {"model__estimator__C": [1.0, 3.0, 10.0]},
        ),
        Candidate(
            "Random forest",
            5,
            Pipeline([("model", RandomForestClassifier(n_estimators=300, random_state=seed))]),
            {"model__min_samples_leaf": [1, 3]},
        ),
        Candidate(
            "AdaBoost (top 10 features)",
            6,
            Pipeline(
                [
                    ("select", _top_features(AdaBoostClassifier(random_state=seed))),
                    ("model", AdaBoostClassifier(**boost)),
                ]
            ),
        ),
        Candidate(
            "XGBoost",
            7,
            Pipeline([("model", XGBClassifier(**boost, n_jobs=1))]),
            {"model__max_depth": [2, 4]},
        ),
    ]
