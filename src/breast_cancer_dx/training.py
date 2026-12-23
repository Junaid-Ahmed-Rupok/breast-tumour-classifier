"""End-to-end training: compare, select, set the threshold, test once, save."""

from __future__ import annotations

import hashlib
import json
import logging
import warnings
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
)

from .config import FEATURES, Paths, TrainingConfig
from .data import load_dataset, split
from .evaluation import confusion, pick_threshold, score, select_model, summarise_test
from .models import Candidate, candidates

log = logging.getLogger(__name__)


def _search(candidate: Candidate, cfg: TrainingConfig) -> GridSearchCV:
    return GridSearchCV(
        candidate.pipeline,
        candidate.grid,
        scoring="neg_log_loss",
        cv=StratifiedKFold(cfg.inner_folds, shuffle=True, random_state=cfg.seed),
        n_jobs=-1,
    )


def nested_cv(
    X: pd.DataFrame, y: pd.Series, models: list[Candidate], cfg: TrainingConfig
) -> pd.DataFrame:
    """Score every candidate on outer folds that its tuning never saw."""
    outer = RepeatedStratifiedKFold(
        n_splits=cfg.outer_folds, n_repeats=cfg.outer_repeats, random_state=cfg.seed
    )
    rows = []
    for candidate in models:
        for fold, (fit, held) in enumerate(outer.split(X, y)):
            search = _search(candidate, cfg).fit(X.iloc[fit], y.iloc[fit])
            p = search.predict_proba(X.iloc[held])[:, 1]
            rows.append({"model": candidate.name, "fold": fold, **score(y.iloc[held], p)})
        log.info("cross-validated %s", candidate.name)
    return pd.DataFrame(rows)


def train(
    paths: Paths, cfg: TrainingConfig, models: list[Candidate] | None = None
) -> dict[str, Any]:
    """Run the full protocol and write the model, its metadata and the reports."""
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    models = models if models is not None else candidates(cfg.seed)
    by_name = {m.name: m for m in models}

    X, y = load_dataset(paths.data)
    X_train, X_test, y_train, y_test = split(X, y, test_size=cfg.test_size, seed=cfg.seed)
    log.info("train=%d test=%d", len(X_train), len(X_test))

    folds = nested_cv(X_train, y_train, models, cfg)
    chosen = select_model(folds, {m.name: m.complexity for m in models})
    log.info("selected %s", chosen)

    search = _search(by_name[chosen], cfg).fit(X_train, y_train)
    model = search.best_estimator_

    # The threshold comes from out-of-fold training predictions; the test set stays untouched.
    oof = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=StratifiedKFold(cfg.threshold_folds, shuffle=True, random_state=cfg.seed),
        method="predict_proba",
    )[:, 1]
    threshold = pick_threshold(y_train, oof, cfg.target_sensitivity)
    log.info("decision threshold %.4f", threshold)

    p_test = model.predict_proba(X_test)[:, 1]
    report = {
        "selected_model": chosen,
        "best_params": search.best_params_,
        "threshold": threshold,
        "target_sensitivity": cfg.target_sensitivity,
        "train_oof": {
            "n": len(y_train),
            "metrics": score(y_train, oof, threshold),
            "confusion": confusion(y_train, oof, threshold),
        },
        "test": summarise_test(y_test, p_test, threshold, seed=cfg.seed),
        "test_at_default_threshold": confusion(y_test, p_test, 0.5),
        "nested_cv": {
            str(name): {
                f"{metric}_{stat}": float(getattr(group[metric], stat)())
                for metric in group.columns.drop(["model", "fold"])
                for stat in ("mean", "std")
            }
            for name, group in folds.groupby("model")
        },
    }

    paths.models.mkdir(parents=True, exist_ok=True)
    paths.reports.mkdir(parents=True, exist_ok=True)
    model_file = paths.models / "model.joblib"
    joblib.dump(model, model_file)
    metadata = {
        "model": chosen,
        "params": search.best_params_,
        "threshold": threshold,
        "features": list(FEATURES),
        "sklearn_version": sklearn.__version__,
        "sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "training_rows": len(X_train),
        "training_range": {
            c: {
                "min": float(X_train[c].min()),
                "median": float(X_train[c].median()),
                "max": float(X_train[c].max()),
            }
            for c in FEATURES
        },
    }
    (paths.models / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (paths.reports / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    folds.round(6).to_csv(paths.reports / "nested_cv_folds.csv", index=False)
    pd.concat(
        [
            pd.DataFrame(
                {"row": X_train.index, "set": "train_oof", "malignant": y_train, "p": oof}
            ),
            pd.DataFrame({"row": X_test.index, "set": "test", "malignant": y_test, "p": p_test}),
        ]
    ).to_csv(paths.reports / "predictions.csv", index=False, float_format="%.12g")
    return report
