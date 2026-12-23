"""End-to-end checks: training, the command line and the app."""

from __future__ import annotations

import shutil

import pandas as pd
import pytest

from breast_cancer_dx.cli import main
from breast_cancer_dx.config import SEED, Paths, TrainingConfig
from breast_cancer_dx.models import candidates
from breast_cancer_dx.predictor import Predictor
from breast_cancer_dx.training import train


@pytest.mark.slow
def test_training_is_deterministic_and_loadable(paths, tmp_path):
    cfg = TrainingConfig(outer_folds=3, outer_repeats=1, inner_folds=3, threshold_folds=3)
    fast = [c for c in candidates(SEED) if c.complexity <= 3]
    reports = []
    for run in ("a", "b"):
        work = Paths(tmp_path / run)
        work.data.parent.mkdir(parents=True)
        shutil.copy(paths.data, work.data)
        reports.append(train(work, cfg, fast))
    assert reports[0] == reports[1]
    assert reports[0]["test"]["metrics"]["roc_auc"] > 0.97
    assert Predictor.load(Paths(tmp_path / "a").models).threshold == reports[0]["threshold"]


@pytest.mark.slow
@pytest.mark.parametrize("candidate", candidates(SEED), ids=lambda c: c.name)
def test_every_candidate_fits_and_scores(candidate, dataset):
    X, y = dataset
    p = candidate.pipeline.fit(X, y).predict_proba(X)
    assert p.shape == (569, 2)


def test_cli_predict_writes_csv(paths, tmp_path):
    out = tmp_path / "scores.csv"
    assert main(["--root", str(paths.root), "predict", str(paths.data), "-o", str(out)]) == 0
    assert len(pd.read_csv(out)) == 569


def test_cli_reports_errors_without_a_traceback(paths, tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    assert main(["--root", str(paths.root), "predict", str(bad)]) == 1
    assert "Missing columns" in capsys.readouterr().err


def test_app_runs_every_example(paths):
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(paths.root / "app.py"), default_timeout=60).run()
    assert not app.exception
    for option in app.radio[0].options:
        app.radio[0].set_value(option).run()
        assert not app.exception
        assert not app.error
        flagged = any("malignant" in w.value for w in app.warning)
        assert flagged == (option in {"Typical malignant tumour", "Close call"})
