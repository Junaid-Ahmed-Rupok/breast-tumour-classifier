from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from breast_cancer_dx.config import Paths
from breast_cancer_dx.data import load_dataset
from breast_cancer_dx.predictor import Predictor

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def paths() -> Paths:
    return Paths(ROOT)


@pytest.fixture(scope="session")
def dataset(paths: Paths) -> tuple[pd.DataFrame, pd.Series]:
    return load_dataset(paths.data)


@pytest.fixture(scope="session")
def predictor(paths: Paths) -> Predictor:
    return Predictor.load(paths.models)
