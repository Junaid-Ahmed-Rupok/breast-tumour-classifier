"""Every path and modelling decision that is not learned from data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SEED = 42

TARGET = "diagnosis"
ID_COLUMN = "id"
MALIGNANT, BENIGN = "M", "B"

MEASUREMENTS = (
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
)
STATISTICS = ("mean", "se", "worst")
FEATURES = tuple(f"{m}_{s}" for s in STATISTICS for m in MEASUREMENTS)


@dataclass(frozen=True)
class Paths:
    """Project file layout, relative to a root directory."""

    root: Path = Path()

    @property
    def data(self) -> Path:
        return self.root / "data" / "wdbc.csv"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def images(self) -> Path:
        return self.root / "docs" / "images"


@dataclass(frozen=True)
class TrainingConfig:
    """Training protocol. Fixed before looking at any result."""

    test_size: float = 0.2
    outer_folds: int = 5
    outer_repeats: int = 3
    inner_folds: int = 4
    threshold_folds: int = 10
    # The decision threshold is the highest one that still catches this share of cancers
    # in out-of-fold training predictions.
    target_sensitivity: float = 0.97
    seed: int = SEED
