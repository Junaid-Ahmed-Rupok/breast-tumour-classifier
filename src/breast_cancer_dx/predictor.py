"""Loading the saved model safely and explaining its predictions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from .data import normalise_columns, validate_features


class ModelLoadError(RuntimeError):
    """The saved model cannot be trusted or cannot run in this environment."""


def _minor(version: str) -> str:
    return ".".join(version.split(".")[:2])


@dataclass(frozen=True)
class Predictor:
    """A fitted pipeline together with the threshold and ranges it was approved with."""

    model: Any
    metadata: dict[str, Any]

    @classmethod
    def load(cls, model_dir: Path) -> Predictor:
        """Check the file hash and scikit-learn version before unpickling anything."""
        model_file, meta_file = model_dir / "model.joblib", model_dir / "metadata.json"
        if not model_file.exists() or not meta_file.exists():
            raise ModelLoadError(f"No model in {model_dir}. Run `bcdx train` first.")
        metadata = json.loads(meta_file.read_text())
        if hashlib.sha256(model_file.read_bytes()).hexdigest() != metadata["sha256"]:
            raise ModelLoadError("model.joblib does not match the hash in metadata.json")
        if _minor(sklearn.__version__) != _minor(metadata["sklearn_version"]):
            raise ModelLoadError(
                f"Model was saved with scikit-learn {metadata['sklearn_version']}, but "
                f"{sklearn.__version__} is installed. Install the pinned version or retrain."
            )
        return cls(joblib.load(model_file), metadata)

    @property
    def threshold(self) -> float:
        return float(self.metadata["threshold"])

    @property
    def used_features(self) -> list[str]:
        """Measurements with a non-zero weight; the others cannot change the score."""
        coef = self.model.named_steps["model"].coef_[0]
        return [f for f, w in zip(self.metadata["features"], coef, strict=True) if w != 0]

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Malignancy score, decision and count of measurements outside the training range."""
        X = validate_features(normalise_columns(df))
        p = self.model.predict_proba(X)[:, 1]
        return pd.DataFrame(
            {
                "malignant_score": p,
                "prediction": np.where(p >= self.threshold, "malignant", "benign"),
                "out_of_range": [len(self.out_of_range(X.iloc[[i]])) for i in range(len(X))],
            },
            index=df.index,
        )

    def out_of_range(self, row: pd.DataFrame) -> list[str]:
        """Measurements beyond anything seen in training, where the score is extrapolation."""
        values = validate_features(row).iloc[0]
        limits = self.metadata["training_range"]
        return [str(c) for c, v in values.items() if not limits[c]["min"] <= v <= limits[c]["max"]]

    def explain(self, row: pd.DataFrame) -> pd.Series:
        """Exact log-odds contribution of each measurement, largest effect first.

        The model is linear, so contributions plus the intercept equal the log-odds. No
        approximation such as sampled SHAP values is involved.
        """
        steps = self.model.named_steps
        if "scale" not in steps or not hasattr(steps["model"], "coef_"):
            raise NotImplementedError("Exact contributions need the scaled linear model")
        X = validate_features(row)
        z = steps["scale"].transform(X)[0]
        contributions = pd.Series(z * steps["model"].coef_[0], index=X.columns)
        order = contributions.abs().sort_values(ascending=False).index
        return contributions[order]
