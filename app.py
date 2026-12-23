"""Streamlit app: score one tumour and show exactly why it got that score."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from breast_cancer_dx.config import STATISTICS, Paths
from breast_cancer_dx.data import DataValidationError, load_dataset
from breast_cancer_dx.predictor import ModelLoadError, Predictor

PATHS = Paths(Path(__file__).parent)
GROUPS = {"mean": "Average nucleus", "se": "Variation (standard error)", "worst": "Largest nuclei"}
BENIGN, MALIGNANT = "#257de0", "#f47230"


@st.cache_resource
def get_predictor() -> Predictor:
    return Predictor.load(PATHS.models)


@st.cache_data
def get_examples(threshold: float) -> dict[str, pd.Series]:
    """Real held-out patients, including one the model gets wrong."""
    X, _ = load_dataset(PATHS.data)
    test = pd.read_csv(PATHS.reports / "predictions.csv").query("set == 'test'").set_index("row")
    benign, malignant = test[test["malignant"] == 0]["p"], test[test["malignant"] == 1]["p"]
    rows = {
        "Typical benign tumour": (benign - benign.median()).abs().idxmin(),
        "Typical malignant tumour": (malignant - malignant.median()).abs().idxmin(),
        "Close call": (malignant[malignant >= threshold]).idxmin(),
    }
    missed = malignant[malignant < threshold]
    if len(missed):
        rows["A cancer the model misses"] = missed.idxmin()
    return {name: X.loc[row] for name, row in rows.items()}


def label(feature: str) -> str:
    return feature.rsplit("_", 1)[0].replace("_", " ").capitalize()


def measurement_form(predictor: Predictor, start: pd.Series, key: str) -> pd.DataFrame:
    """Ask only for measurements the model uses; the rest cannot affect the score."""
    values = start.to_dict()
    for column, stat in zip(st.columns(3), STATISTICS, strict=True):
        column.markdown(f"**{GROUPS[stat]}**")
        for feature in predictor.used_features:
            if feature.endswith(f"_{stat}"):
                limits = predictor.metadata["training_range"][feature]
                values[feature] = column.number_input(
                    label(feature),
                    min_value=0.0,
                    value=float(start[feature]),
                    step=(limits["max"] - limits["min"]) / 50,
                    format="%.4g",
                    key=f"{key}-{feature}",
                    help=f"Training range {limits['min']:.4g} to {limits['max']:.4g}",
                )
    return pd.DataFrame([values])


def contribution_chart(contributions: pd.Series) -> alt.Chart:
    top = contributions[contributions != 0].head(8)
    frame = pd.DataFrame(
        {
            "Measurement": [f"{label(f)} ({f.rsplit('_', 1)[1]})" for f in top.index],
            "Log-odds": top.to_numpy(),
            "Effect": ["Towards malignant" if v > 0 else "Towards benign" for v in top],
        }
    )
    return (
        alt.Chart(frame)
        .mark_bar(size=16, cornerRadiusEnd=4)
        .encode(
            x=alt.X("Log-odds:Q", title="Change in log-odds"),
            y=alt.Y(
                "Measurement:N",
                sort=list(frame["Measurement"]),
                title=None,
                axis=alt.Axis(labelLimit=220, labelOverlap=False),
            ),
            color=alt.Color(
                "Effect:N",
                scale=alt.Scale(
                    domain=["Towards benign", "Towards malignant"], range=[BENIGN, MALIGNANT]
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Measurement", alt.Tooltip("Log-odds:Q", format="+.2f")],
        )
        .properties(height=300)
    )


def main() -> None:
    st.set_page_config(page_title="Breast tumour classifier", page_icon="🔬", layout="wide")
    st.title("Breast tumour classifier")
    st.caption("Research and education only. This is not a medical device and not a diagnosis.")

    try:
        predictor = get_predictor()
        examples = get_examples(predictor.threshold)
    except (ModelLoadError, DataValidationError, FileNotFoundError) as exc:
        st.error(str(exc))
        st.stop()

    choice = st.radio("Start from a real held-out patient", list(examples), horizontal=True)
    inputs, output = st.columns([3, 2], gap="large")
    with inputs:
        st.subheader("Measurements")
        row = measurement_form(predictor, examples[choice], choice)
    with output:
        st.subheader("Result")
        try:
            result = predictor.predict(row).iloc[0]
        except DataValidationError as exc:
            st.error(str(exc))
            st.stop()
        flagged = result["prediction"] == "malignant"
        left, right = st.columns(2)
        left.metric("Malignancy score", f"{result['malignant_score']:.1%}")
        right.metric("Flag threshold", f"{predictor.threshold:.1%}")
        if flagged:
            st.warning("Flagged as **malignant**", icon=":material/flag:")
        else:
            st.info("Classified as **benign**", icon=":material/info:")
        if choice == "A cancer the model misses":
            st.caption(
                "This patient's true diagnosis is malignant. The original values fool the model."
            )
        outside = predictor.out_of_range(row)
        if outside:
            names = ", ".join(f"{label(f)} ({f.rsplit('_', 1)[1]})" for f in outside)
            st.warning(f"Outside the training range, so treat the score with caution: {names}")
        st.markdown("**Why this score?** The largest pushes, compared with an average patient.")
        st.altair_chart(contribution_chart(predictor.explain(row)))


main()
