"""README figures. Every mark is drawn from the saved data, model or reports."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from scipy.special import expit, logit

from .config import Paths
from .data import load_dataset
from .evaluation import confusion
from .predictor import Predictor

log = logging.getLogger(__name__)

BENIGN, MALIGNANT = "#257de0", "#f47230"
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b8b8b8"

plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "figure.facecolor": "white",
    }
)


def pretty(name: str) -> str:
    """``concave_points_worst`` -> ``concave points (worst)``."""
    measure, stat = name.rsplit("_", 1)
    return f"{measure.replace('_', ' ')} ({stat})"


def _title(fig: Any, title: str, subtitle: str, *, left: float = 0.03, top: float = 0.96) -> None:
    height = fig.get_figheight()
    fig.text(left, top, title, fontsize=16, fontweight="bold", va="top")
    fig.text(left, top - 0.36 / height, subtitle, fontsize=10.5, color=MUTED, va="top")


def _class_legend(fig: Any, **kwargs: Any) -> None:
    handles = [
        Line2D([], [], marker="o", ls="", ms=8, color=color, label=label)
        for color, label in ((BENIGN, "Benign"), (MALIGNANT, "Malignant"))
    ]
    fig.legend(handles=handles, frameon=False, ncol=2, handletextpad=0.2, **kwargs)


def _nucleus(size: float, dents: float, rng: np.random.Generator) -> np.ndarray:
    """Closed outline whose size and dents follow one tumour's measurements."""
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    r = np.ones_like(t)
    for lobes in (2, 3, 5, 7):
        r += dents * rng.uniform(0.5, 1.0) * np.sin(lobes * t + rng.uniform(0, 2 * np.pi)) / 2
    return size * np.c_[r * np.cos(t), r * np.sin(t)]


def draw_nuclei(paths: Paths) -> None:
    X, _ = load_dataset(paths.data)
    scores = pd.read_csv(paths.reports / "predictions.csv").sort_values("p")
    rng = np.random.default_rng(7)
    rows = 15
    size = X["radius_worst"] / X["radius_worst"].max()
    dents = X["concave_points_worst"] / X["concave_points_worst"].max()

    shapes, colors = [], []
    for i, (row, malignant) in enumerate(zip(scores["row"], scores["malignant"], strict=True)):
        centre = (i // rows, -(i % rows))
        outline = _nucleus(0.16 + 0.42 * size[row], 0.34 * dents[row], rng)
        shapes.append(outline + centre)
        colors.append(MALIGNANT if malignant else BENIGN)

    fig = plt.figure(figsize=(12, 6.2))
    ax = fig.add_axes((0.02, 0.09, 0.96, 0.74))
    ax.add_collection(PolyCollection(shapes, facecolors=colors, edgecolors="white", linewidths=0.6))
    columns = len(scores) // rows
    ax.set(xlim=(-0.8, columns + 0.8), ylim=(-rows + 0.2, 0.8), aspect="equal")
    ax.axis("off")
    _title(
        fig,
        f"{len(scores)} tumours, each scored by a model that had never seen it",
        "Each shape is one patient. Size follows nucleus radius; dents follow concave points. "
        "Colour is the true diagnosis.",
    )
    _class_legend(fig, loc="upper right", bbox_to_anchor=(0.98, 0.975))
    fig.text(0.03, 0.045, "←  scored least likely to be cancer", color=MUTED)
    fig.text(0.97, 0.045, "scored most likely  →", color=MUTED, ha="right")
    fig.savefig(paths.images / "nuclei.png", dpi=160)
    plt.close(fig)


def draw_model_comparison(paths: Paths) -> None:
    folds = pd.read_csv(paths.reports / "nested_cv_folds.csv")
    chosen = json.loads((paths.reports / "metrics.json").read_text())["selected_model"]
    stats = folds.groupby("model")["log_loss"].agg(["mean", "sem"]).sort_values("mean")
    limit = stats.iloc[0]["mean"] + stats.iloc[0]["sem"]

    fig = plt.figure(figsize=(10, 4.9))
    ax = fig.add_axes((0.235, 0.13, 0.68, 0.65))
    for i, (name, row) in enumerate(stats.iterrows()):
        color = BENIGN if name == chosen else NEUTRAL
        ax.scatter(
            folds.loc[folds["model"] == name, "log_loss"], np.full(15, i), s=16, color="#d2d2d2"
        )
        ax.plot([row["mean"] - row["sem"], row["mean"] + row["sem"]], [i, i], color=color, lw=2)
        ax.scatter(row["mean"], i, s=90, color=color, edgecolor="white", linewidth=2, zorder=3)
        ax.text(
            1.02,
            i,
            f"{row['mean']:.3f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontweight="bold" if name == chosen else "normal",
        )
    ax.axvline(limit, color=MUTED, lw=1)
    ax.text(limit * 1.05, len(stats) - 0.45, "one-standard-error limit", color=MUTED, fontsize=9.5)
    ax.set_yticks(range(len(stats)), stats.index)
    for label in ax.get_yticklabels():
        label.set_fontweight("bold" if label.get_text() == chosen else "normal")
    ax.set(
        xscale="log", ylim=(len(stats) - 0.3, -0.7), xlabel="Log loss, log scale (lower is better)"
    )
    ticks = [0.03, 0.1, 0.3, 1]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    _title(
        fig,
        "The simplest model that ties for best wins",
        "Nested cross-validation, 5 folds x 3 repeats. Large dot: mean. Line: ±1 standard error. "
        "Small dots: folds.",
    )
    fig.savefig(paths.images / "model_comparison.png", dpi=160)
    plt.close(fig)


def _swarm(x: np.ndarray, width: float, bins: int = 60) -> np.ndarray:
    """Deterministic vertical offsets that stack nearby points around zero."""
    y = np.zeros_like(x)
    which = np.digitize(x, np.linspace(x.min(), x.max(), bins))
    for b in np.unique(which):
        idx = np.flatnonzero(which == b)
        order = np.arange(idx.size)
        y[idx] = np.where(order % 2, 1, -1) * np.ceil(order / 2)
    return y * width


EDGE = 8.0


def _score_x(p: np.ndarray) -> np.ndarray:
    """Log-odds position. Scores beyond the axis fan out in rank order past its end."""
    x = np.asarray(logit(np.clip(p, 1e-15, 1 - 1e-15)))
    for side in (-1, 1):
        beyond = np.flatnonzero(side * x > EDGE)
        ranked = beyond[np.argsort(side * x[beyond])]
        x[ranked] = side * np.linspace(EDGE + 0.1, EDGE + 2.0, ranked.size)
    return x


PROB_TICKS = [0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999]


def _score_axis(ax: Any) -> None:
    ax.set_xticks(logit(PROB_TICKS), [f"{p:.1%}".replace(".0%", "%") for p in PROB_TICKS])
    ax.set(xlim=(-10.4, 10.4), xlabel="Malignancy score (log-odds scale, ends compressed)")
    ax.spines["left"].set_visible(False)


def draw_test_set(paths: Paths) -> None:
    preds = pd.read_csv(paths.reports / "predictions.csv").query("set == 'test'")
    threshold = Predictor.load(paths.models).threshold
    c = confusion(preds["malignant"], preds["p"], threshold)

    fig = plt.figure(figsize=(10, 4.6))
    ax = fig.add_axes((0.13, 0.14, 0.84, 0.62))
    for lane, (label, color) in enumerate((("Benign", BENIGN), ("Malignant", MALIGNANT))):
        p = preds.loc[preds["malignant"] == lane, "p"].to_numpy()
        x = _score_x(p)
        y = lane + _swarm(x, 0.075, bins=64)
        wrong = (p >= threshold) != bool(lane)
        ax.scatter(x, y, s=58, color=color, edgecolor="white", linewidth=1)
        ax.scatter(x[wrong], y[wrong], s=150, facecolor="none", edgecolor=INK, linewidth=1.6)
        ax.text(-10.7, lane, f"{label}\n({len(p)})", ha="right", va="center")
    ax.axvline(logit(threshold), color=INK, lw=1.4)
    ax.text(logit(threshold) + 0.15, 1.62, "flagged as malignant →", fontsize=9.5, color=MUTED)
    ax.text(logit(threshold) - 0.15, 1.62, "← called benign", fontsize=9.5, color=MUTED, ha="right")
    ax.set(ylim=(-0.6, 1.78), yticks=[])
    _score_axis(ax)
    _title(
        fig,
        f"{c['tp'] + c['tn']} of {len(preds)} held-out patients classified correctly",
        f"Circled: the errors ({c['fn']} missed cancers, {c['fp']} false alarm"
        f"{'' if c['fp'] == 1 else 's'}). These patients played no part in any modelling choice.",
    )
    fig.savefig(paths.images / "test_set.png", dpi=160)
    plt.close(fig)


def draw_coefficients(paths: Paths) -> None:
    predictor = Predictor.load(paths.models)
    coef = pd.Series(
        predictor.model.named_steps["model"].coef_[0], index=predictor.metadata["features"]
    )
    used = coef[coef != 0].sort_values()

    fig = plt.figure(figsize=(10, 5.8))
    ax = fig.add_axes((0.25, 0.11, 0.72, 0.71))
    ax.barh(
        [pretty(n) for n in used.index],
        used,
        height=0.62,
        color=np.where(used > 0, MALIGNANT, BENIGN),
    )
    ax.axvline(0, color=NEUTRAL, lw=1)
    for i, v in enumerate(used):
        ax.annotate(
            f"{v:+.2f}",
            (v, i),
            (5 if v > 0 else -5, 0),
            textcoords="offset points",
            ha="left" if v > 0 else "right",
            va="center",
            fontsize=9.5,
        )
    ax.margins(x=0.12)
    ax.set(xticks=[], xlabel="")
    ax.spines[["left", "bottom"]].set_visible(False)
    for dx, text, align in ((-8, "← lowers the score", "right"), (8, "raises the score →", "left")):
        ax.annotate(
            text,
            (0, 0),
            (dx, -18),
            xycoords=("data", "axes fraction"),
            textcoords="offset points",
            ha=align,
            color=MUTED,
        )
    _title(
        fig,
        f"The model needs {len(used)} of the {len(coef)} measurements",
        "Change in log-odds of malignancy per standard deviation. The L1 penalty set the "
        "others to exactly zero.",
    )
    fig.savefig(paths.images / "coefficients.png", dpi=160)
    plt.close(fig)


def draw_threshold_sweep(paths: Paths) -> None:
    preds = pd.read_csv(paths.reports / "predictions.csv").query("set == 'train_oof'")
    chosen = Predictor.load(paths.models).threshold
    y, p = preds["malignant"].to_numpy(), preds["p"].to_numpy()
    x = _score_x(p)

    fig = plt.figure(figsize=(9, 4.9))
    ax = fig.add_axes((0.12, 0.13, 0.85, 0.52))
    offsets = np.zeros_like(x)
    for lane in (0, 1):
        offsets[y == lane] = lane + _swarm(x[y == lane], 0.05, bins=110)
        ax.text(-10.7, lane, ["Benign", "Malignant"][lane], ha="right", va="center")
    dots = ax.scatter(x, offsets, s=26, linewidth=0)
    line = ax.axvline(0, color=INK, lw=1.6)
    ax.set(ylim=(-0.6, 1.55), yticks=[])
    _score_axis(ax)
    _title(
        fig,
        "Where should the line go?",
        "Moving the threshold trades missed cancers against false alarms (out-of-fold scores).",
    )
    stats = [
        fig.text(pos, 0.72, "", fontsize=13.5, fontweight="bold", color=color)
        for pos, color in ((0.12, INK), (0.40, INK), (0.70, INK))
    ]

    stops = np.array([logit(0.97), logit(chosen), logit(0.015), logit(chosen)])
    ease = (1 - np.cos(np.linspace(0, np.pi, 24))) / 2
    path: list[float] = [stops[0]] * 8
    for start, end, hold in zip(stops[:-1], stops[1:], (14, 10, 26), strict=True):
        path += [*(start + (end - start) * ease), *([end] * hold)]

    def frame(t: float) -> None:
        # Compare in log-odds so the frame at the chosen threshold uses it exactly.
        threshold = chosen if np.isclose(t, logit(chosen)) else float(expit(t))
        c = confusion(y, p, threshold)
        wrong = (p >= threshold) != (y == 1)
        dots.set_facecolor(
            [INK if w else (MALIGNANT if m else BENIGN) for w, m in zip(wrong, y, strict=True)]
        )
        dots.set_sizes(np.where(wrong, 46, 26))
        line.set_xdata([t, t])
        suffix = " (chosen)" if threshold == chosen else ""
        stats[0].set_text(f"Threshold {threshold:.2f}{suffix}")
        stats[1].set_text(f"Cancers missed: {c['fn']} of {c['fn'] + c['tp']}")
        stats[2].set_text(f"False alarms: {c['fp']} of {c['fp'] + c['tn']}")

    animation = FuncAnimation(fig, frame, frames=path, cache_frame_data=False)
    animation.save(paths.images / "threshold.gif", writer=PillowWriter(fps=14), dpi=95)
    plt.close(fig)


FIGURES: tuple[Callable[[Paths], None], ...] = (
    draw_nuclei,
    draw_model_comparison,
    draw_test_set,
    draw_coefficients,
    draw_threshold_sweep,
)


def draw_all(paths: Paths) -> None:
    paths.images.mkdir(parents=True, exist_ok=True)
    for draw in FIGURES:
        draw(paths)
        log.info("drew %s", draw.__name__.removeprefix("draw_"))
