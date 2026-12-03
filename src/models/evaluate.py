"""Metrics, hyperparameter selection and plots shared by all models."""

import logging
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import BaseEstimator
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_score

logger = logging.getLogger(__name__)

# Validated light-mode palette (blue / orange categorical slots, blue and red ramps).
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
CORRECT_RAMP = LinearSegmentedColormap.from_list("correct", ["#dbe9fb", "#2a78d6", "#104281"])
ERROR_RAMP = LinearSegmentedColormap.from_list("error", ["#fbe1e0", "#e34948", "#a32524"])
INK, INK_SECONDARY, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BACKGROUND, EMPTY_CELL = "#fcfcfb", "#f3f2ee"
LABELS = ["ham", "spam"]
# Caption of each confusion-matrix cell, indexed [actual][predicted].
CELL_CAPTIONS = [["ham kept", "false positive"], ["false negative", "spam caught"]]


def evaluate(y_true, y_pred) -> dict:
    """Per-class precision/recall/F1 plus the confusion counts (spam is the positive class)."""
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "spam_precision": precision[1],
        "spam_recall": recall[1],
        "spam_f1": f1[1],
        "ham_precision": precision[0],
        "ham_recall": recall[0],
        "ham_f1": f1[0],
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    }


def category_folds(df: pd.DataFrame, random_state: int, n_splits: int = 5) -> list:
    """Stratified folds on the email category, which also balances spam/ham."""
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(folds.split(df, df["category"]))


def select_param(build: Callable[[float], BaseEstimator], values: list[float], X, y, cv: list, name: str = "") -> float:
    """Return the value whose model has the best mean spam F1 over the given folds."""
    scores = {value: cross_val_score(build(value), X, y, cv=cv, scoring="f1").mean() for value in values}
    logger.info("%s grid: %s", name, {value: round(score, 4) for value, score in scores.items()})
    return max(scores, key=scores.get)


def style_axes(ax) -> None:
    ax.set_facecolor(BACKGROUND)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelcolor=INK_SECONDARY)


def add_title(fig, title: str, subtitle: str = "") -> None:
    """Left-aligned figure title; an axes title would start after the y labels."""
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left", fontweight="bold")
    if subtitle:
        fig.text(0.01, 0.905, subtitle, color=INK_SECONDARY, fontsize=9.5, ha="left", va="top")


def save(fig, path: Path, top: float | None = None) -> None:
    fig.tight_layout()
    if top is not None:
        fig.subplots_adjust(top=top)
    fig.savefig(path, dpi=150, facecolor=BACKGROUND, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def set_score_xlim(ax, left: float, right: float) -> None:
    """X limits for a score axis; the right margin holds value labels, so ticks above 1 are dropped."""
    ax.set_xlim(left, right)
    ax.set_xticks([t for t in ax.get_xticks() if left <= t <= 1.0 + 1e-9])
    ax.set_xlim(left, right)


def spam_f1(cm: np.ndarray) -> float:
    (_, fp), (fn, tp) = cm
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def plot_confusion_matrices(matrices: dict[str, np.ndarray], path: Path, title: str = "") -> None:
    """One matrix per model. Correct cells in blue, errors in red, each shaded by its share of the actual class."""
    n = len(matrices)
    fig, axes = plt.subplots(1, n, figsize=(2.9 * n + 0.3, 3.5 if title else 3.2), squeeze=False)
    for ax, (name, cm) in zip(axes[0], matrices.items()):
        for (i, j), count in np.ndenumerate(cm):
            share = count / max(cm[i].sum(), 1)
            if i == j:
                color, dark = CORRECT_RAMP(share), share > 0.5
            elif count:
                # Errors are rare, so their ramp saturates at 15% of the class.
                color, dark = ERROR_RAMP(min(share / 0.15, 1.0)), share > 0.08
            else:
                color, dark = EMPTY_CELL, False
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=color, edgecolor=BACKGROUND, linewidth=3))
            text_color = BACKGROUND if dark else (INK if count else MUTED)
            ax.text(j, i - 0.07, str(count), ha="center", va="center", fontsize=16, color=text_color,
                    fontweight="bold")
            ax.text(j, i + 0.25, CELL_CAPTIONS[i][j], ha="center", va="center", fontsize=8, color=text_color)
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(1.5, -0.5)
        ax.set_aspect("equal")
        ax.set_xticks([0, 1], LABELS)
        ax.set_yticks([0, 1], LABELS)
        ax.set_xlabel("predicted", color=INK_SECONDARY, fontsize=9)
        ax.set_ylabel("actual", color=INK_SECONDARY, fontsize=9)
        ax.set_title(f"{name}\nspam F1 {spam_f1(cm):.3f}", color=INK, fontsize=10)
        ax.tick_params(length=0, labelcolor=INK_SECONDARY)
        for spine in ax.spines.values():
            spine.set_visible(False)
    if title:
        add_title(fig, title)
    save(fig, path, top=0.8 if title else None)


def plot_dot_comparison(
    df: pd.DataFrame, row: str, value: str, path: Path, hue: str | None = None, title: str = "",
    subtitle: str = "", xlabel: str = "",
) -> None:
    """Horizontal dot plot of `value` per `row`, one series per `hue`, each dot labelled with its value.

    Dots instead of bars because the scores sit close to 1 and a bar would need
    a truncated axis to show any difference.
    """
    rows = list(dict.fromkeys(df[row]))
    hues = list(dict.fromkeys(df[hue])) if hue else [None]
    fig, ax = plt.subplots(figsize=(7.6, 0.75 * len(rows) + 1.6))
    offsets = np.linspace(-0.17, 0.17, len(hues)) if len(hues) > 1 else [0.0]

    for color, offset, h in zip(SERIES_COLORS, offsets, hues):
        part = df if h is None else df[df[hue] == h]
        y = [rows.index(r) + offset for r in part[row]]
        ax.plot(part[value], y, "o", ms=8, color=color, label=h, markeredgecolor=BACKGROUND, markeredgewidth=1.5)
        for x, yy in zip(part[value], y):
            ax.annotate(f"{x:.3f}", (x, yy), xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=color)

    low, high = df[value].min(), df[value].max()
    pad = max(high - low, 0.01) * 0.25
    set_score_xlim(ax, low - pad, high + 2 * pad)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel(xlabel or value.replace("_", " "), color=INK_SECONDARY)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    if hue:
        ax.legend(frameon=False, labelcolor=INK_SECONDARY, loc="lower left", bbox_to_anchor=(0, 1.0),
                  ncols=len(hues), handletextpad=0.2, columnspacing=1.2, fontsize=9)
    if title:
        add_title(fig, title, subtitle)
    save(fig, path, top=0.78 if subtitle else 0.84)
