"""Ablation: TF-IDF alone, then TF-IDF plus each hand-crafted feature group.

Differences between these models on the 147-email test set come down to one or
two emails, so the comparison uses 5-fold cross-validation on train+val (mean
and std over folds); the test score of a model refit on train+val is reported
alongside. The regularization strength is picked once, on the TF-IDF-only model,
and kept fixed so that only the features change between rows.
"""

import logging

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from src.data.split import load_splits
from src.features.handcrafted import FEATURE_COLUMNS, FEATURE_GROUPS, extract_features
from src.features.tfidf import build_tfidf
from src.models.evaluate import (
    BACKGROUND, GRID, INK_SECONDARY, MUTED, SERIES_COLORS, add_title, category_folds, evaluate, save,
    select_param, set_score_xlim, style_axes,
)
from src.utils.config import load_config

TEXT_COLUMN = "text_lemma"
SCORING = {"spam_precision": "precision", "spam_recall": "recall", "spam_f1": "f1"}
DISPLAY_NAMES = {
    "tfidf": "TF-IDF only",
    "tfidf + ner": "+ named entities",
    "tfidf + phrases": "+ phishing phrases",
    "tfidf + sentiment": "+ sentiment",
    "tfidf + surface": "+ surface statistics",
    "tfidf + oov": "+ out-of-vocabulary ratio",
    "tfidf + all": "+ all groups",
    "hand-crafted only": "hand-crafted only",
}

logger = logging.getLogger(__name__)


def feature_sets() -> dict[str, tuple[bool, list[str]]]:
    """Name -> (use TF-IDF, hand-crafted columns)."""
    sets = {"tfidf": (True, [])}
    sets.update({f"tfidf + {group}": (True, columns) for group, columns in FEATURE_GROUPS.items()})
    sets["tfidf + all"] = (True, FEATURE_COLUMNS)
    sets["hand-crafted only"] = (False, FEATURE_COLUMNS)
    return sets


def make_model(use_tfidf: bool, columns: list[str], c: float, config: dict) -> Pipeline:
    transformers = []
    if use_tfidf:
        transformers.append(("tfidf", build_tfidf(config["tfidf"]), TEXT_COLUMN))
    if columns:
        # Min-max keeps the extra features in [0, 1] like the TF-IDF weights. With
        # standardization they reached values of 5-10, the regularized model leaned
        # on them instead of the text, and every group looked harmful.
        transformers.append(("handcrafted", MinMaxScaler(), columns))
    classifier = LogisticRegression(C=c, max_iter=2000, random_state=config["data"]["random_state"])
    return Pipeline([("features", ColumnTransformer(transformers)), ("clf", classifier)])


def run_ablation(config: dict) -> pd.DataFrame:
    splits = load_splits(config)
    for name, df in splits.items():
        logger.info("extracting hand-crafted features for %s", name)
        splits[name] = pd.concat([df, extract_features(df["text"].tolist())], axis=1)

    train_val = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    test = splits["test"]
    cv = category_folds(train_val, config["data"]["random_state"])
    c = select_param(
        lambda value: make_model(True, [], value, config),
        config["ablation"]["logreg_c_grid"], train_val, train_val["label"], cv, name="C on tfidf only",
    )

    rows = []
    for name, (use_tfidf, columns) in feature_sets().items():
        model = make_model(use_tfidf, columns, c, config)
        scores = cross_validate(model, train_val, train_val["label"], cv=cv, scoring=SCORING)
        row = {"features": name, "C": c}
        for metric in SCORING:
            row[f"cv_{metric}"] = scores[f"test_{metric}"].mean()
            row[f"cv_{metric}_std"] = scores[f"test_{metric}"].std()

        model.fit(train_val, train_val["label"])
        test_metrics = evaluate(test["label"], model.predict(test))
        row.update({f"test_{metric}": test_metrics[metric] for metric in SCORING})
        row["test_false_positives"] = test_metrics["false_positives"]
        rows.append(row)
        logger.info("%-20s cv F1 %.3f", name, row["cv_spam_f1"])

    return pd.DataFrame(rows)


def plot_ablation(results: pd.DataFrame, path) -> None:
    """CV spam F1 (mean and std over folds) per feature set, against the TF-IDF-only band.

    The hand-crafted-only model scores far lower; drawing it on the same axis would
    flatten the differences that matter, so it is reported in a note instead.
    """
    names = results["features"].map(DISPLAY_NAMES)
    with_tfidf = results[results["features"] != "hand-crafted only"].assign(name=names)
    alone = results[results["features"] == "hand-crafted only"].iloc[0]
    base = results[results["features"] == "tfidf"].iloc[0]
    mean, std = base["cv_spam_f1"], base["cv_spam_f1_std"]

    fig, ax = plt.subplots(figsize=(8.2, 0.55 * len(with_tfidf) + 2.0))
    ax.axvspan(mean - std, mean + std, color=SERIES_COLORS[0], alpha=0.08, linewidth=0)
    ax.axvline(mean, color=SERIES_COLORS[0], alpha=0.5, linewidth=1, linestyle="--")
    y = range(len(with_tfidf))
    ax.errorbar(with_tfidf["cv_spam_f1"], y, xerr=with_tfidf["cv_spam_f1_std"], fmt="o", ms=8, elinewidth=2,
                capsize=0, color=SERIES_COLORS[0], markeredgecolor=BACKGROUND, markeredgewidth=1.5)
    for yy, (_, row) in zip(y, with_tfidf.iterrows()):
        ax.annotate(f"{row['cv_spam_f1']:.3f} ± {row['cv_spam_f1_std']:.3f}",
                    (row["cv_spam_f1"] + row["cv_spam_f1_std"], yy), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK_SECONDARY)
    low = (with_tfidf["cv_spam_f1"] - with_tfidf["cv_spam_f1_std"]).min()
    high = (with_tfidf["cv_spam_f1"] + with_tfidf["cv_spam_f1_std"]).max()
    set_score_xlim(ax, low - 0.004, high + (high - low) * 0.55)
    ax.set_ylim(len(with_tfidf) - 0.5, -0.5)
    ax.set_yticks(list(y), with_tfidf["name"])
    ax.set_xlabel("spam F1, mean ± std over 5 folds", color=INK_SECONDARY)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    add_title(fig, "Ablation: TF-IDF plus each group of hand-crafted features",
              "Logistic regression, 5-fold CV on train + validation. Shaded band: TF-IDF only, mean ± std.")
    fig.text(0.01, 0.0, f"Hand-crafted features without TF-IDF: {alone['cv_spam_f1']:.3f} ± "
             f"{alone['cv_spam_f1_std']:.3f} (off this scale).", color=MUTED, fontsize=8.5, ha="left", va="bottom")
    save(fig, path, top=0.8)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config()
    results = run_ablation(config)
    paths = config["paths"]
    results.round(4).to_csv(paths["reports"] / "ablation_results.csv", index=False)

    plot_ablation(results, paths["figures"] / "ablation_spam_f1.png")
    columns = ["features", "cv_spam_precision", "cv_spam_recall", "cv_spam_f1", "cv_spam_f1_std",
               "test_spam_precision", "test_spam_f1", "test_false_positives"]
    print(results[columns].round(3).to_string(index=False))
