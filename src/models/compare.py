"""Score every saved model on the test split: one comparison table plus per-email predictions."""

import logging

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.split import load_splits
from src.features.embeddings import document_vectors, load_table
from src.models.bert import predict_spam_proba
from src.models.evaluate import (
    BACKGROUND, GRID, INK_SECONDARY, SERIES_COLORS, add_title, evaluate, save, set_score_xlim, style_axes,
)
from src.utils.config import load_config

TFIDF_MODELS = {
    "TF-IDF + Naive Bayes": "baseline_naive_bayes",
    "TF-IDF + Logistic Regression": "baseline_logistic_regression",
    "TF-IDF + linear SVM": "baseline_linear_svm",
}

logger = logging.getLogger(__name__)


def spam_scores(config: dict, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Model name -> spam score per email (probability, or the SVM's decision value)."""
    models_dir = config["paths"]["models"]
    scores = {}
    for name, file in TFIDF_MODELS.items():
        pipeline = joblib.load(models_dir / f"{file}.joblib")
        if hasattr(pipeline, "predict_proba"):
            scores[name] = pipeline.predict_proba(df["text_lemma"])[:, 1]
        else:
            scores[name] = pipeline.decision_function(df["text_lemma"])

    table = load_table(config["paths"]["interim"] / "fasttext_ro_table.npz")
    vectors, _ = document_vectors(df["text_clean"].tolist(), table)
    fasttext = joblib.load(models_dir / "fasttext_logistic_regression.joblib")
    scores["fastText + Logistic Regression"] = fasttext.predict_proba(vectors)[:, 1]

    scores["Romanian BERT"] = predict_spam_proba(df["text"].tolist(), config)
    return scores


def decision(name: str, score: np.ndarray) -> np.ndarray:
    # The SVM score is a signed distance, the others are probabilities.
    threshold = 0.0 if "SVM" in name else 0.5
    return (score > threshold).astype(int)


def plot_comparison(table: pd.DataFrame, n_emails: int, n_spam: int, path) -> None:
    """Spam F1 per model next to its errors, split into false positives and false negatives."""
    models = table["model"].tolist()
    y = np.arange(len(models))
    fig, (f1_ax, err_ax) = plt.subplots(1, 2, figsize=(10.5, 0.62 * len(models) + 1.9), sharey=True,
                                         gridspec_kw={"width_ratios": [1.15, 1]})

    f1_ax.plot(table["spam_f1"], y, "o", ms=9, color=SERIES_COLORS[0], markeredgecolor=BACKGROUND)
    for x, yy in zip(table["spam_f1"], y):
        f1_ax.annotate(f"{x:.3f}", (x, yy), xytext=(9, 0), textcoords="offset points", va="center",
                       fontsize=9, color=SERIES_COLORS[0])
    low = table["spam_f1"].min()
    set_score_xlim(f1_ax, low - (1 - low) * 0.15, 1.0 + (1 - low) * 0.12)
    f1_ax.set_xlabel("spam F1", color=INK_SECONDARY)
    f1_ax.set_yticks(y, models)
    f1_ax.set_ylim(len(models) - 0.5, -0.5)

    fp, fn = table["false_positives"].to_numpy(), table["false_negatives"].to_numpy()
    err_ax.barh(y, fp, height=0.55, color=SERIES_COLORS[1], label="false positives (ham flagged as spam)")
    err_ax.barh(y, fn, left=fp, height=0.55, color=SERIES_COLORS[0], label="false negatives (spam missed)")
    for yy, a, b in zip(y, fp, fn):
        if a:
            err_ax.text(a / 2, yy, str(a), ha="center", va="center", color=BACKGROUND, fontsize=9, fontweight="bold")
        if b:
            err_ax.text(a + b / 2, yy, str(b), ha="center", va="center", color=BACKGROUND, fontsize=9,
                        fontweight="bold")
        err_ax.text(a + b + 0.25, yy, f"{a + b} errors", va="center", color=INK_SECONDARY, fontsize=9)
    err_ax.set_xlim(0, (fp + fn).max() + 2.5)
    err_ax.set_xlabel("misclassified test emails", color=INK_SECONDARY)
    err_ax.legend(frameon=False, labelcolor=INK_SECONDARY, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5,
                  ncols=1, handlelength=1.2)

    for ax in (f1_ax, err_ax):
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        style_axes(ax)
    err_ax.tick_params(axis="y", length=0)
    add_title(fig, "Model comparison on the test split",
              f"{n_emails} emails, {n_spam} spam. Spam is the positive class.")
    save(fig, path, top=0.74)


def run_comparison(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    test = load_splits(config)["test"]
    scores = spam_scores(config, test)

    rows = []
    predictions = test[["file", "category", "label", "text"]].copy()
    for name, score in scores.items():
        predicted = decision(name, score)
        rows.append({"model": name, **evaluate(test["label"], predicted)})
        predictions[f"{name} | score"] = score
        predictions[f"{name} | pred"] = predicted
    return pd.DataFrame(rows), predictions


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config()
    paths = config["paths"]
    table, predictions = run_comparison(config)

    table.round(4).to_csv(paths["reports"] / "comparison.csv", index=False)
    predictions.round(4).to_csv(paths["reports"] / "test_predictions.csv", index=False)

    plot_comparison(table, len(predictions), int(predictions["label"].sum()), paths["figures"] / "comparison.png")

    columns = ["model", "spam_precision", "spam_recall", "spam_f1", "accuracy", "false_positives", "false_negatives"]
    print(table[columns].round(3).to_string(index=False))

    pred_columns = [c for c in predictions.columns if c.endswith("| pred")]
    wrong = predictions[(predictions[pred_columns].ne(predictions["label"], axis=0)).any(axis=1)]
    print(f"\n{len(wrong)} test emails misclassified by at least one model")
