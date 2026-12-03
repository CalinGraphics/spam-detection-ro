"""LIME explanations for TF-IDF + Logistic Regression and Romanian BERT on a few test emails.

Picks the emails that at least two models get wrong, plus the spam that logistic
regression is most confident about as a reference. Needs reports/test_predictions.csv
from src.models.compare.
"""

import logging

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_text import LimeTextExplainer

from src.data.split import load_splits
from src.models.bert import predict_spam_proba
from src.models.evaluate import INK_SECONDARY, add_title, save, style_axes
from src.preprocessing.cleaning import EMAIL_TOKEN, MONEY_TOKEN, NUMBER_TOKEN, URL_TOKEN
from src.utils.config import load_config

# Diverging pair from the validated palette: red pushes towards spam, blue towards ham.
SPAM_COLOR, HAM_COLOR = "#e34948", "#2a78d6"
N_FEATURES = 8
# Placeholder tokens shown as readable labels; the lemmatized text has them lowercased.
PLACEHOLDERS = {
    token.lower(): label
    for token, label in {URL_TOKEN: "[link]", EMAIL_TOKEN: "[email]", MONEY_TOKEN: "[amount]",
                         NUMBER_TOKEN: "[number]"}.items()
}

logger = logging.getLogger(__name__)


def pick_examples(predictions: pd.DataFrame) -> pd.DataFrame:
    pred_columns = [c for c in predictions.columns if c.endswith("| pred")]
    n_wrong = predictions[pred_columns].ne(predictions["label"], axis=0).sum(axis=1)
    hard = predictions[n_wrong >= 2]
    caught = predictions[(predictions["label"] == 1) & (n_wrong == 0)]
    reference = caught.nlargest(1, "TF-IDF + Logistic Regression | score")
    return pd.concat([hard, reference])


def explain(texts: list[str], predict_fn, num_samples: int, random_state: int) -> list[list[tuple[str, float]]]:
    explainer = LimeTextExplainer(class_names=["ham", "spam"], random_state=random_state)
    return [
        explainer.explain_instance(text, predict_fn, num_features=N_FEATURES, num_samples=num_samples).as_list()
        for text in texts
    ]


def plot_explanation(panels: dict[str, tuple[float, list[tuple[str, float]]]], title: str, subtitle: str,
                     path) -> None:
    """One panel per model: its P(spam) and the LIME weights of its most influential words."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 4.0))
    for ax, (name, (probability, weights)) in zip(axes, panels.items()):
        weights = sorted(weights, key=lambda item: abs(item[1]))
        words = [PLACEHOLDERS.get(word.lower(), word) for word, _ in weights]
        values = [value for _, value in weights]
        ax.barh(range(len(words)), values, color=[SPAM_COLOR if v > 0 else HAM_COLOR for v in values], height=0.6)
        ax.set_yticks(range(len(words)), words)
        ax.axvline(0, color="#c3c2b7", linewidth=1)
        limit = max(abs(v) for v in values) * 1.15
        ax.set_xlim(-limit, limit)
        ax.set_title(f"{name}: P(spam) = {probability:.2f}", color=INK_SECONDARY, fontsize=10, loc="left")
        ax.set_xlabel("LIME weight  (← towards ham | towards spam →)", color=INK_SECONDARY, fontsize=9)
        style_axes(ax)
    add_title(fig, title, subtitle)
    save(fig, path, top=0.78)


def run_explanations(config: dict) -> pd.DataFrame:
    paths = config["paths"]
    random_state = config["data"]["random_state"]
    predictions = pd.read_csv(paths["reports"] / "test_predictions.csv")
    examples = pick_examples(predictions)
    # The lemmatized text the TF-IDF model reads is only in the split file.
    test = load_splits(config)["test"].set_index("text")
    examples = examples.assign(text_lemma=test.loc[examples["text"], "text_lemma"].to_numpy())

    logreg = joblib.load(paths["models"] / "baseline_logistic_regression.joblib")

    def bert_proba(texts: list[str]) -> np.ndarray:
        spam = predict_spam_proba(texts, config)
        return np.column_stack([1 - spam, spam])

    lr_weights = explain(examples["text_lemma"].tolist(), logreg.predict_proba, 2000, random_state)
    bert_weights = explain(examples["text"].tolist(), bert_proba, 1000, random_state)

    rows = []
    records = examples.to_dict("records")
    for i, (row, lr, bert) in enumerate(zip(records, lr_weights, bert_weights), start=1):
        subject = row["text"].split("\n", 1)[0].strip()
        subject = subject if len(subject) <= 70 else subject[:67] + "..."
        panels = {
            "TF-IDF + logistic regression (lemmas)": (row["TF-IDF + Logistic Regression | score"], lr),
            "Romanian BERT": (row["Romanian BERT | score"], bert),
        }
        subtitle = f"Actual label: {'spam' if row['label'] else 'ham'} ({row['category'].replace('_', ' ')})"
        plot_explanation(panels, f"„{subject}”", subtitle, paths["figures"] / f"lime_example_{i}.png")
        for model, weights in (("logistic_regression", lr), ("bert", bert)):
            rows += [{"example": i, "file": row["file"], "label": row["label"], "model": model, "word": w, "weight": v}
                     for w, v in weights]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config()
    weights = run_explanations(config)
    weights.round(4).to_csv(config["paths"]["reports"] / "lime_weights.csv", index=False)
    print(weights.groupby(["example", "model"]).head(3).to_string(index=False))
