"""TF-IDF baselines: Multinomial Naive Bayes, Logistic Regression and a linear SVM.

Every model picks its regularization by 5-fold CV on the train split, is refit on
train and scored on val and test, once on lemmatized and once on stemmed text,
so the two normalizations can be compared.
"""

import logging
from collections.abc import Callable

import joblib
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data.split import load_splits
from src.features.tfidf import build_tfidf
from src.models.evaluate import category_folds, evaluate, plot_confusion_matrices, plot_dot_comparison, select_param
from src.utils.config import load_config

TEXT_COLUMNS = {"lemma": "text_lemma", "stem": "text_stem"}
DISPLAY_NAMES = {"naive_bayes": "Naive Bayes", "logistic_regression": "Logistic regression",
                 "linear_svm": "Linear SVM"}

logger = logging.getLogger(__name__)


def classifier_grids(config: dict) -> dict[str, tuple[Callable[[float], ClassifierMixin], list[float]]]:
    """Name -> (constructor taking the regularization value, values to try)."""
    random_state = config["data"]["random_state"]
    grids = config["baselines"]
    return {
        "naive_bayes": (lambda alpha: MultinomialNB(alpha=alpha), grids["naive_bayes_alpha"]),
        "logistic_regression": (
            lambda c: LogisticRegression(C=c, max_iter=2000, random_state=random_state),
            grids["logreg_c"],
        ),
        "linear_svm": (lambda c: LinearSVC(C=c, random_state=random_state), grids["svm_c"]),
    }


def make_pipeline(classifier: ClassifierMixin, tfidf_params: dict) -> Pipeline:
    return Pipeline([("tfidf", build_tfidf(tfidf_params)), ("clf", classifier)])


def run_baselines(config: dict) -> pd.DataFrame:
    splits = load_splits(config)
    train = splits["train"]
    paths = config["paths"]
    cv = category_folds(train, config["data"]["random_state"])
    rows, test_matrices = [], {}

    for normalization, column in TEXT_COLUMNS.items():
        for name, (build, values) in classifier_grids(config).items():
            value = select_param(
                lambda v: make_pipeline(build(v), config["tfidf"]),
                values, train[column], train["label"], cv, name=f"{name} / {normalization}",
            )
            pipeline = make_pipeline(build(value), config["tfidf"])
            pipeline.fit(train[column], train["label"])

            for split in ("val", "test"):
                df = splits[split]
                predictions = pipeline.predict(df[column])
                rows.append(
                    {"model": name, "text": normalization, "param": value, "split": split,
                     **evaluate(df["label"], predictions)}
                )
                if split == "test" and normalization == "lemma":
                    test_matrices[DISPLAY_NAMES[name]] = confusion_matrix(df["label"], predictions, labels=[0, 1])

            if normalization == "lemma":
                joblib.dump(pipeline, paths["models"] / f"baseline_{name}.joblib")

    results = pd.DataFrame(rows)
    paths["figures"].mkdir(parents=True, exist_ok=True)
    plot_confusion_matrices(test_matrices, paths["figures"] / "baseline_confusion_matrices.png",
                            title="TF-IDF on lemmas, test split")
    test = results[results["split"] == "test"].assign(
        model=lambda df: df["model"].map(DISPLAY_NAMES),
        text=lambda df: df["text"].map({"lemma": "lemmas", "stem": "stems"}),
    )
    n_spam = int(splits["test"]["label"].sum())
    plot_dot_comparison(
        test, row="model", value="spam_f1", hue="text", path=paths["figures"] / "baseline_spam_f1.png",
        title="TF-IDF baselines: lemmas vs stems",
        subtitle=f"Spam F1 on the test split ({len(splits['test'])} emails, {n_spam} spam). "
                 f"One more error moves F1 by about 0.007.",
        xlabel="spam F1",
    )
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config()
    results = run_baselines(config)
    out_path = config["paths"]["reports"] / "baseline_results.csv"
    results.round(4).to_csv(out_path, index=False)
    columns = ["model", "text", "param", "split", "spam_precision", "spam_recall", "spam_f1",
               "false_positives", "false_negatives"]
    print(results[columns].round(3).to_string(index=False))
    logger.info("saved %s", out_path)
