"""Évaluation finale sur le test officiel et interprétation."""
import json
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             precision_recall_fscore_support)
from data import SEED, LABELS, MODELS_DIR, RESULTS_DIR, load_split

NAMES = ["KNN", "Regression_logistique", "Random_Forest", "SVM"]


def timed_predict(model, X, repeats=5):
    """Temps médian d'inférence (secondes) et prédictions."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        pred = model.predict(X)
        times.append(time.perf_counter() - start)
    return float(np.median(times)), pred

def main():
    X_train, y_train, _ = load_split("train")
    X, y, _ = load_split("test")
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    for name, ax in zip(NAMES, axes.ravel()):
        model = joblib.load(MODELS_DIR / f"{name}.joblib")
        start = time.perf_counter()
        clone(model).fit(X_train, y_train)  # temps mesuré hors recherche, même machine
        fit_s = time.perf_counter() - start
        infer_s, pred = timed_predict(model, X)
        p, r, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
        rows.append({"modele": name, "accuracy": accuracy_score(y, pred), "precision_macro": p,
                     "rappel_macro": r, "f1_macro": f1, "apprentissage_s": fit_s,
                     "inference_s": infer_s})
        report = classification_report(y, pred, labels=list(LABELS), zero_division=0,
                                       target_names=list(LABELS.values()), output_dict=True)
        pd.DataFrame(report).T.to_csv(RESULTS_DIR / f"report_{name}.csv")
        ConfusionMatrixDisplay.from_predictions(
            y, pred, labels=list(LABELS), display_labels=list(LABELS.values()),
            xticks_rotation=45, ax=ax, colorbar=False)
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "test_metrics.csv", index=False)
    return table


def interpret(n_samples=600, n_repeats=3):
    """Importance par permutation et erreurs du modèle retenu (après choix définitif)."""
    bundle = joblib.load(MODELS_DIR / "best_model.joblib")
    model = bundle["pipeline"]
    X, y, subjects = load_split("test")
    idx = np.random.default_rng(SEED).choice(len(X), min(n_samples, len(X)), replace=False)
    res = permutation_importance(model, X.iloc[idx], y.iloc[idx], scoring="f1_macro",
                                 n_repeats=n_repeats, random_state=SEED, n_jobs=-1)
    importance = pd.DataFrame({"caracteristique": X.columns, "importance": res.importances_mean,
                               "ecart_type": res.importances_std})
    importance = importance.sort_values("importance", ascending=False)
    importance.to_csv(RESULTS_DIR / "permutation_importance.csv", index=False)
    pred = model.predict(X)
    errors = pd.DataFrame({"index": X.index, "sujet": subjects, "reel": y.map(LABELS),
                           "predit": pd.Series(pred).map(LABELS)})[pred != y]
    errors.to_csv(RESULTS_DIR / "errors.csv", index=False)
    return importance, errors


if __name__ == "__main__":
    print(main().to_string(index=False))
    interpret()
