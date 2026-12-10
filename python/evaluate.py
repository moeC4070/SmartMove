"""Final test evaluation. Run once, after train.py."""
from time import perf_counter
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, precision_recall_fscore_support)
from data_loading import load
from train import MODELS, RESULTS


def main():
    Xtr, ytr, _ = load("train")
    X, y, _ = load("test")
    rows = []
    for name in ["knn", "logreg", "rf", "svm"]:
        model = joblib.load(MODELS / f"{name}.joblib")
        start = perf_counter()
        clone(model).fit(Xtr, ytr)
        fit_time = perf_counter() - start
        start = perf_counter()
        pred = model.predict(X)
        infer_time = perf_counter() - start
        p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
        rows.append([name, accuracy_score(y, pred), p, r, f, fit_time, infer_time])
        (RESULTS / f"report_{name}.txt").write_text(
            classification_report(y, pred, digits=4, zero_division=0))
        ConfusionMatrixDisplay.from_predictions(y, pred, xticks_rotation=45)
        plt.title(name)
        plt.tight_layout()
        plt.savefig(RESULTS / f"confusion_{name}.png", dpi=150)
        plt.close()
        pd.DataFrame({"row": X.index, "true": y, "pred": pred})[y != pred].to_csv(
            RESULTS / f"errors_{name}.csv", index=False)
    table = pd.DataFrame(rows, columns=["model", "accuracy", "precision", "recall",
                                        "f1_macro", "train_s", "inference_s"])
    table.to_csv(RESULTS / "test_results.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
