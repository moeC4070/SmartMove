"""Expériences E1 à E4 et comparaison accéléromètre / gyroscope."""
import time
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from data import MODELS_DIR, RESULTS_DIR, load_split
from evaluate import timed_predict
from train import CV


def with_selection(model, k):
    """La sélection est dans le pipeline : elle est réapprise dans chaque pli."""
    steps = [(n, clone(s) if s != "passthrough" else s) for n, s in model.steps]
    return Pipeline([("select", SelectKBest(f_classif, k=k))] + steps)


def measure(label, pipe, X, y, groups, X_test, y_test):
    cv = cross_val_score(pipe, X, y, groups=groups, cv=CV, scoring="f1_macro", n_jobs=-1)
    start = time.perf_counter()
    pipe.fit(X, y)
    fit_s = time.perf_counter() - start
    infer_s, pred = timed_predict(pipe, X_test)
    return {"experience": label, "n_features": X.shape[1], "cv_f1_macro": cv.mean(),
            "test_f1_macro": f1_score(y_test, pred, average="macro"),
            "apprentissage_s": fit_s, "inference_s": infer_s}


def main():
    model = joblib.load(MODELS_DIR / "best_model.joblib")["pipeline"]
    X, y, groups = load_split("train")
    X_test, y_test, _ = load_split("test")
    rows = []
    for label, k in [("E1", "all"), ("E2", 100), ("E3", 50), ("E4", 20)]:
        row = measure(label, with_selection(model, k), X, y, groups, X_test, y_test)
        row["n_features"] = X.shape[1] if k == "all" else k
        rows.append(row)
    for label, key in [("Accelerometre", "Acc"), ("Gyroscope", "Gyro")]:
        cols = [c for c in X.columns if key in c]
        rows.append(measure(label, clone(model), X[cols], y, groups, X_test[cols], y_test))
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "feature_selection.csv", index=False)
    return table


if __name__ == "__main__":
    print(main().to_string(index=False))
