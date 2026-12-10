"""E1-E4 feature selection and permutation importance. Run after train.py."""
from time import perf_counter
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from data_loading import load
from preprocessing import SEED
from train import MODELS, RESULTS


def main():
    X, y, g = load("train")
    Xte, yte, _ = load("test")
    best = joblib.load(MODELS / "best_pipeline.joblib")
    rows = []
    for k in [561, 100, 50, 20]:
        # hyperparameters are those tuned on all features (mention it in the report)
        pipe = Pipeline([("select", SelectKBest(f_classif, k=k))] + clone(best).steps)
        cv = cross_val_score(pipe, X, y, groups=g, cv=GroupKFold(5),
                             scoring="f1_macro").mean()
        start = perf_counter()
        pipe.fit(X, y)
        fit_time = perf_counter() - start
        start = perf_counter()
        pred = pipe.predict(Xte)
        infer_time = perf_counter() - start
        rows.append([k, cv, f1_score(yte, pred, average="macro"), fit_time, infer_time])
    table = pd.DataFrame(rows, columns=["k", "cv_f1", "test_f1", "train_s", "inference_s"])
    table.to_csv(RESULTS / "feature_selection.csv", index=False)
    print(table.round(4).to_string(index=False))

    # importance measured on subjects held out from a training fold
    tr, va = next(GroupKFold(5).split(X, y, g))
    model = clone(best).fit(X.iloc[tr], y.iloc[tr])
    imp = permutation_importance(model, X.iloc[va], y.iloc[va], scoring="f1_macro",
                                 n_repeats=3, random_state=SEED, n_jobs=-1)
    pd.Series(imp.importances_mean, index=X.columns).nlargest(20).to_csv(
        RESULTS / "importance.csv")


if __name__ == "__main__":
    main()
