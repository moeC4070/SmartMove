"""Grid search on the training set only, grouped by subject."""
import json
import joblib
import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV, GroupKFold
from data_loading import ROOT, load
from preprocessing import SEED, models

MODELS, RESULTS = ROOT / "models", ROOT / "results"


def main():
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    X, y, groups = load("train")
    summary = {}
    for name, (pipe, grid) in models().items():
        search = GridSearchCV(pipe, grid, scoring="f1_macro",
                              cv=GroupKFold(5), n_jobs=-1)
        search.fit(X, y, groups=groups)
        joblib.dump(search.best_estimator_, MODELS / f"{name}.joblib")
        pd.DataFrame(search.cv_results_).to_csv(RESULTS / f"cv_{name}.csv", index=False)
        summary[name] = {"cv_f1": search.best_score_,
                         "params": {k: str(v) for k, v in search.best_params_.items()}}
        print(name, summary[name])
    # the final model is chosen on cross-validation, never on the test set
    best = max(summary, key=lambda n: summary[n]["cv_f1"])
    joblib.dump(joblib.load(MODELS / f"{best}.joblib"), MODELS / "best_pipeline.joblib")
    info = {"best": best, "seed": SEED, "sklearn": sklearn.__version__, "models": summary}
    (RESULTS / "training.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
