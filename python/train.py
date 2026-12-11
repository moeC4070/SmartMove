"""Recherche d'hyperparamètres (train uniquement, GroupKFold par sujet)."""
import json
import platform
import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from data import SEED, MODELS_DIR, RESULTS_DIR, load_split

CV = GroupKFold(n_splits=5)


def search_spaces():
    scale = ("scaler", StandardScaler())
    return {
        "KNN": (Pipeline([scale, ("clf", KNeighborsClassifier())]),
                {"scaler": [StandardScaler(), "passthrough"],  # effet de la standardisation
                 "clf__n_neighbors": [3, 5, 9, 15, 21, 31]}),
        "Regression_logistique": (Pipeline([scale, ("clf", LogisticRegression(max_iter=3000))]),
                                  {"clf__C": [0.01, 0.1, 1, 10]}),
        # Les arbres sont insensibles à l'échelle : pas de standardisation.
        "Random_Forest": (Pipeline([("clf", RandomForestClassifier(random_state=SEED))]),
                          {"clf__n_estimators": [100, 300],
                           "clf__max_depth": [None, 15, 30],
                           "clf__min_samples_leaf": [1, 3]}),
        "SVM": (Pipeline([scale, ("clf", SVC())]),
                [{"clf__kernel": ["linear"], "clf__C": [0.01, 0.1, 1]},
                 {"clf__kernel": ["rbf"], "clf__C": [1, 10, 100],
                  "clf__gamma": ["scale", 0.001, 0.0001]}]),
    }


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    X, y, groups = load_split("train")
    summary = {}
    for name, (pipe, grid) in search_spaces().items():
        print(f"Recherche : {name}")
        search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=CV, n_jobs=-1)
        search.fit(X, y, groups=groups)
        joblib.dump(search.best_estimator_, MODELS_DIR / f"{name}.joblib")
        pd.DataFrame(search.cv_results_).to_csv(RESULTS_DIR / f"cv_{name}.csv", index=False)
        summary[name] = {"cv_f1_macro": search.best_score_,
                         "cv_std": search.cv_results_["std_test_score"][search.best_index_],
                         "params": {k: str(v) for k, v in search.best_params_.items()},
                         "refit_s": search.refit_time_}
        print(summary[name])

    # Le meilleur modèle est choisi sur la validation croisée, jamais sur le test.
    best = max(summary, key=lambda n: summary[n]["cv_f1_macro"])
    joblib.dump({"pipeline": joblib.load(MODELS_DIR / f"{best}.joblib"),
                 "features": list(X.columns), "name": best},
                MODELS_DIR / "best_model.joblib")
    info = {"best": best, "seed": SEED, "n_splits": CV.n_splits, "models": summary,
            "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__}}
    (RESULTS_DIR / "training_summary.json").write_text(json.dumps(info, indent=2))
    print("Meilleur modèle (CV) :", best)


if __name__ == "__main__":
    main()
