"""Pipelines and grids. Every fitted step is inside the pipeline (no leakage)."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42


def models():
    """name -> (pipeline, parameter grid)"""
    scale = ("scaler", StandardScaler())
    C = [0.1, 1, 10]
    return {
        "knn": (Pipeline([scale, ("clf", KNeighborsClassifier())]),
                {"scaler": [StandardScaler(), "passthrough"],
                 "clf__n_neighbors": [3, 5, 11, 21, 31]}),
        "logreg": (Pipeline([scale, ("clf", LogisticRegression(max_iter=3000))]),
                   {"clf__C": [0.01, 0.1, 1, 10]}),
        # trees do not depend on feature scale, so no scaler
        "rf": (Pipeline([("clf", RandomForestClassifier(random_state=SEED))]),
               {"clf__n_estimators": [100, 300],
                "clf__max_depth": [10, 20, None],
                "clf__min_samples_leaf": [1, 3]}),
        "svm": (Pipeline([scale, ("clf", SVC())]),
                [{"clf__kernel": ["linear"], "clf__C": C},
                 {"clf__kernel": ["rbf"], "clf__C": C,
                  "clf__gamma": ["scale", 0.001, 0.01]}]),
    }
