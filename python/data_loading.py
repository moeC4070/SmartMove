"""Load UCI HAR. Expected folder: data/UCI HAR Dataset/"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "UCI HAR Dataset"


def read(path):
    return pd.read_csv(path, sep=r"\s+", header=None)


def feature_names():
    # features.txt has repeated names: add a suffix to keep them unique
    names = read(DATA / "features.txt")[1]
    n = names.groupby(names).cumcount()
    return [f"{a}_{i}" if i else a for a, i in zip(names, n)]


def load(split):
    """Return X, y (activity names) and subject ids for 'train' or 'test'."""
    X = read(DATA / split / f"X_{split}.txt")
    X.columns = feature_names()
    labels = dict(read(DATA / "activity_labels.txt").values)
    y = read(DATA / split / f"y_{split}.txt")[0].map(labels)
    groups = read(DATA / split / f"subject_{split}.txt")[0]
    assert len(X) == len(y) == len(groups) and X.shape[1] == 561
    assert np.isfinite(X.values).all(), "missing or infinite values"
    return X, y, groups
