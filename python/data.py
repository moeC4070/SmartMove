"""Chargement et vérification du jeu UCI HAR."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("SMARTMOVE_DATA", ROOT / "data" / "UCI HAR Dataset"))
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
LABELS = {1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS",
          4: "SITTING", 5: "STANDING", 6: "LAYING"}


def _read(path):
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path} (voir README.md)")
    return pd.read_csv(path, sep=r"\s+", header=None)


def feature_names():
    """features.txt contient des doublons : on ajoute un suffixe pour les distinguer."""
    names = _read(DATA_DIR / "features.txt")[1]
    rank = names.groupby(names).cumcount()
    return [n if r == 0 else f"{n}__{r + 1}" for n, r in zip(names, rank)]


def load_split(split):
    """Retourne X, y, sujets pour split = 'train' ou 'test'."""
    folder = DATA_DIR / split
    X = _read(folder / f"X_{split}.txt")
    X.columns = feature_names()
    y = _read(folder / f"y_{split}.txt")[0]
    subjects = _read(folder / f"subject_{split}.txt")[0]
    assert len(X) == len(y) == len(subjects), "Nombres de lignes incohérents"
    assert not X.isna().any().any(), "Valeurs manquantes détectées"
    return X, y, subjects


def load_signal(name, split="test"):
    """Signal inertiel brut, ex. name='total_acc_x' (une fenêtre de 128 points par ligne)."""
    return _read(DATA_DIR / split / "Inertial Signals" / f"{name}_{split}.txt").to_numpy(np.float32)
