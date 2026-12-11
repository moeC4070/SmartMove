# SmartMove : reconnaissance d'activités humaines (UCI HAR)

Système de classification de six activités (marche, escaliers, assis, debout, allongé)
à partir de 561 caractéristiques calculées sur les capteurs d'un smartphone.
Quatre modèles sont comparés : KNN, régression logistique, Random Forest, SVM.

## Structure du projet

    SmartMove/
    ├── app/app.py              Application Streamlit
    ├── Python/                 data.py, train.py, evaluate.py, feature_selection.py
    ├── NoteBook/SmartMove.ipynb  Exploration, expériences, commentaires
    ├── Data/UCI HAR Dataset/   Données (à télécharger)
    ├── models/                 Pipelines sauvegardés (créé par train.py)
    ├── results/                Tableaux et figures (créé par les scripts)
    └── requirements.txt

## Installation

    python -m venv .venv
    .venv\Scripts\activate          # Linux / macOS : source .venv/bin/activate
    pip install -r requirements.txt

Versions utilisées pour les résultats du rapport : Python 3.13.1, scikit-learn 1.9.1.

## Données

Télécharger « Human Activity Recognition Using Smartphones » sur le site de l'UCI
Machine Learning Repository, puis décompresser l'archive (elle contient un second zip).
Le dossier doit s'appeler `UCI HAR Dataset` et contenir `features.txt`, `train/` et `test/`,
et se placer dans `Data/`.

Sous Linux ou macOS, le dossier doit s'appeler `data` (en minuscules), ou bien il faut
indiquer son chemin : `export SMARTMOVE_DATA="/chemin/vers/UCI HAR Dataset"`.

## Exécution

Depuis la racine du projet, dans cet ordre :

    python Python/train.py               # recherche d'hyperparamètres (GroupKFold, F1 macro)
    python Python/evaluate.py            # évaluation sur le test officiel, matrices, interprétation
    python Python/feature_selection.py   # expériences E1 à E4, accéléromètre / gyroscope
    streamlit run app/app.py             # application

`train.py` peut prendre plusieurs minutes. Le notebook `NoteBook/SmartMove.ipynb`
enchaîne les mêmes étapes avec l'analyse exploratoire.

## Protocole

- Séparation officielle apprentissage / test conservée ; le test n'est utilisé qu'à la fin.
- Validation croisée `GroupKFold` (5 plis) par participant, métrique F1 macro.
- Standardisation et sélection de caractéristiques placées dans un `Pipeline`.
- Graine aléatoire : 42. Le meilleur modèle est choisi sur la validation croisée.

## Application

Choisir dans la barre latérale une observation de test ou importer un CSV de 561 colonnes
(mêmes noms et même ordre que le jeu UCI HAR). Un fichier incompatible est signalé.
Pour obtenir un fichier modèle, télécharger une observation depuis l'onglet
« Toutes les prédictions ».

## Résultats

Les résultats détaillés (tableaux, matrices de confusion, importances) sont dans `results/`
et commentés dans le rapport.