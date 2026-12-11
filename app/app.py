"""Application Streamlit : streamlit run python/app.py"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from data import LABELS, MODELS_DIR, load_split, load_signal

FR = {1: "Marcher", 2: "Monter un escalier", 3: "Descendre un escalier",
      4: "Être assis", 5: "Être debout", 6: "Être allongé"}


@st.cache_resource
def get_model():
    return joblib.load(MODELS_DIR / "best_model.joblib")


@st.cache_data
def get_test():
    return load_split("test")


@st.cache_data
def get_signals():
    return {a: load_signal(f"total_acc_{a}") for a in "xyz"}


def validate(df, features):
    """Contrôle nombre, noms, ordre et valeurs. Retourne un message d'erreur ou None."""
    cols = list(df.columns)
    if len(cols) != len(features):
        return f"{len(cols)} colonnes reçues, {len(features)} attendues."
    if set(cols) != set(features):
        return f"Noms inconnus, par exemple : {sorted(set(cols) - set(features))[:3]}"
    if cols != features:
        return "Les noms sont corrects mais l'ordre des colonnes ne l'est pas."
    if df.empty:
        return "Le fichier ne contient aucune observation."
    values = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        return "Valeurs manquantes, infinies ou non numériques détectées."
    return None


st.title("SmartMove")
st.write("Reconnaissance d'activités à partir des 561 caractéristiques UCI HAR.")
if not (MODELS_DIR / "best_model.joblib").exists():
    st.error("Aucun modèle trouvé. Lancez d'abord : python python/train.py")
    st.stop()
bundle = get_model()
model, features = bundle["pipeline"], bundle["features"]
st.caption(f"Modèle : {bundle['name']}")

source = st.radio("Source des données", ["Observation de test", "Fichier CSV"], horizontal=True)
index = None
if source == "Observation de test":
    X_test, y_test, subjects = get_test()
    index = st.number_input("Numéro de l'observation", 0, len(X_test) - 1, 0)
    data = X_test.iloc[[index]]
    st.write(f"Sujet {subjects.iloc[index]}, activité réelle : {FR[y_test.iloc[index]]}")
    st.download_button("Télécharger cette observation (CSV)",
                       data.to_csv(index=False), "exemple.csv", "text/csv")
else:
    file = st.file_uploader("CSV avec en-tête, une ligne par observation", type="csv")
    if file is None:
        st.stop()
    try:
        data = pd.read_csv(file)
    except Exception as exc:
        st.error(f"Lecture impossible : {exc}")
        st.stop()
    error = validate(data, features)
    if error:
        st.error(f"Fichier incompatible. {error}")
        st.stop()
    data = data.astype(float)

pred = model.predict(data)
st.subheader("Prédictions")
st.dataframe(pd.DataFrame({"activité": [FR[p] for p in pred],
                           "code": [LABELS[p] for p in pred]}))
row = st.number_input("Ligne à détailler", 0, len(data) - 1, 0) if len(data) > 1 else 0

if hasattr(model, "predict_proba"):
    st.subheader("Scores par classe")
    proba = model.predict_proba(data.iloc[[row]])[0]
    st.bar_chart(pd.Series(proba, index=[FR[c] for c in model.classes_]))
    st.caption("Estimations du modèle, non vérifiées comme probabilités calibrées.")

st.subheader("Caractéristiques de plus grande amplitude")
values = data.iloc[row]
st.bar_chart(values[values.abs().sort_values(ascending=False).index[:15]])

if index is not None:
    try:
        st.subheader("Signal d'accélération totale (2,56 s)")
        st.line_chart(pd.DataFrame({a: s[index] for a, s in get_signals().items()}))
    except FileNotFoundError:
        st.info("Signaux inertiels non disponibles.")
