"""Application Streamlit : streamlit run app/app.py  (ou python/app.py)"""
import sys
from pathlib import Path

for folder in ("python", "Python"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / folder))

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from data import LABELS, MODELS_DIR, load_split, load_signal

FR = {1: "Marche", 2: "Montée d'escalier", 3: "Descente d'escalier",
      4: "Assis", 5: "Debout", 6: "Allongé"}

st.set_page_config(page_title="SmartMove", page_icon="🏃", layout="wide")
st.markdown("""<style>
.result {padding:1.2rem 1.5rem;border-radius:12px;background:var(--secondary-background-color);
         border-left:6px solid #2e7d6b;margin-bottom:1rem}
.result.bad {border-left-color:#c0392b}
.result small {opacity:.7}
.result h1 {margin:0;padding:0;font-size:2.4rem}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return joblib.load(MODELS_DIR / "best_model.joblib")


@st.cache_data
def get_test():
    return load_split("test")


@st.cache_data
def get_signal(name):
    return load_signal(name)


def validate(df, features):
    """Contrôle nombre, noms, ordre et valeurs. Retourne un message d'erreur ou None."""
    cols = list(df.columns)
    if len(cols) != len(features):
        return f"{len(cols)} colonnes reçues, {len(features)} attendues."
    if set(cols) != set(features):
        return f"Noms de colonnes inconnus, par exemple : {sorted(set(cols) - set(features))[:3]}"
    if cols != features:
        return "Les noms sont corrects mais l'ordre des colonnes ne l'est pas."
    if df.empty:
        return "Le fichier ne contient aucune observation."
    values = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        return "Valeurs manquantes, infinies ou non numériques détectées."
    return None


if not (MODELS_DIR / "best_model.joblib").exists():
    st.error("Aucun modèle trouvé. Lancez d'abord : python Python/train.py")
    st.stop()
bundle = get_model()
model, features = bundle["pipeline"], bundle["features"]

# ------------------------------------------------------------------ Barre latérale
with st.sidebar:
    st.title("SmartMove")
    st.caption(f"Modèle utilisé : {bundle['name'].replace('_', ' ')}")
    st.divider()
    st.subheader("Données")
    source = st.radio("Source", ["Observation de test", "Fichier CSV"])

    index, truth = None, None
    if source == "Observation de test":
        X_test, y_test, subjects = get_test()
        choice = st.selectbox("Activité réelle", ["Toutes"] + [FR[c] for c in LABELS])
        if choice == "Toutes":
            pool = np.arange(len(X_test))
        else:
            code = [c for c in LABELS if FR[c] == choice][0]
            pool = np.where(y_test.to_numpy() == code)[0]
        if st.button("Observation aléatoire"):
            st.session_state["pos"] = int(np.random.randint(1, len(pool) + 1))
        st.session_state["pos"] = min(st.session_state.get("pos", 1), len(pool))
        pos = st.number_input("Numéro dans la sélection", 1, len(pool), key="pos")
        index = int(pool[pos - 1])
        data = X_test.iloc[[index]]
        truth = int(y_test.iloc[index])
        st.caption(f"{len(pool)} observations disponibles. Sujet {subjects.iloc[index]}.")
    else:
        file = st.file_uploader("CSV avec en-tête", type="csv")
        st.caption("Une ligne par observation, 561 colonnes dans l'ordre du jeu UCI HAR.")
        data = None
        if file is not None:
            try:
                data = pd.read_csv(file)
            except Exception as exc:
                st.error(f"Lecture impossible : {exc}")
                data = None
            if data is not None:
                error = validate(data, features)
                if error:
                    st.error(f"Fichier incompatible. {error}")
                    data = None
                else:
                    data = data.astype(float)

    st.divider()
    st.subheader("Affichage")
    top_n = st.slider("Caractéristiques affichées", 5, 30, 15)
    show_signals = st.checkbox("Signaux du capteur", value=True)

# ------------------------------------------------------------------ Page principale
st.title("Reconnaissance d'activité")
if data is None:
    st.info("Choisissez une observation de test ou importez un CSV dans la barre latérale. "
            "Pour obtenir un modèle de fichier, sélectionnez une observation de test "
            "et téléchargez-la.")
    st.stop()

preds = model.predict(data)
row = 0
if len(data) > 1:
    with st.sidebar:
        row = st.number_input("Ligne du CSV à détailler", 1, len(data), 1) - 1
pred = int(preds[row])

ok = truth is None or truth == pred
detail = ""
if truth is not None:
    detail = (f"Activité réelle : {FR[truth]}. "
              + ("Prédiction correcte." if ok else "Prédiction incorrecte."))
st.markdown(f"""<div class="result {'' if ok else 'bad'}"><small>Activité prédite</small>
<h1>{FR[pred]}</h1><small>{detail}</small></div>""", unsafe_allow_html=True)

tabs = st.tabs(["Signaux", "Caractéristiques", "Scores", "Toutes les prédictions"])

with tabs[0]:
    if index is None:
        st.info("Les signaux ne sont disponibles que pour les observations de test.")
    elif not show_signals:
        st.info("Activez « Signaux du capteur » dans la barre latérale.")
    else:
        left, right = st.columns(2)
        for col, prefix, title in [(left, "total_acc", "Accélération totale"),
                                   (right, "body_gyro", "Vitesse angulaire")]:
            try:
                sig = pd.DataFrame({a.upper(): get_signal(f"{prefix}_{a}")[index] for a in "xyz"})
                sig.index = np.arange(len(sig)) / 50  # 50 Hz
                col.subheader(title)
                col.line_chart(sig, x_label="Temps (s)")
            except FileNotFoundError:
                col.info(f"Signal « {prefix} » introuvable.")

with tabs[1]:
    values = data.iloc[row]
    top = values[values.abs().sort_values(ascending=False).index[:top_n]]
    st.subheader(f"{top_n} caractéristiques de plus grande amplitude")
    st.bar_chart(top, horizontal=True)
    st.caption("Les valeurs sont normalisées entre -1 et 1. "
               "L'amplitude décrit l'observation, elle n'explique pas la décision du modèle.")

with tabs[2]:
    if hasattr(model, "predict_proba"):
        proba = pd.Series(model.predict_proba(data.iloc[[row]])[0],
                          index=[FR[c] for c in model.classes_])
        st.bar_chart(proba, horizontal=True)
        st.caption("Estimations du modèle, non vérifiées comme probabilités calibrées.")
    else:
        st.info("Ce modèle ne fournit pas de scores par classe.")

with tabs[3]:
    table = pd.DataFrame({"Activité prédite": [FR[int(p)] for p in preds]})
    table.index = np.arange(1, len(table) + 1)
    if len(table) > 1:
        st.bar_chart(table["Activité prédite"].value_counts())
    st.dataframe(table)
    if index is not None:
        st.download_button("Télécharger cette observation (CSV)", data.to_csv(index=False),
                           "observation.csv", "text/csv")