"""
app.py
------
Application Streamlit de démonstration SmartMove.

Charge le pipeline final (LogReg tunée), propose deux modes de démo :
    1. Sélection d'une observation préenregistrée (depuis reports/app_samples.csv).
    2. Upload d'un CSV au format UCI HAR (561 features).

Affiche : activité prédite, description de l'activité, probabilités de
classe, valeurs de l'observation sur les 10 features les plus influentes
(permutation importance) et avertissements (calibration, SITTING/STANDING).

Lancement :
    streamlit run app.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------- #
# Constantes
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

PIPELINE_PATH = MODELS_DIR / "logreg_tuned.pkl"
SAMPLES_PATH = REPORTS_DIR / "app_samples.csv"
IMPORTANCE_PATH = REPORTS_DIR / "permutation_importance.csv"

N_FEATURES = 561

# Noms affichés (plus lisibles que les noms UCI bruts)
ACTIVITY_NAMES = {
    1: "Marcher (WALKING)",
    2: "Monter un escalier (WALKING_UPSTAIRS)",
    3: "Descendre un escalier (WALKING_DOWNSTAIRS)",
    4: "Assis (SITTING)",
    5: "Debout (STANDING)",
    6: "Allongé (LAYING)",
}

# Courte description affichée avec la prédiction ("informations descriptives")
ACTIVITY_DESCRIPTIONS = {
    1: "Marche sur terrain plat : mouvement périodique, forte activité du gyroscope.",
    2: "Montée d'escalier : marche avec inclinaison du corps vers l'avant.",
    3: "Descente d'escalier : marche avec impacts plus marqués à chaque pas.",
    4: "Posture assise : téléphone quasi immobile, torse légèrement incliné.",
    5: "Posture debout : téléphone quasi immobile, torse plus vertical que assis.",
    6: "Posture allongée : le téléphone est à plat, la gravité change d'axe.",
}

# Emoji par classe (un peu de vie dans l'UI)
ACTIVITY_EMOJI = {
    1: "🚶", 2: "⬆️", 3: "⬇️", 4: "🪑", 5: "🧍", 6: "🛌",
}


# --------------------------------------------------------------------------- #
# Chargement des ressources (cache Streamlit)
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_pipeline():
    """
    Charge le pipeline final (LogReg tunée) depuis models/.

    @st.cache_resource : Streamlit met en cache l'objet entre les reruns,
    évitant de recharger 561 coefficients à chaque clic.
    """
    if not PIPELINE_PATH.exists():
        st.error(f"❌ Pipeline introuvable : {PIPELINE_PATH}")
        st.stop()
    return joblib.load(PIPELINE_PATH)


@st.cache_data
def load_samples():
    """
    Charge les exemples préenregistrés (reports/app_samples.csv).

    @st.cache_data : cache les données entre les reruns.
    """
    if not SAMPLES_PATH.exists():
        return None
    return pd.read_csv(SAMPLES_PATH)


@st.cache_data
def load_importance():
    """Charge le top des features importantes (si disponible)."""
    if not IMPORTANCE_PATH.exists():
        return None
    return pd.read_csv(IMPORTANCE_PATH)


def get_feature_names():
    """
    Récupère les noms des 561 features depuis le pipeline.

    Le pipeline est un Pipeline(scaler, clf). On ne peut pas extraire
    directement les noms de features. On les récupère depuis le CSV
    d'exemples, qui contient les colonnes dans le bon ordre.
    """
    samples = load_samples()
    if samples is None:
        st.error("❌ Impossible de récupérer les noms de features. "
                 "Vérifiez reports/app_samples.csv.")
        st.stop()
    # On exclut les colonnes meta
    meta_cols = {"activity_id", "activity_name"}
    return [c for c in samples.columns if c not in meta_cols]


# --------------------------------------------------------------------------- #
# Validation du CSV uploadé
# --------------------------------------------------------------------------- #
def validate_csv(df: pd.DataFrame, expected_features: list[str]) -> tuple[bool, str]:
    """
    Vérifie qu'un DataFrame uploadé est compatible avec le pipeline.

    Règles :
      - 561 colonnes exactement,
      - noms de colonnes identiques (dans le même ordre) que X_train,
      - toutes les valeurs numériques,
      - pas de NaN.

    Retourne (is_valid, message).
    """
    # --- Nombre de colonnes ---
    if df.shape[1] != N_FEATURES:
        return False, (
            f"❌ Nombre de colonnes incorrect : {df.shape[1]} au lieu de {N_FEATURES}. "
            f"Le CSV doit contenir exactement les 561 features UCI HAR."
        )

    # --- Noms de colonnes (dans l'ordre) ---
    if list(df.columns) != expected_features:
        # Détecte si les colonnes sont là mais dans le désordre
        if set(df.columns) == set(expected_features):
            return False, (
                "❌ Les colonnes sont présentes mais **dans le désordre**. "
                "Le CSV doit respecter l'ordre exact de features.txt."
            )
        # Détecte les colonnes manquantes / en trop
        missing = set(expected_features) - set(df.columns)
        extra = set(df.columns) - set(expected_features)
        msg = "❌ Noms de colonnes incompatibles."
        if missing:
            msg += f" Manquantes : {len(missing)} (ex. {list(missing)[:2]})."
        if extra:
            msg += f" En trop : {len(extra)} (ex. {list(extra)[:2]})."
        return False, msg

    # --- Types numériques ---
    try:
        df_numeric = df.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError):
        return False, "❌ Le CSV contient des valeurs non numériques."

    # --- NaN ---
    if df_numeric.isna().any().any():
        n_nan = int(df_numeric.isna().sum().sum())
        return False, f"❌ Le CSV contient {n_nan} valeurs manquantes (NaN)."

    return True, "✅ CSV valide."


# --------------------------------------------------------------------------- #
# Affichage des résultats
# --------------------------------------------------------------------------- #
def show_top_features(x_row: np.ndarray, feature_names: list, top_k: int = 10):
    """
    Affiche les valeurs de l'observation sur les `top_k` features les plus
    influentes du modèle (classement de reports/permutation_importance.csv).

    Les features UCI HAR sont normalisées entre -1 et 1 : on lit donc le
    graphique comme "où se situe cette observation sur chaque feature clé".
    """
    importance = load_importance()
    if importance is None:
        return
    # On garde uniquement les features connues de l'application
    top = [f for f in importance["feature"].head(top_k) if f in feature_names]
    if not top:
        return
    idx = [feature_names.index(f) for f in top]
    st.markdown(f"### Valeurs de l'observation sur les {len(top)} features les plus influentes")
    st.bar_chart(pd.DataFrame({"valeur": x_row[idx]}, index=top))
    st.caption(
        "Features classées par importance par permutation (modèle global, "
        "calculée sur le test). Elles indiquent ce sur quoi le modèle "
        "s'appuie, pas la cause de l'activité."
    )


def display_prediction(result: dict, show_probabilities: bool = True,
                       feature_names: list = None):
    """
    Affiche l'activité prédite, sa description, les probabilités
    (bar chart), les features influentes et les avertissements.

    `result` contient : activity_id, probabilities (dict), et
    éventuellement true_activity_id et x_row (valeurs des 561 features).
    """
    activity_id = result["activity_id"]
    activity_label = ACTIVITY_NAMES.get(activity_id, f"Inconnu ({activity_id})")
    emoji = ACTIVITY_EMOJI.get(activity_id, "")

    # --- Activité prédite (en grand) ---
    st.markdown(f"## {emoji} Activité prédite : **{activity_label}**")
    st.caption(ACTIVITY_DESCRIPTIONS.get(activity_id, ""))

    # --- Vraie classe (si disponible) ---
    if "true_activity_id" in result:
        true_id = result["true_activity_id"]
        true_label = ACTIVITY_NAMES.get(true_id, f"Inconnu ({true_id})")
        if true_id == activity_id:
            st.success(f"✅ Vraie classe : {true_label} — prédiction correcte.")
        else:
            st.error(f"❌ Vraie classe : {true_label} — prédiction incorrecte.")

    # --- Probabilités de classe ---
    if show_probabilities and "probabilities" in result:
        proba = result["probabilities"]
        df_proba = pd.DataFrame({
            "Activité": [ACTIVITY_NAMES[c] for c in sorted(proba.keys())],
            "Probabilité": [proba[c] for c in sorted(proba.keys())],
        }).sort_values("Probabilité", ascending=True)

        st.markdown("### Probabilités de classe")
        st.bar_chart(df_proba.set_index("Activité"))

        st.caption(
            "⚠️ **Les probabilités ne sont pas parfaitement calibrées.** "
            "Elles indiquent une tendance relative, pas une probabilité "
            "au sens statistique strict."
        )

        # --- Avertissement SITTING/STANDING ---
        proba_sitting = proba.get(4, 0.0)
        proba_standing = proba.get(5, 0.0)
        if proba_sitting + proba_standing > 0.5:
            st.warning(
                "⚠️ **Ambiguïté SITTING/STANDING détectée.** "
                "Ces deux postures ont des signatures inertielles proches. "
                "La prédiction est peu fiable entre ces deux classes."
            )

    # --- Visualisation des features influentes ---
    if "x_row" in result and feature_names is not None:
        show_top_features(result["x_row"], feature_names)


# --------------------------------------------------------------------------- #
# Mode 1 : observation préenregistrée
# --------------------------------------------------------------------------- #
def mode_sample(pipeline, samples, feature_names):
    """
    Interface du mode 'observation préenregistrée'.
    """
    st.markdown("### Choisissez une observation préenregistrée")

    if samples is None:
        st.error("❌ Fichier d'exemples introuvable : reports/app_samples.csv")
        st.stop()

    # Construire les labels "index — activité"
    options = []
    for i, row in samples.iterrows():
        act = ACTIVITY_NAMES.get(int(row["activity_id"]), "Inconnu")
        options.append(f"Observation {i+1:02d} — {act}")

    idx_selected = st.selectbox(
        "Observation :", options=range(len(options)),
        format_func=lambda i: options[i],
    )

    row = samples.iloc[idx_selected]
    X_obs = row[feature_names].to_numpy(dtype=np.float64).reshape(1, -1)

    # Vraie classe
    true_activity_id = int(row["activity_id"])

    if st.button("🔮 Prédire", type="primary"):
        pred = pipeline.predict(X_obs)[0]
        proba = None
        if hasattr(pipeline, "predict_proba"):
            proba_arr = pipeline.predict_proba(X_obs)[0]
            classes = pipeline.classes_
            proba = {int(c): float(p) for c, p in zip(classes, proba_arr)}

        result = {
            "activity_id": int(pred),
            "true_activity_id": true_activity_id,
            "probabilities": proba,
            "x_row": X_obs[0],
        }
        display_prediction(result, feature_names=feature_names)


# --------------------------------------------------------------------------- #
# Mode 2 : upload CSV
# --------------------------------------------------------------------------- #
def mode_upload(pipeline, feature_names):
    """
    Interface du mode 'upload de CSV'.
    """
    st.markdown("### Uploadez un fichier CSV")
    st.caption(
        "Le CSV doit contenir exactement les 561 features UCI HAR, "
        "dans l'ordre de `features.txt`, avec un header."
    )

    uploaded = st.file_uploader("Choisir un fichier CSV", type=["csv"])
    if uploaded is None:
        return

    try:
        df = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"❌ Impossible de lire le CSV : {e}")
        return

    # --- Validation ---
    is_valid, msg = validate_csv(df, feature_names)
    if not is_valid:
        st.error(msg)
        return
    st.success(msg)

    # --- Prédiction (automatique dès que le fichier est valide) ---
    X = df[feature_names].to_numpy(dtype=np.float64)
    preds = pipeline.predict(X)
    probas = pipeline.predict_proba(X) if hasattr(pipeline, "predict_proba") else None

    def build_result(k: int) -> dict:
        """Résultat détaillé de l'observation numéro k (0 = première ligne)."""
        proba = None
        if probas is not None:
            proba = {int(c): float(p) for c, p in zip(pipeline.classes_, probas[k])}
        return {"activity_id": int(preds[k]), "probabilities": proba, "x_row": X[k]}

    if len(preds) == 1:
        # Une seule observation : affichage détaillé direct
        display_prediction(build_result(0), feature_names=feature_names)
        return

    # Plusieurs observations : tableau récapitulatif puis détail au choix
    st.markdown(f"### Prédictions pour {len(preds)} observations")
    df_out = pd.DataFrame({
        "Observation": range(1, len(preds) + 1),
        "Activité prédite": [ACTIVITY_NAMES.get(int(p), "?") for p in preds],
    })
    if probas is not None:
        df_out["Probabilité max (non calibrée)"] = probas.max(axis=1).round(3)
    st.dataframe(df_out)

    k = st.selectbox(
        "Voir le détail d'une observation :", options=range(len(preds)),
        format_func=lambda i: f"Observation {i + 1}",
    )
    display_prediction(build_result(k), feature_names=feature_names)


# --------------------------------------------------------------------------- #
# Interface principale
# --------------------------------------------------------------------------- #
def main():
    """Construit la page : en-tête, chargement des ressources, choix du mode."""
    # --- Configuration de la page ---
    st.set_page_config(
        page_title="SmartMove — Reconnaissance d'activités",
        page_icon="🚶",
        layout="wide",
    )

    # --- Header ---
    st.title("🚶 SmartMove")
    st.markdown(
        "**Reconnaissance d'activités humaines à partir de capteurs de smartphone**\n\n"
        "Système de classification supervisée entraîné sur le jeu de données "
        "[UCI HAR](https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones). "
        "Il identifie l'une des 6 activités suivantes à partir de 561 features "
        "extraites d'un accéléromètre et d'un gyroscope :"
    )

    cols = st.columns(3)
    activities_list = [
        "🚶 Marcher", "⬆️ Monter", "⬇️ Descendre",
        "🪑 Assis", "🧍 Debout", "🛌 Allongé",
    ]
    for i, act in enumerate(activities_list):
        cols[i % 3].markdown(f"- {act}")

    st.divider()

    # --- Chargement des ressources ---
    pipeline = load_pipeline()
    samples = load_samples()
    feature_names = get_feature_names()

    # --- Sidebar : choix du mode ---
    st.sidebar.title("Mode de démonstration")
    mode = st.sidebar.radio(
        "Choisir le mode :",
        options=["Observation préenregistrée", "Upload CSV"],
    )

    st.sidebar.divider()
    st.sidebar.markdown("### À propos")
    st.sidebar.markdown(
        "- **Modèle** : Régression logistique (C=0.1)\n"
        "- **Performance** : F1 macro = 0.95 sur test\n"
        "- **Features** : 561 UCI HAR\n"
        "- **Confusions connues** : SITTING ↔ STANDING"
    )

    # --- Main : affichage selon le mode ---
    if mode == "Observation préenregistrée":
        mode_sample(pipeline, samples, feature_names)
    else:
        mode_upload(pipeline, feature_names)


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    main()