"""
feature_selection.py
--------------------
Expériences de sélection de caractéristiques pour SmartMove (E1–E4).

Ce module implémente les 4 configurations imposées par le PDF
(section 5.6, Tableau 4) :
    - E1 : 561 features (référence, pas de sélection)
    - E2 : 100 features
    - E3 : 50 features
    - E4 : 20 features

La sélection utilise SelectKBest(f_classif) -- ANOVA F-value --
et est TOUJOURS intégrée à l'intérieur d'un Pipeline, afin que les
features soient choisies sur le train du pli uniquement (anti-leakage).

Ce module ne touche PAS au test. Les expériences se font sur X_train,
y_train, subjects_train par CV GroupKFold(5).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline

from src.preprocessing import evaluate_cv


# --------------------------------------------------------------------------- #
# Constantes : les 4 configurations imposées par le PDF
# --------------------------------------------------------------------------- #
CONFIGS = {
    "E1_561": 561,
    "E2_100": 100,
    "E3_50":  50,
    "E4_20":  20,
}


# --------------------------------------------------------------------------- #
# Construction du pipeline avec sélection
# --------------------------------------------------------------------------- #
def make_pipeline_with_selection(
    base_pipeline: Pipeline,
    k: int,
) -> Pipeline:
    """
    Insère une étape SelectKBest(k) dans un pipeline existant.

    Le pipeline de base est de la forme :
        Pipeline([("scaler", StandardScaler()), ("clf", <classifieur>)])

    On insère `("select", SelectKBest(f_classif, k=k))` ENTRE le scaler
    et le classifieur :
        Pipeline([("scaler", ...), ("select", ...), ("clf", ...)])

    Pourquoi entre les deux ? Parce que :
      - la standardisation doit être appliquée AVANT le calcul des F-values
        (sinon les features à grande variance dominent artificiellement),
      - le classifieur doit recevoir uniquement les K features sélectionnées.

    Si k == 561 (E1), on retourne le pipeline original sans SelectKBest :
    sélectionner les 561 features revient à ne rien faire.

    Paramètres
    ----------
    base_pipeline : Pipeline
        Pipeline existant produit par make_logreg_pipeline(), etc.
    k : int
        Nombre de features à garder (20, 50, 100 ou 561).

    Retour
    ------
    Pipeline avec 2 ou 3 étapes selon k.
    """
    if k <= 0 or k > 561:
        raise ValueError(f"k doit être dans [1, 561], obtenu {k}")

    if k == 561:
        # E1 : pas de sélection, on renvoie le pipeline original.
        return base_pipeline

    # On clone les étapes existantes pour ne pas partager l'état.
    # scikit-learn fournit `_clone` mais son usage privé est déconseillé ;
    # le plus simple est de reconstruire à partir des étapes du pipeline.
    steps = list(base_pipeline.steps)  # [("scaler", ...), ("clf", ...)]

    # On insère l'étape de sélection AVANT la dernière (le classifieur).
    selector = ("select", SelectKBest(score_func=f_classif, k=k))
    new_steps = steps[:-1] + [selector] + steps[-1:]
    return Pipeline(new_steps)


# --------------------------------------------------------------------------- #
# Évaluation des 4 configurations
# --------------------------------------------------------------------------- #
def evaluate_configurations(
    base_pipeline: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_name: str,
    n_splits: int = 5,
) -> dict[str, Any]:
    """
    Évalue un modèle pour les 4 configurations E1–E4 par CV GroupKFold.

    Pour chaque configuration k ∈ {561, 100, 50, 20} :
      - construit un pipeline avec SelectKBest(k) (ou sans si k=561),
      - l'évalue par evaluate_cv sur (X, y, groups),
      - stocke le F1 macro moyen, l'écart-type, le temps d'apprentissage
        moyen par pli et le temps de prédiction moyen par pli (énoncé §5.6).

    Paramètres
    ----------
    base_pipeline : Pipeline
        Un pipeline "sans sélection", par exemple make_logreg_pipeline(C=0.1).
    X, y, groups : np.ndarray
        Données d'ENTRAÎNEMENT uniquement (jamais le test).
    model_name : str
        Nom affiché dans les résultats (ex. "LogReg").
    n_splits : int
        Nombre de plis GroupKFold.

    Retour
    ------
    dict avec une clé par configuration :
        {
          "E1_561": {"k": 561, "f1_mean": ..., "f1_std": ...,
                     "fit_time": ..., "score_time": ...},
          "E2_100": {...},
          "E3_50":  {...},
          "E4_20":  {...},
        }
    """
    results = {}
    for config_name, k in CONFIGS.items():
        print(f"  Évaluation {config_name} (k={k}) — {model_name}...")
        pipe = make_pipeline_with_selection(base_pipeline, k=k)

        cv_result = evaluate_cv(pipe, X, y, groups, n_splits=n_splits)

        results[config_name] = {
            "k":      k,
            "f1_mean": cv_result["f1_macro_mean"],
            "f1_std":  cv_result["f1_macro_std"],
            "fit_time":   cv_result["fit_time_mean"],     # secondes, moyenne par pli
            "score_time": cv_result["score_time_mean"],   # secondes, moyenne par pli
        }

    return results


# --------------------------------------------------------------------------- #
# Extraction des features sélectionnées (pour l'interprétation)
# --------------------------------------------------------------------------- #
def get_selected_features(
    base_pipeline: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    k: int,
) -> list[str]:
    """
    Fit le pipeline avec sélection sur tout (X, y) et retourne les noms
    des k features sélectionnées.

    ⚠️ ATTENTION : cette fonction fit sur TOUT X. Elle est destinée à
    l'INTERPRÉTATION (rapport, section "quelles features sont gardées ?"),
    PAS à l'évaluation. Pour l'évaluation, la sélection doit rester
    DANS le pipeline de CV (via make_pipeline_with_selection).

    Paramètres
    ----------
    base_pipeline : Pipeline
        Pipeline existant (scaler + classifieur).
    X, y : np.ndarray
        Données d'ENTRAÎNEMENT (typiquement tout X_train).
    feature_names : list[str]
        Liste des 561 noms de features (X_train.columns).
    k : int
        Nombre de features à sélectionner.

    Retour
    ------
    list[str] de longueur k, avec les noms des features sélectionnées.
    """
    pipe = make_pipeline_with_selection(base_pipeline, k=k)
    pipe.fit(X, y)

    # Récupérer le sélecteur (2e étape si k < 561)
    if k == 561:
        return feature_names  # pas de sélection

    selector = pipe.named_steps["select"]
    mask = selector.get_support()  # booléen de longueur 561
    return [name for name, keep in zip(feature_names, mask) if keep]