"""
interpretation.py
-----------------
Analyse d'interprétation du modèle SmartMove (section 5.7 du PDF).

Trois axes :
    1. Permutation importance : quelles features influencent le plus
       la prédiction du meilleur modèle ? (mesure de corrélation
       prédictive, PAS de causalité).
    2. Analyse des erreurs : sur les prédictions incorrectes, quelles
       sont les confusions dominantes ? Quelles features sont atypiques ?
    3. Analyse ciblée SITTING/STANDING : confirmer ou infirmer
       l'hypothèse de l'EDA.

Ce module peut utiliser X_test, y_test : on est en phase d'interprétation,
pas de sélection de modèle. L'évaluation du F1 a déjà été faite (S5),
le test est consommé pour la métrique mais reste utilisable pour
l'analyse d'erreurs.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix


# --------------------------------------------------------------------------- #
# 1. Permutation importance
# --------------------------------------------------------------------------- #
def compute_permutation_importance(
    pipeline,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 10,
    random_state: int = 42,
    top_k: int = 20,
) -> pd.DataFrame:
    """
    Calcule la permutation importance et retourne un DataFrame trié.

    Principe : pour chaque feature j, on permute aléatoirement ses valeurs
    dans X_test, et on mesure la chute du F1 macro. Une feature importante
    fait chuter le score quand on la permute ; une feature inutile ne
    change rien.

    Cette mesure est une **corrélation prédictive** : elle dit "cette
    feature est utilisée par le modèle pour prédire", PAS "cette feature
    cause l'activité". Un exemple : le numéro de sujet pourrait être
    très prédictif (si l'utilisateur #5 marche toujours vite), mais il
    ne cause pas l'activité.

    Paramètres
    ----------
    pipeline : objet Pipeline scikit-learn déjà entraîné.
    X_test, y_test : np.ndarray
        Données de TEST. La permutation importance est calculée sur le
        test pour mesurer la performance sur des sujets non vus.
    feature_names : list[str]
        Noms des 561 features.
    n_repeats : int
        Nombre de permutations par feature. 10 est un bon compromis
        stabilité / temps de calcul.
    random_state : int
        Reproductibilité.
    top_k : int
        Nombre de features à afficher dans le DataFrame retourné.

    Retour
    ------
    pd.DataFrame avec colonnes : feature, importance_mean, importance_std,
    trié par importance_mean décroissante, limité aux top_k features.
    """
    print(f"Calcul de la permutation importance ({n_repeats} répétitions)...")
    result = permutation_importance(
        pipeline, X_test, y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="f1_macro",
        n_jobs=-1,
    )

    df = pd.DataFrame({
        "feature":         feature_names,
        "importance_mean": result.importances_mean,
        "importance_std":  result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    return df.head(top_k)


def plot_permutation_importance(
    df_importance: pd.DataFrame,
    title: str = "Top features — Permutation Importance (F1 macro)",
    ax=None,
):
    """
    Trace un barh des top features avec leurs barres d'erreur.

    Les features sont affichées de la plus importante (en haut) à la
    moins importante (en bas).
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    # Inverser pour avoir la plus importante en haut
    df = df_importance.iloc[::-1]

    ax.barh(df["feature"], df["importance_mean"],
            xerr=df["importance_std"], color="steelblue", capsize=3)
    ax.set_xlabel("Chute du F1 macro quand la feature est permutée")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    return ax


# --------------------------------------------------------------------------- #
# 2. Analyse des erreurs
# --------------------------------------------------------------------------- #
def analyze_errors(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    activity_names: dict[int, str],
    top_k: int = 10,
) -> dict[str, Any]:
    """
    Analyse les prédictions incorrectes.

    Retour
    ------
    dict avec :
        - n_errors       : nombre total d'erreurs
        - error_rate     : taux d'erreur global
        - top_confusions : liste [(true_class, pred_class, count), ...]
                           des top_k confusions les plus fréquentes
        - per_class_error: dict {classe: taux d'erreur}
    """
    n_total = len(y_true)
    errors = [(int(t), int(p)) for t, p in zip(y_true, y_pred) if t != p]
    n_errors = len(errors)
    error_rate = n_errors / n_total

    # --- Confusions les plus fréquentes ---
    confusion_counts = Counter(errors).most_common(top_k)
    top_confusions = [
        {
            "true":  activity_names[t],
            "pred":  activity_names[p],
            "count": c,
            "pct":   round(100 * c / n_total, 2),
        }
        for (t, p), c in confusion_counts
    ]

    # --- Taux d'erreur par classe ---
    cm = confusion_matrix(y_true, y_pred, labels=sorted(activity_names.keys()))
    row_sums = cm.sum(axis=1)
    per_class_error = {
        activity_names[c]: round(1.0 - cm[i, i] / row_sums[i], 3) if row_sums[i] > 0 else 0.0
        for i, c in enumerate(sorted(activity_names.keys()))
    }

    return {
        "n_errors":       n_errors,
        "error_rate":     error_rate,
        "top_confusions": top_confusions,
        "per_class_error": per_class_error,
    }


def print_error_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    activity_names: dict[int, str],
) -> None:
    """
    Affiche l'analyse d'erreurs de manière lisible.
    """
    analysis = analyze_errors(y_true, y_pred, activity_names)

    print(f"Total erreurs : {analysis['n_errors']} / {len(y_true)} "
          f"({100 * analysis['error_rate']:.2f} %)\n")

    print("Top confusions :")
    print(f"  {'Vraie classe':20s} → {'Prédiction':20s} | {'Count':>6s} | {'%':>6s}")
    print("  " + "-" * 60)
    for c in analysis["top_confusions"]:
        print(f"  {c['true']:20s} → {c['pred']:20s} | {c['count']:6d} | {c['pct']:6.2f}")

    print("\nTaux d'erreur par classe :")
    for name, rate in analysis["per_class_error"].items():
        print(f"  {name:20s} : {100 * rate:.2f} %")


# --------------------------------------------------------------------------- #
# 3. Analyse ciblée SITTING vs STANDING
# --------------------------------------------------------------------------- #
def analyze_sitting_standing(
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    feature_names: list[str],
    activity_names: dict[int, str],
) -> None:
    """
    Confirme/infirme la confusion SITTING ↔ STANDING.

    On extrait les observations SITTING et STANDING du test, et on
    regarde combien sont correctement classées. On analyse aussi
    quelques exemples de features discriminant mal ces deux classes
    (notamment les features de gravité qui capturent l'orientation du
    téléphone).
    """
    # Trouver les IDs des classes
    id_sitting = next(k for k, v in activity_names.items() if v == "SITTING")
    id_standing = next(k for k, v in activity_names.items() if v == "STANDING")

    mask = np.isin(y_test, [id_sitting, id_standing])
    y_true_ss = y_test[mask]
    y_pred_ss = y_pred[mask]

    n_total = mask.sum()
    n_correct = (y_true_ss == y_pred_ss).sum()
    accuracy_ss = n_correct / n_total

    print(f"=== Analyse SITTING / STANDING ===")
    print(f"Observations : {n_total}")
    print(f"Correctement classées : {n_correct} ({100 * accuracy_ss:.2f} %)")
    print(f"Erreurs : {n_total - n_correct} ({100 * (1 - accuracy_ss):.2f} %)\n")

    # Matrice de confusion 2x2
    cm_ss = confusion_matrix(y_true_ss, y_pred_ss, labels=[id_sitting, id_standing])
    print(f"Matrice de confusion (SITTING / STANDING) :")
    print(f"                  prédit SITTING  prédit STANDING")
    print(f"  vrai SITTING  : {cm_ss[0, 0]:14d} {cm_ss[0, 1]:16d}")
    print(f"  vrai STANDING : {cm_ss[1, 0]:14d} {cm_ss[1, 1]:16d}")

    # Exemples de features d'orientation (gravité)
    print(f"\n=== Features d'orientation (gravité) : médianes par classe ===")
    gravity_features = [f for f in feature_names if "gravity" in f.lower()][:6]

    for feat in gravity_features:
        idx = feature_names.index(feat)
        vals_sitting = X_test[mask & (y_test == id_sitting), idx]
        vals_standing = X_test[mask & (y_test == id_standing), idx]
        print(f"  {feat:30s} : "
              f"SITTING {np.median(vals_sitting):+.3f}  |  "
              f"STANDING {np.median(vals_standing):+.3f}")