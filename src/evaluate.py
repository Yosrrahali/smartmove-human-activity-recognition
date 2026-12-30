"""
evaluate.py
-----------
Évaluation finale d'un pipeline SmartMove sur le jeu de test officiel.

Ce module est utilisé UNE SEULE FOIS dans le projet : à l'étape 5
(évaluation finale). Il ne doit JAMAIS être appelé pendant le tuning
ni pendant la sélection de modèle, au risque de consommer le test.

Fonctions exposées :
    - compute_metrics(pipeline, X, y, activity_names) -> dict
    - plot_confusion_matrix(y_true, y_pred, activity_names, title, normalize)
    - predict_timed(pipeline, X, n_repeats=5) -> (y_pred, mean_time)
    - print_classification_report(y_true, y_pred, activity_names)
"""

from __future__ import annotations

import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.preprocessing import validate_input


# --------------------------------------------------------------------------- #
# 1. Prédiction avec mesure de temps
# --------------------------------------------------------------------------- #
def predict_timed(
    pipeline,
    X: np.ndarray,
    n_repeats: int = 5,
) -> tuple[np.ndarray, float]:
    """
    Prédit sur X et mesure le temps d'inférence moyen sur n_repeats.

    Le premier passage sert de warm-up (cache CPU, chargement des libs)
    et n'est PAS inclus dans la mesure. n_repeats passages supplémentaires
    sont mesurés et moyennés.

    Paramètres
    ----------
    pipeline : objet Pipeline scikit-learn déjà entraîné.
    X : np.ndarray (n_samples, 561). Accepte aussi un (561,) qui est
        automatiquement converti en (1, 561).
    n_repeats : nombre de passages pour la mesure de temps.

    Retour
    ------
    y_pred : np.ndarray (n_samples,)
    mean_time : float — temps moyen d'inférence en secondes.
    """
    # --- Conversion défensive pour accepter un vecteur 1D ---
    # Utile pour l'app Streamlit qui prédit parfois sur 1 seul échantillon.
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, -1)

    validate_input(X_arr)

    # Premier passage : warm-up + récupération des prédictions.
    # Tous les passages produisent le même résultat (prédiction déterministe),
    # donc inutile de les stocker.
    y_pred = pipeline.predict(X_arr)

    # Mesure répétée, premier passage exclu.
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        pipeline.predict(X_arr)
        times.append(time.perf_counter() - t0)

    return y_pred, float(np.mean(times))


# --------------------------------------------------------------------------- #
# 2. Calcul des métriques
# --------------------------------------------------------------------------- #
def compute_metrics(
    pipeline,
    X: np.ndarray,
    y: np.ndarray,
    activity_names: dict[int, str],
    n_repeats_timing: int = 5,
) -> dict[str, Any]:
    """
    Calcule toutes les métriques imposées par le PDF pour un pipeline.

    Retour
    ------
    dict avec les clés :
        - accuracy          : float
        - precision_macro   : float
        - recall_macro      : float
        - f1_macro          : float
        - f1_per_class      : dict[int, float]   (par id de classe)
        - inference_time_s  : float
        - confusion         : np.ndarray (6, 6)   matrice brute
        - y_pred            : np.ndarray          (pour analyse d'erreurs)
    """
    validate_input(X)
    if len(X) != len(y):
        raise ValueError(f"X et y n'ont pas la même longueur : {len(X)} vs {len(y)}")

    # --- Prédiction + mesure de temps ---
    y_pred, inf_time = predict_timed(pipeline, X, n_repeats=n_repeats_timing)

    # --- Métriques globales ---
    accuracy = float(accuracy_score(y, y_pred))
    precision_macro = float(precision_score(y, y_pred, average="macro", zero_division=0))
    recall_macro    = float(recall_score(y, y_pred, average="macro", zero_division=0))
    f1_macro        = float(f1_score(y, y_pred, average="macro", zero_division=0))

    # --- F1 par classe ---
    # CRUCIAL : labels=classes. Sans ça, si y_pred ne contient pas toutes
    # les classes (ex. une classe totalement manquée), f1_score retourne
    # un array plus court, et le zip(classes, f1_per_class_arr) associe
    # les mauvais F1 aux mauvaises classes.
    classes = np.unique(y)
    f1_per_class_arr = f1_score(
        y, y_pred, labels=classes, average=None, zero_division=0,
    )
    f1_per_class = {int(c): float(f) for c, f in zip(classes, f1_per_class_arr)}

    # --- Matrice de confusion (brute) ---
    cm = confusion_matrix(y, y_pred, labels=classes)

    return {
        "accuracy":         accuracy,
        "precision_macro":  precision_macro,
        "recall_macro":     recall_macro,
        "f1_macro":         f1_macro,
        "f1_per_class":     f1_per_class,
        "inference_time_s": inf_time,
        "confusion":        cm,
        "y_pred":           y_pred,
    }


# --------------------------------------------------------------------------- #
# 3. Matrice de confusion (visuelle)
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    activity_names: dict[int, str],
    title: str,
    normalize: bool = True,
    ax=None,
):
    """
    Trace une matrice de confusion annotée avec les noms d'activités.

    Paramètres
    ----------
    normalize : bool
        Si True, normalise chaque ligne (proportions par classe réelle).
        Recommandé pour le rapport.
    ax : matplotlib Axes | None
        Axe sur lequel tracer. Si None, crée une nouvelle figure.
    """
    classes = sorted(activity_names.keys())
    labels = [activity_names[c] for c in classes]
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_display = np.divide(
            cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0,
        )
        fmt = ".2f"
        cbar_label = "Proportion (par ligne)"
    else:
        # Cast explicite en int : confusion_matrix retourne int64,
        # mais le cast évite tout piège si un appelant passe un float.
        cm_display = cm.astype(int)
        fmt = "d"
        cbar_label = "Nombre d'observations"

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": cbar_label},
        square=True,
        ax=ax,
    )
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Vraie classe")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    return ax


# --------------------------------------------------------------------------- #
# 4. Rapport de classification lisible
# --------------------------------------------------------------------------- #
def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    activity_names: dict[int, str],
) -> None:
    """
    Affiche un classification_report scikit-learn avec les noms d'activités
    au lieu des IDs numériques.
    """
    classes = sorted(activity_names.keys())
    labels = [activity_names[c] for c in classes]
    print(classification_report(
        y_true, y_pred,
        labels=classes,
        target_names=labels,
        digits=4,
        zero_division=0,
    ))
    