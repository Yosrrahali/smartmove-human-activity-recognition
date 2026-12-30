"""
preprocessing.py
----------------
Construction des pipelines scikit-learn et du protocole de validation croisée
pour le projet SmartMove (UCI HAR).

Ce module NE FAIT AUCUN CHARGEMENT DE DONNÉES. Il suppose que X, y et
groups sont déjà chargés via `src.data_loader.load_raw_data`.

Il regroupe deux responsabilités complémentaires :

1. Fabriquer des pipelines `StandardScaler + classifieur` pour chaque modèle,
   garantissant l'absence de data-leakage (le scaler est fit uniquement
   sur le train du pli, jamais sur la validation ni sur le test).

2. Fournir un protocole de validation croisée respectant l'identité des
   participants (`GroupKFold` sur `subjects_train`), conformément à la
   section 5.2 du cahier des charges.

Usage :
    from src.preprocessing import make_logreg_pipeline, evaluate_cv
    result = evaluate_cv(make_logreg_pipeline(), X_train, y_train, subjects_train)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# --------------------------------------------------------------------------- #
# Constantes
# --------------------------------------------------------------------------- #
# Nombre de features du jeu UCI HAR (rappel du contrat de data_loader.py).
N_FEATURES = 561

# Nombre de classes (rappel du contrat).
N_CLASSES = 6

# Graine globale pour tout ce qui dépend de l'aléatoire
# (RandomForest, SVC, éventuels shuffles).
RANDOM_STATE = 42


# --------------------------------------------------------------------------- #
# 1. Validation d'entrée
# --------------------------------------------------------------------------- #
def validate_input(X: np.ndarray) -> None:
    """
    Vérifie que X est compatible avec un pipeline SmartMove.

    Cette fonction sera réutilisée plus tard dans `app.py` pour valider
    un CSV uploadé par l'utilisateur. Elle échoue *tôt* avec un message
    explicite plutôt que de laisser scikit-learn planter au milieu d'un fit.

    Vérifications :
      - X est convertible en np.ndarray numérique.
      - X a exactement 561 colonnes (features UCI HAR).
      - X ne contient pas de NaN.

    Lève une ValueError avec un message lisible en cas d'écart.
    """
    # --- Conversion défensive en np.ndarray ---
    # On accepte np.ndarray, pd.DataFrame (converti via .to_numpy()),
    # ou listes de listes. Le cast en float64 garantit que tous les
    # pipelines reçoivent le même dtype.
    try:
        X_arr = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"X n'est pas convertible en tableau numérique : {exc}"
        ) from exc

    # --- Forme ---
    if X_arr.ndim != 2:
        raise ValueError(
            f"X doit être 2D (n_observations, n_features), obtenu ndim={X_arr.ndim}"
        )
    n_samples, n_cols = X_arr.shape
    if n_cols != N_FEATURES:
        raise ValueError(
            f"X doit avoir {N_FEATURES} colonnes, obtenu {n_cols} "
            f"({n_samples} observations)."
        )

    # --- Absence de NaN ---
    if np.isnan(X_arr).any():
        raise ValueError(
            "X contient des valeurs manquantes (NaN). Nettoyage requis avant inférence."
        )


# --------------------------------------------------------------------------- #
# 2. Fabriques de pipelines
# --------------------------------------------------------------------------- #
# Chaque fonction retourne un objet `Pipeline` FRAIS (nouvel objet, pas
# partagé entre appels) pour éviter tout état résiduel lors de la recherche
# d'hyperparamètres ou de la CV.
#
# Rappel anti-leakage : le StandardScaler est *à l'intérieur* du Pipeline.
# Quand scikit-learn fait `pipeline.fit(X_pl_train, y_pl_train)` sur un pli
# de validation croisée, il fit d'abord le scaler sur X_pl_train uniquement,
# puis transforme X_pl_val. Le scaler ne voit jamais X_pl_val.
# --------------------------------------------------------------------------- #

def make_knn_pipeline(n_neighbors: int = 5, standardize: bool = True) -> Pipeline:
    """
    Pipeline KNN : StandardScaler + KNeighborsClassifier.

    En théorie, la standardisation est recommandée pour KNN : la distance
    euclidienne est dominée par les features à grande variance.
    En pratique sur UCI HAR, les features sont déjà normalisées entre -1 et 1 ;
    la comparaison faite dans 02_baseline.ipynb montre que la standardisation
    DÉGRADE légèrement KNN (F1 CV 0.8625 avec, 0.8830 sans). Le pipeline
    standardisé reste le défaut car les modèles sauvegardés ont été réglés ainsi.

    Paramètres
    ----------
    n_neighbors : nombre de voisins (hyperparamètre réglé dans 03_tuning).
    standardize : True (défaut) ajoute un StandardScaler avant KNN.
                  False permet de mesurer l'effet de la standardisation
                  (comparaison faite dans 02_baseline.ipynb, énoncé §5.3.1).
    """
    steps = []
    if standardize:
        steps.append(("scaler", StandardScaler()))   # centre et réduit chaque feature
    steps.append(("clf", KNeighborsClassifier(n_neighbors=n_neighbors)))
    return Pipeline(steps)


def make_logreg_pipeline(C: float = 1.0, max_iter: int = 1000) -> Pipeline:
    """
    Pipeline Régression logistique : StandardScaler + LogisticRegression.

    La standardisation est FORTEMENT RECOMMANDÉE :
    - accélère la convergence de l'optimiseur (LBFGS),
    - rend la régularisation L2 équitable entre features (une feature à
      grande échelle serait moins pénalisée qu'une feature à petite échelle
      à coefficient égal).

    Paramètres
    ----------
    C : inverse de la force de régularisation L2 (petit C = forte régularisation).
    max_iter : nombre max d'itérations de l'optimiseur (1000 pour éviter
               les warnings de non-convergence sur 561 features).
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=C,
            max_iter=max_iter,
            random_state=RANDOM_STATE,
            # multi_class='auto' est le défaut moderne de scikit-learn ;
            # inutile de le préciser explicitement.
        )),
    ])


def make_rf_pipeline(
    n_estimators: int = 100,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
) -> Pipeline:
    """
    Pipeline Random Forest : RandomForestClassifier (SANS StandardScaler).

    La standardisation est INUTILE pour Random Forest :
    - les arbres de décision ne comparent que des seuils sur une seule
      feature à la fois (invariant à l'échelle),
    - la standardisation détruirait même l'interprétabilité physique des
      seuils (ex : "tBodyAcc-std()-X > 0.8" deviendrait "-1.2 sigma").

    Le pipeline ne contient donc qu'un seul élément. On garde la structure
    `Pipeline` par cohérence avec les autres modèles : la signature est
    identique, seul le contenu diffère.

    Paramètres
    ----------
    n_estimators : nombre d'arbres (hyperparamètre à tuner semaine 4).
    max_depth : profondeur max (None = arbres non limités, overfit possible).
    min_samples_leaf : nombre minimal d'observations par feuille.
    """
    return Pipeline([
        ("clf", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=RANDOM_STATE,
            n_jobs=-1,  # parallélise sur tous les cœurs disponibles
        )),
    ])


def make_svm_pipeline(
    kernel: str = "rbf",
    C: float = 1.0,
    gamma: str | float = "scale",
) -> Pipeline:
    """
    Pipeline SVM : StandardScaler + SVC.

    La standardisation est OBLIGATOIRE pour SVM :
    - noyau RBF : K(x, x') = exp(-gamma ||x - x'||²) — une feature à grande
      échelle écrase les autres dans la distance,
    - noyau linéaire : le paramètre C est interprété en marge par rapport
      à l'échelle des features.

    Paramètres
    ----------
    kernel : 'linear' ou 'rbf' (les deux sont imposés par le PDF, semaine 3).
    C : paramètre de régularisation (marge dure vs molle).
    gamma : largeur du noyau RBF. 'scale' = 1 / (n_features * X.var()),
            valeur par défaut robuste recommandée par scikit-learn.
            Ignoré pour kernel='linear'.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(
            kernel=kernel,
            C=C,
            gamma=gamma,
            random_state=RANDOM_STATE,
            # probability=False par défaut : plus rapide et plus fiable.
            # Si on veut des probabilités (Streamlit semaine 8), il faudra
            # probability=True + calibration (mention dans le rapport).
        )),
    ])


# --------------------------------------------------------------------------- #
# 3. Protocole de validation croisée
# --------------------------------------------------------------------------- #
def make_cv(groups: np.ndarray, n_splits: int = 5) -> GroupKFold:
    """
    Crée un GroupKFold et vérifie sa validité sur les groupes fournis.

    GroupKFold garantit qu'un même sujet n'apparaît jamais à la fois dans
    le train et dans la validation d'un pli. C'est la traduction
    opérationnelle de la règle « préserver l'identité des participants »
    (PDF section 5.2).

    Échoue tôt si :
      - groups ne fait pas la bonne longueur,
      - il y a moins de n_splits groupes distincts (GroupKFold ne peut pas
        construire n_splits plis à partir de moins de n_splits groupes).

    Paramètres
    ----------
    groups : np.ndarray d'IDs de sujets, de même longueur que X et y.
    n_splits : nombre de plis (5 par défaut).
    """
    groups_arr = np.asarray(groups)

    if groups_arr.ndim != 1:
        raise ValueError(
            f"groups doit être 1D, obtenu ndim={groups_arr.ndim}"
        )

    n_groups = len(np.unique(groups_arr))
    if n_groups < n_splits:
        raise ValueError(
            f"GroupKFold({n_splits}) impossible : seulement {n_groups} groupes "
            f"distincts fournis."
        )

    return GroupKFold(n_splits=n_splits)


def evaluate_cv(
    pipeline: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    scoring: str = "f1_macro",
) -> dict[str, Any]:
    """
    Évalue un pipeline par validation croisée respectant les participants.

    Renvoie un dictionnaire synthétique contenant :
      - f1_macro_mean / f1_macro_std : performance de validation (les plus importants),
      - f1_macro_train_mean / f1_macro_train_std : performance d'entraînement
        (utile pour détecter l'overfit),
      - fit_time_mean / score_time_mean : coût de calcul,
      - fold_scores : liste des scores de validation par pli (utile pour
        vérifier la variance inter-plis).

    Cette fonction NE TOUCHE PAS au test officiel. Elle n'accepte que
    X_train, y_train, subjects_train. Le test sera évalué à la semaine 5.

    Paramètres
    ----------
    pipeline : objet Pipeline scikit-learn (sortie de make_*_pipeline).
    X : features d'entraînement, shape (N, 561).
    y : étiquettes d'entraînement, shape (N,), valeurs 1..6.
    groups : IDs de sujets, shape (N,).
    n_splits : nombre de plis GroupKFold.
    scoring : métrique de référence (F1 macro imposé par le PDF).
    """
    # --- Validation d'entrée ---
    validate_input(X)
    if len(X) != len(y):
        raise ValueError(f"X et y n'ont pas la même longueur : {len(X)} vs {len(y)}")
    if len(X) != len(groups):
        raise ValueError(
            f"X et groups n'ont pas la même longueur : {len(X)} vs {len(groups)}"
        )

    # --- Construction du CV GroupKFold ---
    cv = make_cv(groups, n_splits=n_splits)

    # --- Appel à cross_validate de scikit-learn ---
    # `cross_validate` re-fit le pipeline à chaque pli : le scaler est
    # recalculé sur X_train du pli, jamais sur X_val. C'est ce qui empêche
    # le leakage. Ne JAMAIS remplacer par un scaler fit sur tout X avant
    # cross_validate — c'est le piège n°1 de ce projet.
    scores = cross_validate(
        pipeline,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,        # parallélise les plis (5 plis en parallèle)
        error_score="raise",  # échoue bruyamment plutôt que de renvoyer NaN
    )

    # --- Synthèse sous forme de dict lisible ---
    return {
        "f1_macro_mean": float(np.mean(scores["test_score"])),
        "f1_macro_std":  float(np.std(scores["test_score"])),
        "f1_macro_train_mean": float(np.mean(scores["train_score"])),
        "f1_macro_train_std":  float(np.std(scores["train_score"])),
        "fit_time_mean":   float(np.mean(scores["fit_time"])),
        "score_time_mean": float(np.mean(scores["score_time"])),
        "fold_scores":     [float(s) for s in scores["test_score"]],
    }