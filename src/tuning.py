"""
tuning.py
---------
Recherche d'hyperparamètres pour les pipelines SmartMove.

Ce module fournit une fonction unique `tune_model()` qui encapsule
GridSearchCV et RandomizedSearchCV avec :
  - un protocole GroupKFold sur les participants (anti-fuite),
  - une métrique de sélection F1 macro (imposée par le PDF, section 5.4),
  - un refit final sur tout X_train pour produire `best_estimator_`.

Il NE TOUCHE PAS au jeu de test. La recherche entière se fait sur
X_train, y_train, subjects_train. Le test sera évalué une seule fois,
à la semaine 5.

Usage :
    from src.tuning import tune_model
    best_pipe, info = tune_model(
        make_svm_pipeline, {"clf__C": [0.1, 1, 10], "clf__gamma": [0.001, 0.01]},
        X_train, y_train, subjects_train, method="grid",
    )
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.preprocessing import make_cv, validate_input


# --------------------------------------------------------------------------- #
# Fonction principale
# --------------------------------------------------------------------------- #
def tune_model(
    pipeline_factory: Callable[..., Pipeline],
    param_space: dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    method: str = "grid",
    n_iter: int = 30,
    n_splits: int = 5,
    scoring: str = "f1_macro",
    n_jobs: int = -1,
    verbose: int = 1,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """
    Cherche les meilleurs hyperparamètres pour un pipeline donné.

    Paramètres
    ----------
    pipeline_factory : Callable[..., Pipeline]
        Une fonction qui retourne un pipeline FRAIS, par exemple
        `make_svm_pipeline` (de src.preprocessing). On lui passe les
        hyperparamètres à tester via la grille.

        ⚠️ On passe une FACTORY (fonction) et non un pipeline déjà instancié,
        pour garantir qu'on reconstruit un pipeline neuf à chaque fit.
        C'est critique pour RandomizedSearchCV qui clone l'estimateur
        à chaque essai.

    param_space : dict[str, Any]
        Grille ou distributions d'hyperparamètres. **Les clés doivent
        être préfixées** par le nom de l'étape dans le pipeline
        (ex : `"clf__C"`, `"clf__gamma"`).

        Exemple pour GridSearchCV :
            {"clf__C": [0.1, 1, 10]}
        Exemple pour RandomizedSearchCV :
            {"clf__C": loguniform(1e-2, 1e2)}

    X, y : np.ndarray
        Données d'ENTRAÎNEMENT uniquement (jamais le test).
    groups : np.ndarray
        IDs de sujets, même longueur que X et y.
    method : str
        "grid" pour GridSearchCV, "random" pour RandomizedSearchCV.
    n_iter : int
        Nombre d'essais pour RandomizedSearchCV (ignoré pour Grid).
        Recommandation : 20 à 30. Au-delà, le gain est marginal
        et le coût explose.
    n_splits : int
        Nombre de plis GroupKFold.
    scoring : str
        Métrique de sélection (F1 macro imposé).
    n_jobs : int
        -1 = tous les cœurs. Sur Windows + OneDrive, -1 peut parfois
        poser des problèmes de fork → mettre 1 ou 4 en cas d'erreur.
    verbose : int
        0 = silencieux, 1 = progression, 2 = très détaillé.
    random_state : int
        Graine pour RandomizedSearchCV (ignorée pour Grid).

    Retour
    ------
    best_pipeline : Pipeline
        Le meilleur pipeline, **refit sur tout X_train**, prêt à être
        sauvegardé via joblib ou évalué sur le test (semaine 5).

    info : dict[str, Any]
        Dictionnaire de synthèse :
          - best_params     : dict des meilleurs hyperparamètres
          - best_score_cv   : meilleur F1 macro CV (moyenne des plis)
          - best_score_std  : écart-type inter-plis du meilleur score
          - n_candidates    : nombre total de combinaisons testées
          - n_fits          : nombre total de fits (candidates × plis)
          - method          : "grid" ou "random"
          - fit_time_total  : temps total en secondes
    """
    # --- Validation d'entrée ---
    validate_input(X)
    if len(X) != len(y):
        raise ValueError(f"X et y n'ont pas la même longueur : {len(X)} vs {len(y)}")
    if len(X) != len(groups):
        raise ValueError(
            f"X et groups n'ont pas la même longueur : {len(X)} vs {len(groups)}"
        )
    if method not in ("grid", "random"):
        raise ValueError(f"method doit être 'grid' ou 'random', obtenu {method!r}")

    # --- Construction du CV GroupKFold ---
    # make_cv vérifie qu'il y a assez de groupes pour n_splits plis.
    cv = make_cv(groups, n_splits=n_splits)

    # --- Estimation du nombre de combinaisons pour info ---
    # Pour Grid : produit cartésien des listes.
    # Pour Random : n_iter (mais seulement s'il y a plus de valeurs
    # possibles que n_iter, sinon RandomizedSearchCV se rabat sur tout).
    if method == "grid":
        n_candidates = int(np.prod([len(v) for v in param_space.values()]))
    else:
        n_candidates = n_iter

    # --- Instanciation du pipeline "vide" ---
    # On appelle la factory sans argument : elle retourne un pipeline
    # avec les hyperparamètres par défaut, qui sera cloné par
    # GridSearchCV/RandomizedSearchCV à chaque essai.
    # Le pipeline de base n'est JAMAIS entraîné directement :
    # il sert uniquement de "template".
    base_pipeline = pipeline_factory()

    # --- Lancement de la recherche ---
    # Point crucial anti-leakage : on passe le PIPELINE ENTIER
    # (scaler + classifieur) au search. scikit-learn re-fit le scaler
    # à chaque pli et chaque essai. Si on passait seulement le
    # classifieur, le scaler aurait été fit sur tout X_train AVANT
    # la CV → leakage.
    import time
    t_start = time.perf_counter()

    if method == "grid":
        search = GridSearchCV(
            estimator=base_pipeline,
            param_grid=param_space,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=verbose,
            refit=True,           # refit sur tout X_train à la fin
            return_train_score=True,  # utile pour détecter l'overfit
            error_score="raise",  # échoue bruyamment plutôt que NaN
        )
    else:  # method == "random"
        search = RandomizedSearchCV(
            estimator=base_pipeline,
            param_distributions=param_space,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=verbose,
            refit=True,
            return_train_score=True,
            error_score="raise",
            random_state=random_state,  # reproductibilité du tirage aléatoire
        )

    # --- Fit sur le train ---
    # On passe groups=groups pour que GroupKFold sache quels
    # échantillons appartiennent à quel sujet.
    search.fit(X, y, groups=groups)

    t_end = time.perf_counter()

    # --- Extraction du meilleur score et de son écart-type ---
    # search.best_index_ donne la position du meilleur candidat dans
    # cv_results_. On l'utilise pour récupérer l'écart-type de CE
    # candidat (pas l'écart-type global de tous les candidats).
    best_idx = search.best_index_
    best_score_std = float(search.cv_results_["std_test_score"][best_idx])

    # --- Résumé ---
    info = {
        "best_params":    dict(search.best_params_),
        "best_score_cv":  float(search.best_score_),
        "best_score_std": best_score_std,
        "n_candidates":   int(n_candidates),
        "n_fits":         int(n_candidates * n_splits),
        "method":         method,
        "fit_time_total": float(t_end - t_start),
    }

    # --- Retour ---
    # best_estimator_ est le pipeline refit sur TOUT X_train avec
    # les meilleurs params. C'est lui qu'on sauvegardera via joblib
    # (semaine 5) et qu'on utilisera dans Streamlit (semaine 8).
    return search.best_estimator_, info