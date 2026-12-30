"""
data_loader.py
--------------
Chargement et validation du jeu de données UCI HAR (Human Activity Recognition).

Ce module est volontairement *pur* : il lit les fichiers bruts et retourne
les données sous forme de dictionnaire nommé. Aucune transformation
statistique (standardisation, sélection de features, etc.) n'est effectuée ici.
Ces transformations appartiennent à preprocessing.py et doivent être
ajustées uniquement sur l'ensemble d'entraînement (règle anti-data-leakage).

Usage :
    python -m src.data_loader
    # ou
    from src.data_loader import load_raw_data
    data = load_raw_data("data/raw/UCI HAR Dataset")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Constantes de validation (issues de la fiche officielle UCI HAR)
# --------------------------------------------------------------------------- #
N_TRAIN = 7352
N_TEST = 2947
N_FEATURES = 561
N_CLASSES = 6
N_SUBJECTS = 30

# Noms des fichiers relatifs à la racine du dataset
F_TRAIN_X = "train/X_train.txt"
F_TRAIN_Y = "train/y_train.txt"
F_TRAIN_S = "train/subject_train.txt"

F_TEST_X = "test/X_test.txt"
F_TEST_Y = "test/y_test.txt"
F_TEST_S = "test/subject_test.txt"

F_FEATURES = "features.txt"
F_ACTIVITIES = "activity_labels.txt"


# --------------------------------------------------------------------------- #
# Fonctions privées de lecture bas niveau
# --------------------------------------------------------------------------- #
def _read_matrix(path: Path) -> np.ndarray:
    """
    Lit un fichier texte UCI au format 'valeurs séparées par des espaces'.

    UCI HAR n'utilise PAS de virgule : les colonnes sont séparées par un ou
    plusieurs espaces. D'où `sep=r'\\s+'`. Il n'y a pas de ligne d'en-tête,
    d'où `header=None`.

    Retourne un np.ndarray de forme (N, D) en float64.
    """
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    return df.to_numpy(dtype=np.float64)


def _read_features(path: Path) -> list[str]:
    """
    Lit features.txt et retourne la liste des 561 noms de features.

    Format du fichier (2 colonnes, pas d'en-tête) :
        1 tBodyAcc-mean()-X
        2 tBodyAcc-mean()-Y
        ...
        561 angle(Z,gravityMean)

    On ignore l'index (colonne 0) et on garde le nom (colonne 1).
    """
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    # df.shape == (561, 2). On garde la 2e colonne.
    names = df.iloc[:, 1].astype(str).tolist()
    return names


def _read_activity_labels(path: Path) -> dict[int, str]:
    """
    Lit activity_labels.txt et retourne {id: nom}.

    Contenu :
        1 WALKING
        2 WALKING_UPSTAIRS
        3 WALKING_DOWNSTAIRS
        4 SITTING
        5 STANDING
        6 LAYING
    """
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    # df.shape == (6, 2)
    mapping = {int(row[0]): str(row[1]) for row in df.itertuples(index=False, name=None)}
    return mapping


# --------------------------------------------------------------------------- #
# Fonction publique principale
# --------------------------------------------------------------------------- #
def load_raw_data(dataset_root: str | Path) -> dict[str, Any]:
    """
    Charge l'intégralité du jeu de données UCI HAR.

    Paramètre
    ---------
    dataset_root : str | Path
        Chemin vers le dossier contenant les fichiers UCI HAR
        (c'est-à-dire le dossier 'UCI HAR Dataset' décompressé).

    Retour
    ------
    dict avec les clés :
        'X_train'         : np.ndarray (7352, 561)
        'y_train'         : np.ndarray (7352,)   valeurs entières 1..6
        'X_test'          : np.ndarray (2947, 561)
        'y_test'          : np.ndarray (2947,)
        'subjects_train'  : np.ndarray (7352,)   IDs 1..30
        'subjects_test'   : np.ndarray (2947,)
        'feature_names'   : list[str] de longueur 561
        'activity_names'  : dict {1: 'WALKING', ..., 6: 'LAYING'}
    """
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Racine du dataset introuvable : {root}")

    # --- Matrices de features ---
    X_train = _read_matrix(root / F_TRAIN_X)
    X_test = _read_matrix(root / F_TEST_X)

    # --- Étiquettes (1D) ---
    # y_train.txt et y_test.txt ont une seule colonne : on aplatit avec ravel().
    y_train = _read_matrix(root / F_TRAIN_Y).ravel().astype(int)
    y_test = _read_matrix(root / F_TEST_Y).ravel().astype(int)

    # --- IDs des sujets (1D) ---
    subjects_train = _read_matrix(root / F_TRAIN_S).ravel().astype(int)
    subjects_test = _read_matrix(root / F_TEST_S).ravel().astype(int)

    # --- Métadonnées ---
    feature_names = _read_features(root / F_FEATURES)
    activity_names = _read_activity_labels(root / F_ACTIVITIES)

    data = {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "subjects_train": subjects_train,
        "subjects_test": subjects_test,
        "feature_names": feature_names,
        "activity_names": activity_names,
    }

    # Validation immédiate : on échoue tôt si quelque chose ne colle pas.
    validate_shapes(data)
    return data


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_shapes(data: dict[str, Any]) -> None:
    """
    Vérifie que les dimensions et les contenus sont conformes aux attentes
    officielles du jeu de données UCI HAR. Lève une ValueError explicite
    en cas d'écart.

    Ce garde-fou permet d'échouer *tôt* (dès le chargement) plutôt que de
    découvrir un bug après plusieurs minutes d'entraînement.
    """
    checks = []

    # --- Dimensions ---
    checks.append(("X_train shape", data["X_train"].shape, (N_TRAIN, N_FEATURES)))
    checks.append(("X_test shape",  data["X_test"].shape,  (N_TEST,  N_FEATURES)))
    checks.append(("y_train shape", data["y_train"].shape, (N_TRAIN,)))
    checks.append(("y_test shape",  data["y_test"].shape,  (N_TEST,)))
    checks.append(("subjects_train shape", data["subjects_train"].shape, (N_TRAIN,)))
    checks.append(("subjects_test shape",  data["subjects_test"].shape,  (N_TEST,)))

    for name, got, expected in checks:
        if got != expected:
            raise ValueError(f"{name} : attendu {expected}, obtenu {got}")

    # --- Nombre de features ---
    if len(data["feature_names"]) != N_FEATURES:
        raise ValueError(
            f"feature_names : attendu {N_FEATURES}, obtenu {len(data['feature_names'])}"
        )

    # --- Nombre de classes et d'activités ---
    n_unique_y = len(np.unique(np.concatenate([data["y_train"], data["y_test"]])))
    if n_unique_y != N_CLASSES:
        raise ValueError(f"Nombre de classes attendu {N_CLASSES}, obtenu {n_unique_y}")
    if len(data["activity_names"]) != N_CLASSES:
        raise ValueError(
            f"activity_names : attendu {N_CLASSES}, obtenu {len(data['activity_names'])}"
        )

    # --- Plage des sujets ---
    all_subjects = np.concatenate([data["subjects_train"], data["subjects_test"]])
    if all_subjects.min() != 1 or all_subjects.max() != N_SUBJECTS:
        raise ValueError(
            f"IDs sujets attendus dans [1, {N_SUBJECTS}], "
            f"obtenu [{all_subjects.min()}, {all_subjects.max()}]"
        )

    # --- Absence de NaN dans les features ---
    if np.isnan(data["X_train"]).any() or np.isnan(data["X_test"]).any():
        raise ValueError("Des NaN ont été détectés dans X_train ou X_test.")

    # --- Types numériques des features ---
    for key in ("X_train", "X_test"):
        if not np.issubdtype(data[key].dtype, np.number):
            raise ValueError(f"{key} : dtype non numérique ({data[key].dtype})")

    # --- Types entiers des labels et des sujets ---
    for key in ("y_train", "y_test", "subjects_train", "subjects_test"):
        if not np.issubdtype(data[key].dtype, np.integer):
            raise ValueError(f"{key} : dtype attendu entier, obtenu {data[key].dtype}")


# --------------------------------------------------------------------------- #
# Bloc d'exécution autonome : python -m src.data_loader
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # Chemin robuste : calculé depuis l'emplacement de CE fichier,
    # indépendant du répertoire courant.
    #   __file__              -> .../smartmove/src/data_loader.py
    #   .resolve()            -> chemin absolu
    #   .parent               -> .../smartmove/src/
    #   .parent.parent        -> .../smartmove/
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "UCI HAR Dataset"

    print(f"Chargement depuis : {DATASET_ROOT.resolve()}")
    data = load_raw_data(DATASET_ROOT)

    print("\n=== Dimensions ===")
    print(f"X_train : {data['X_train'].shape}  (attendu ({N_TRAIN}, {N_FEATURES}))")
    print(f"X_test  : {data['X_test'].shape}  (attendu ({N_TEST},  {N_FEATURES}))")
    print(f"y_train : {data['y_train'].shape}")
    print(f"y_test  : {data['y_test'].shape}")

    print("\n=== Distribution des activités (train) ===")
    unique, counts = np.unique(data["y_train"], return_counts=True)
    for uid, cnt in zip(unique, counts):
        name = data["activity_names"][uid]
        pct = 100 * cnt / len(data["y_train"])
        print(f"  {uid} {name:20s} : {cnt:5d} ({pct:5.2f} %)")

    print("\n=== Distribution des activités (test) ===")
    unique, counts = np.unique(data["y_test"], return_counts=True)
    for uid, cnt in zip(unique, counts):
        name = data["activity_names"][uid]
        pct = 100 * cnt / len(data["y_test"])
        print(f"  {uid} {name:20s} : {cnt:5d} ({pct:5.2f} %)")

    print("\n=== Sujets ===")
    print(f"Nombre de sujets uniques (train) : {len(np.unique(data['subjects_train']))}")
    print(f"Nombre de sujets uniques (test)  : {len(np.unique(data['subjects_test']))}")
    common = set(data['subjects_train']) & set(data['subjects_test'])
    print(f"Sujets communs train/test        : {len(common)}")

    print("\n=== Exemples de features ===")
    for i in [0, 1, 100, 200, 560]:
        print(f"  [{i}] {data['feature_names'][i]}")

    print("\n=== Exemples d'activités ===")
    for k, v in data["activity_names"].items():
        print(f"  {k} -> {v}")

    print("\n Chargement et validation réussis.")