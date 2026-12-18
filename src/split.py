"""
Séparation Train / Validation / Test PAR PATIENTE 

Toutes les images d'une patiente vont dans un seul ensemble.
Une patiente peut avoir deux seins de classes différentes : une stratification
classique (image par image) ne fonctionne donc pas. On procède ainsi :
  1. On mélange les 36 patientes au hasard (graine fixe -> reproductible).
  2. 5 patientes en test, 5 en validation, 26 en entraînement.
  3. On rejette la répartition si une classe manque dans un ensemble.
  4. On répète 5000 fois et on garde la répartition dont les proportions
     de classes sont les plus proches de celles du dataset complet.
Le choix n'utilise que les étiquettes, jamais un modèle : pas de fuite.

Lancer depuis la racine du projet :
    python -m src.split
"""
import numpy as np
import pandas as pd

from src.config import CLASSES, INVENTORY_CSV, SEED, SPLITS_DIR

N_TEST = 5        # patientes en test (environ 15 %)
N_VAL = 5         # patientes en validation (environ 15 %)
N_TRIALS = 5000   # nombre de répartitions essayées


def class_proportions(images):
    """Part de chaque classe dans un ensemble d'images (4 valeurs)."""
    counts = images["label"].value_counts().reindex(CLASSES, fill_value=0)
    return counts.to_numpy() / len(images)


def find_best_split(inventory):
    """Cherche la répartition patiente -> ensemble la plus équilibrée."""
    patients = np.array(sorted(inventory["patient_id"].unique()))
    target = class_proportions(inventory)
    rng = np.random.default_rng(SEED)

    best_split, best_score = None, np.inf
    for _ in range(N_TRIALS):
        shuffled = rng.permutation(patients)
        split = {p: "test" for p in shuffled[:N_TEST]}
        split.update({p: "val" for p in shuffled[N_TEST:N_TEST + N_VAL]})
        split.update({p: "train" for p in shuffled[N_TEST + N_VAL:]})
        sets = inventory["patient_id"].map(split)

        score = 0
        for name in ["train", "val", "test"]:
            images = inventory[sets == name]
            if images["label"].nunique() < len(CLASSES):   # une classe manque
                score = np.inf
                break
            score += np.abs(class_proportions(images) - target).sum()

        if score < best_score:
            best_split, best_score = split, score

    print(f"Écart de proportions de la meilleure répartition : {best_score:.3f}")
    return best_split


def check_no_leakage(inventory):
    """Arrête le programme si une patiente ou un sein est dans deux ensembles."""
    assert inventory["split"].notna().all(), "Des images n'ont pas d'ensemble"
    assert (inventory.groupby("patient_id")["split"].nunique() == 1).all(), "FUITE : patiente dans 2 ensembles"
    assert (inventory.groupby("breast_id")["split"].nunique() == 1).all(), "FUITE : sein dans 2 ensembles"
    print("Contrôle anti-fuite : OK (chaque patiente est dans un seul ensemble)")


if __name__ == "__main__":
    inventory = pd.read_csv(INVENTORY_CSV)
    split = find_best_split(inventory)
    inventory["split"] = inventory["patient_id"].map(split)
    check_no_leakage(inventory)

    # On enregistre seulement la liste des patientes (36 lignes)
    SPLITS_DIR.mkdir(exist_ok=True)
    patients = pd.Series(split, name="split").rename_axis("patient_id").sort_index()
    patients.to_csv(SPLITS_DIR / "split_patients.csv")

    print("\nPatientes par ensemble :")
    for name in ["train", "val", "test"]:
        print(f"  {name:5s} : {sorted(patients[patients == name].index)}")

    print("\nImages par classe et par ensemble :")
    print(pd.crosstab(inventory["label"], inventory["split"])[["train", "val", "test"]])
    print("\nSeins par classe et par ensemble :")
    breasts = inventory.drop_duplicates("breast_id")
    print(pd.crosstab(breasts["label"], breasts["split"])[["train", "val", "test"]])
    print(f"\nEnregistré : {SPLITS_DIR / 'split_patients.csv'}")