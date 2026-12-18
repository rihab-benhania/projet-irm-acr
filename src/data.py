"""
Création de l'inventaire des images .

L'inventaire est un tableau récapitulatif (les métadonnées) qui décrit 
chaque image du dataset sans contenir les pixels des images.
 Chaque ligne correspond à une image et donne ses informations 
 utiles : patient_id, side, phase, slice, path (le chemin vers l'image), 
label (ACR2–ACR5), width, height, et breast_id


Il permet de vérifier et d'organiser les données avant le prétraitement
et la séparation des patientes en Train, Validation et Test.

Le fichier pourra également servir plus tard à créer le Dataset PyTorch
utilisé pour entraîner les modèles.

Format des noms de fichiers :
ACRk_numéro_Ww_z.jpg

- ACRk   : classe du sein (ACR2, ACR3, ACR4 ou ACR5).
- numéro : identifiant anonymisé de la patiente.
- d / g  : sein droit / sein gauche, lorsqu'ils sont présents.
- Ww     : phase temporelle de l'IRM dynamique (W0 à W7).
- z      : numéro de la coupe.

Pour exécuter ce fichier, se placer à la racine du projet et lancer :
    python -m src.data
"""
import re

import pandas as pd
from PIL import Image

from src.config import CLASSES, INVENTORY_CSV, RAW_DIR

# Exemple : ACR3_10d_W2_15.jpg -> classe=ACR3, numero=10, cote=d, phase=2, coupe=15
FILENAME_PATTERN = re.compile(r"^(ACR[2-5])_(\d+)([dg]?)_W(\d)_(\d+)\.jpg$")


def parse_filename(filename):
    """Découpe un nom de fichier. Renvoie None si le nom ne suit pas la règle."""
    match = FILENAME_PATTERN.match(filename)
    if match is None:
        return None
    acr, number, side, phase, slice_nb = match.groups()
    return {
        "acr_in_name": acr,
        "patient_id": f"P{int(number):03d}",          # ex. 5 -> P005
        "side": {"d": "droit", "g": "gauche"}.get(side, "non précisé"),
        "phase": int(phase),
        "slice": int(slice_nb),
    }


def build_inventory():
    """Parcourt data/raw et crée un tableau avec une ligne par image."""
    rows, rejected = [], []

    for label in CLASSES:
        for path in sorted((RAW_DIR / label).glob("*")):
            info = parse_filename(path.name)
            if info is None:
                rejected.append(path.name)
                continue

            with Image.open(path) as img:
                width, height = img.size

            info.update({
                "path": f"{label}/{path.name}",           # chemin relatif à data/raw
                "label": label,                           # la classe vient du dossier
                "width": width,
                "height": height,
            })
            rows.append(info)

    inventory = pd.DataFrame(rows)

    # Identifiant du sein : classe + numéro + côté (ex. ACR3_P010_droit).
    # Une patiente peut avoir deux seins dans deux classes différentes.
    inventory["breast_id"] = inventory["label"] + "_" + inventory["patient_id"] + "_" + inventory["side"]
    return inventory, rejected


def check_inventory(inventory, rejected):
    """Contrôles simples : le programme s'arrête si une règle n'est pas respectée."""
    assert not rejected, f"Noms de fichiers non reconnus : {rejected[:5]}"
    assert (inventory["acr_in_name"] == inventory["label"]).all(), "Classe du nom différente du dossier"
    # Un sein doit avoir une seule classe
    assert (inventory.groupby("breast_id")["label"].nunique() == 1).all()
    print("Contrôles : OK (tous les noms reconnus, classe du nom = dossier)")


def print_summary(inventory):
    """Affiche les chiffres clés et les cas particuliers."""
    print("\nExemples de vrais noms de fichiers :")
    print(inventory.sample(5, random_state=0)[["path", "patient_id", "side", "phase", "slice"]].to_string(index=False))

    print("\nPar classe :")
    by_class = inventory.groupby("label").agg(
        images=("path", "size"),
        seins=("breast_id", "nunique"),
        patientes=("patient_id", "nunique"),
    )
    print(by_class.to_string())
    print(f"\nTotal : {len(inventory)} images, {inventory['breast_id'].nunique()} seins, "
          f"{inventory['patient_id'].nunique()} patientes")

    # Tableau récapitulatif par patiente
    patients = inventory.groupby("patient_id").agg(
        classes=("label", lambda s: " + ".join(sorted(s.unique()))),
        seins=("breast_id", "nunique"),
        images=("path", "size"),
    )
    print("\nTableau récapitulatif des patientes :")
    print(patients.to_string())

    two_classes = patients["classes"].str.contains("+", regex=False).sum()
    print("\nCas particuliers :")
    print(f"- Patientes présentes dans 2 classes : {two_classes}")
    print(f"- Patientes avec seins droit et gauche indiqués : "
          f"{inventory.loc[inventory['side'] != 'non précisé', 'patient_id'].unique().tolist()}")
    phases = inventory.groupby("breast_id")["phase"].nunique()
    print(f"- Seins sans les 8 phases : {phases[phases < 8].to_dict()}")
    print(f"- Patiente P072 : {patients.loc['P072'].to_dict()}")
    print(f"- Tailles d'image : {inventory.groupby(['width', 'height']).size().to_dict()}")
    return patients


if __name__ == "__main__":
    inventory, rejected = build_inventory()
    check_inventory(inventory, rejected)
    patients = print_summary(inventory)
    inventory.drop(columns="acr_in_name").to_csv(INVENTORY_CSV, index=False)
    print(f"\nInventaire enregistré : {INVENTORY_CSV}")