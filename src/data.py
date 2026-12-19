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
----------------------------------------
normalisation, Dataset et DataLoader PyTorch (python -m src.data --check)

Pour exécuter ce fichier, se placer à la racine du projet et lancer :
    python -m src.data
"""
import json
import re
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from src.config import CLASSES, INVENTORY_CSV, RAW_DIR, SEED, SPLITS_DIR
from src.preprocess import preprocess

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
# ---------------------------------------------------------------------------
# Étape: Dataset et DataLoader PyTorch
# ---------------------------------------------------------------------------
STATS_JSON = SPLITS_DIR / "norm_stats.json"


def load_split(name):
    """Images d'un ensemble ("train", "val" ou "test"), d'après la liste des patientes."""
    inventory = pd.read_csv(INVENTORY_CSV)
    patients = pd.read_csv(SPLITS_DIR / "split_patients.csv")
    data = inventory.merge(patients, on="patient_id")
    return data[data["split"] == name].reset_index(drop=True)


def compute_norm_stats():
    """Moyenne et écart-type des pixels, calculés sur le TRAIN uniquement."""
    train = load_split("train")
    total, total_sq, count = 0.0, 0.0, 0
    for path in train["path"]:
        pixels = np.asarray(preprocess(RAW_DIR / path), dtype=np.float64) / 255
        total += pixels.sum()
        total_sq += (pixels ** 2).sum()
        count += pixels.size
    mean = total / count
    std = np.sqrt(total_sq / count - mean ** 2)
    stats = {"mean": round(float(mean), 4), "std": round(float(std), 4), "nb_images": len(train)}
    STATS_JSON.write_text(json.dumps(stats, indent=2))
    return stats


def load_norm_stats():
    """Lit les statistiques enregistrées (les calcule si besoin)."""
    if not STATS_JSON.exists():
        return compute_norm_stats()
    return json.loads(STATS_JSON.read_text())


def get_transforms(train, mean, std):
    """Transformations appliquées après le prétraitement.
    La data augmentation n'est utilisée que pour le TRAIN."""
    steps = []
    if train:
        steps += [
            transforms.RandomHorizontalFlip(p=0.5),                  # seins droit et gauche existent
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),   # petites variations de contraste
        ]
    steps += [
        transforms.ToTensor(),                                      # [0, 255] -> [0, 1]
        transforms.Normalize([mean], [std]),                        # stats du train
    ]
    return transforms.Compose(steps)


class MRIDataset(Dataset):
    """Renvoie (image, classe) pour chaque ligne d'un ensemble."""

    def __init__(self, images, transform, channels=1):
        self.paths = images["path"].tolist()
        self.labels = [CLASSES.index(label) for label in images["label"]]   # ACR2 -> 0 ... ACR5 -> 3
        self.transform = transform
        self.channels = channels   # 3 pour les modèles préentraînés (images couleur)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = self.transform(preprocess(RAW_DIR / self.paths[index]))
        if self.channels == 3:
            image = image.repeat(3, 1, 1)   # on copie le canal gris 3 fois
        return image, self.labels[index]


def get_dataloaders(batch_size=16, channels=1, num_workers=2, images_per_breast=None):
    """Crée les DataLoader train, val et test.

    images_per_breast : si on donne un nombre (ex. 64), chaque époque tire au hasard
    ce nombre d'images dans CHAQUE sein du train. Tous les seins pèsent alors pareil,
    et le modèle revoit moins souvent les mêmes coupes presque identiques.
    """
    stats = load_norm_stats()
    loaders = {}
    for name in ["train", "val", "test"]:
        images = load_split(name)
        dataset = MRIDataset(images,
                             get_transforms(name == "train", stats["mean"], stats["std"]),
                             channels)
        generator = torch.Generator().manual_seed(SEED)   # même tirage à chaque lancement

        sampler = None
        if name == "train" and images_per_breast:
            # Poids d'une image = 1 / nombre d'images de son sein -> chaque sein a le même poids total
            breast_sizes = images.groupby("breast_id")["path"].transform("size")
            sampler = WeightedRandomSampler(weights=(1 / breast_sizes).tolist(),
                                            num_samples=images_per_breast * images["breast_id"].nunique(),
                                            replacement=True, generator=generator)

        loaders[name] = DataLoader(dataset, batch_size=batch_size,
                                   shuffle=(name == "train" and sampler is None),   # on mélange seulement le train
                                   sampler=sampler,
                                   num_workers=num_workers,
                                   pin_memory=torch.cuda.is_available(),
                                   persistent_workers=num_workers > 0,
                                   generator=generator)
    return loaders


def get_class_weights(per_breast=False):
    """Poids des classes pour la loss : une classe rare pèse plus lourd.
    per_breast=True : on compte les seins (à utiliser avec images_per_breast)."""
    train = load_split("train")
    if per_breast:
        train = train.drop_duplicates("breast_id")
    counts = train["label"].value_counts().reindex(CLASSES).to_numpy()
    weights = counts.sum() / (len(CLASSES) * counts)
    return torch.tensor(weights, dtype=torch.float32)

def check_dataloaders():
    """Vérifications de l'étape 6."""
    import time

    stats = compute_norm_stats()
    print(f"Normalisation (train, {stats['nb_images']} images) : moyenne = {stats['mean']}, écart-type = {stats['std']}")

    weights = get_class_weights()
    print("Poids des classes :", {c: round(float(w), 3) for c, w in zip(CLASSES, weights)})

    loaders = get_dataloaders(batch_size=16)
    for name, loader in loaders.items():
        print(f"{name:5s} : {len(loader.dataset)} images, {len(loader)} batchs")

    images, labels = next(iter(loaders["train"]))
    print("Batch train :", tuple(images.shape), "| classes :", labels.tolist())
    print(f"Valeurs après normalisation : moyenne {images.mean():.2f}, écart-type {images.std():.2f}")

    images3, _ = next(iter(get_dataloaders(batch_size=16, channels=3)["val"]))
    print("Batch pour modèle préentraîné :", tuple(images3.shape))

    start = time.time()
    for i, _ in enumerate(loaders["train"]):
        if i == 49:
            break
    print(f"Lecture de 50 batchs : {time.time() - start:.1f} s")

if __name__ == "__main__":
    if "--check" in sys.argv:
        check_dataloaders()
    else:
        inventory, rejected = build_inventory()
        check_inventory(inventory, rejected)
        patients = print_summary(inventory)
        inventory.drop(columns="acr_in_name").to_csv(INVENTORY_CSV, index=False)
        print(f"\nInventaire enregistré : {INVENTORY_CSV}")