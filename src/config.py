"""Chemins et constantes partagés par tout le projet"""
from pathlib import Path

# Dossier racine du projet (celui qui contient src/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
INVENTORY_CSV = PROJECT_ROOT / "data" / "inventory.csv"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

CLASSES = ["ACR2", "ACR3", "ACR4", "ACR5"]
SEED = 42