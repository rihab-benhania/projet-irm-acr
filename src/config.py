"""Chemins et constantes partagés par tout le projet."""
import os
from pathlib import Path

# MLflow envoie par défaut des statistiques d'utilisation à un serveur externe :
# on les désactive pour que rien ne quitte le PC.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["DO_NOT_TRACK"] = "true"

# Dossier racine du projet (celui qui contient src/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
INVENTORY_CSV = PROJECT_ROOT / "data" / "inventory.csv"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

CLASSES = ["ACR2", "ACR3", "ACR4", "ACR5"]
SEED = 42

# MLflow : base SQLite + artefacts dans mlruns/ (tout reste sur le PC)
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
MLFLOW_TRACKING_URI = "sqlite:///" + (MLRUNS_DIR / "mlflow.db").as_posix()


def setup_mlflow(experiment_name):
    """Connecte MLflow à la base locale et choisit l'expérience."""
    import mlflow

    MLRUNS_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(experiment_name) is None:
        # Les artefacts (figures, modèles) iront dans mlruns/artifacts/
        mlflow.create_experiment(experiment_name,
                                 artifact_location=(MLRUNS_DIR / "artifacts").as_uri())
    mlflow.set_experiment(experiment_name)