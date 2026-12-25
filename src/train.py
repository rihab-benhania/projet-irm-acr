"""
Entraînement d'un modèle avec suivi MLflow.

Exemples (depuis la racine du projet) :
    python -m src.train --model cnn --epochs 2 --limit 20     # test rapide
    python -m src.train --model cnn                            # approche 1
    python -m src.train --model resnet18                       # approche 2
    python -m src.train --model resnet18_ft                    # approche 3 (réglages dans le README)
    python -m src.train --model cnn --resume                   # reprendre après une interruption

Le test set n'est PAS utilisé ici : il servira une seule fois, à l'évaluation finale.
"""
import argparse
import random
import time

import matplotlib
matplotlib.use("Agg")   # figures sans fenêtre (enregistrées dans MLflow)
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from src.config import PROJECT_ROOT, SEED, setup_mlflow
from src.data import get_class_weights, get_dataloaders, load_norm_stats
from src.models import ResNet18Classifier, SimpleCNN, count_parameters

MODELS_DIR = PROJECT_ROOT / "models"


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cnn", choices=["cnn", "resnet18", "resnet18_ft"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7, help="arrêt si la val ne s'améliore plus")
    parser.add_argument("--no-class-weights", action="store_true", help="loss sans pondération")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--resume", action="store_true", help="reprendre le dernier checkpoint")
    parser.add_argument("--limit", type=int, default=None, help="nb max de batchs par époque (test rapide)")
    parser.add_argument("--num-workers", type=int, default=2)
    # Réglages ajoutés pour l'approche 3 (régularisation du fine-tuning)
    parser.add_argument("--trainable-layers", type=int, default=2, help="blocs ResNet ré-entraînés (1 = layer4)")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--cnn-width", type=int, default=32, help="filtres du 1er bloc du CNN (32, 16, 8)")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--images-per-breast", type=int, default=None, help="images tirées par sein à chaque époque")
    # Approche 3c : phases empilées en 3 canaux, ex. --phases 0,2,5
    parser.add_argument("--phases", default=None, help="phases W utilisées comme canaux, ex. 0,2,5")
    args = parser.parse_args()
    args.phases = [int(p) for p in args.phases.split(",")] if args.phases else None
    return args

def set_seed(seed):
    """Même graine partout pour des résultats reproductibles."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(name, trainable_layers=2, dropout=0.3, phases=None, cnn_width=32):
    """Crée le modèle et indique le nombre de canaux attendus."""
    if name == "cnn":
        channels = len(phases) if phases else 1                # 1 canal (gris) ou 1 canal par phase
        return SimpleCNN(in_channels=channels, dropout=dropout, width=cnn_width), channels    
    if name == "resnet18":
        return ResNet18Classifier(trainable_layers=0, dropout=dropout), 3   # approche 2 : 3 canaux (comme ImageNet)
    if name == "resnet18_ft":
        return ResNet18Classifier(trainable_layers, dropout=dropout), 3     # approche 3 : derniers blocs ré-entraînés
    raise ValueError(f"Modèle inconnu : {name}")


def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None, limit=None):
    """Une époque. Avec optimizer : entraînement. Sans : évaluation (pas de mise à jour)."""
    training = optimizer is not None
    model.train(training)
    total_loss, all_preds, all_labels = 0.0, [], []

    for i, (images, labels) in enumerate(loader):
        if limit and i >= limit:
            break
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            # Mixed precision : calculs en float16 sur GPU (plus rapide, moins de mémoire)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                scores = model(images)
                loss = loss_fn(scores, labels)

            if training:
                optimizer.zero_grad()
                scaler.scale(loss).backward()   # calcul des gradients
                scaler.step(optimizer)          # mise à jour des poids
                scaler.update()

        total_loss += loss.item() * len(labels)
        all_preds += scores.argmax(dim=1).tolist()
        all_labels += labels.tolist()

    all_preds, all_labels = np.array(all_preds), np.array(all_labels)
    return {
        "loss": total_loss / len(all_labels),
        "accuracy": float((all_preds == all_labels).mean()),
        "macro_f1": float(f1_score(all_labels, all_preds, average="macro")),
    }


def plot_curves(history):
    """Courbes loss et accuracy (train vs validation)."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot(epochs, history[f"train_{metric}"], marker="o", label="train")
        ax.plot(epochs, history[f"val_{metric}"], marker="o", label="validation")
        ax.set_title(metric.capitalize())
        ax.set_xlabel("Époque")
        ax.legend()
    plt.tight_layout()
    return fig


def main():
    args = get_args()
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_name = args.run_name or args.model
    MODELS_DIR.mkdir(exist_ok=True)
    last_path = MODELS_DIR / f"{run_name}_last.pt"   # checkpoint de chaque époque (pour reprendre)
    best_path = MODELS_DIR / f"{run_name}_best.pt"   # meilleur modèle (selon la validation)

    # Données et modèle
    model, channels = build_model(args.model, args.trainable_layers, args.dropout, args.phases, args.cnn_width)
    model = model.to(device)
    loaders = get_dataloaders(args.batch_size, channels, args.num_workers, args.images_per_breast, args.phases)
    per_breast = args.images_per_breast is not None   # avec ce tirage, la loss est pondérée par sein
    train_table = loaders["train"].dataset.table       # les exemples du train réellement utilisés
    class_weights = None if args.no_class_weights else get_class_weights(per_breast, train_table).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    if args.model == "resnet18_ft":
        # Fine-tuning : la nouvelle couche apprend vite, les blocs préentraînés 10 fois plus lentement
        backbone_params = [p for block in model.trainable_blocks for p in block.parameters()]
        optimizer = torch.optim.AdamW([
            {"params": model.net.fc.parameters(), "lr": args.lr},
            {"params": backbone_params, "lr": args.lr / 10},
        ], weight_decay=args.weight_decay)
    else:
        trainable_params = [p for p in model.parameters() if p.requires_grad]   # les couches figées sont ignorées
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    # Le learning rate est divisé par 2 si la loss de validation stagne 3 époques
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    scaler = torch.amp.GradScaler(device, enabled=(device == "cuda"))

    history = {k: [] for k in ["train_loss", "train_accuracy", "val_loss", "val_accuracy"]}
    start_epoch, best_f1, epochs_without_progress, run_id = 1, -1.0, 0, None

    # Reprise d'un entraînement interrompu
    if args.resume and last_path.exists():
        checkpoint = torch.load(last_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_f1 = checkpoint["best_f1"]
        epochs_without_progress = checkpoint["epochs_without_progress"]
        history = checkpoint["history"]
        run_id = checkpoint["run_id"]
        print(f"Reprise à l'époque {start_epoch} (meilleure Macro-F1 val : {best_f1:.3f})")

    setup_mlflow("02_entrainement")
    with mlflow.start_run(run_id=run_id, run_name=run_name) as run:
        if run_id is None:   # nouveau run : on enregistre la configuration
            stats = load_norm_stats(args.phases)
            mlflow.log_params({
                "architecture": args.model,
                "parametres_appris": count_parameters(model),
                "parametres_total": count_parameters(model, trainable_only=False),
                "preentrainement": "ImageNet" if args.model != "cnn" else "aucun",
                "epochs_max": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "learning_rate_blocs_preentraines": args.lr / 10 if args.model == "resnet18_ft" else "-",
                "weight_decay": args.weight_decay,
                "optimizer": "AdamW",
                "scheduler": "ReduceLROnPlateau(factor=0.5, patience=3)",
                "loss": "CrossEntropy pondérée" if class_weights is not None else "CrossEntropy",
                "early_stopping_patience": args.patience,
                "blocs_reentraines": args.trainable_layers if args.model == "resnet18_ft" else "-",
                "dropout": args.dropout,
                "cnn_width": args.cnn_width if args.model == "cnn" else "-",
                "label_smoothing": args.label_smoothing,
                "images_par_sein_par_epoque": args.images_per_breast or "toutes",
                "phases": ",".join(f"W{p}" for p in args.phases) if args.phases else "une phase par image",
                "pretraitement": "masquage texte, carré, 224x224",
                "normalisation": f"mean={stats['mean']}, std={stats['std']} (train)",
                "augmentation": "flip H, rotation 10°, translation 5%, zoom 5%, luminosité/contraste 10%",
                "mixed_precision": device == "cuda",
                "nb_exemples_train": len(loaders["train"].dataset),
                "nb_exemples_val": len(loaders["val"].dataset),
                "seed": SEED,
            })

        for epoch in range(start_epoch, args.epochs + 1):
            start = time.time()
            train_metrics = run_epoch(model, loaders["train"], loss_fn, device, optimizer, scaler, args.limit)
            val_metrics = run_epoch(model, loaders["val"], loss_fn, device, limit=args.limit)
            scheduler.step(val_metrics["loss"])

            # Historique + MLflow
            for name, value in train_metrics.items():
                mlflow.log_metric(f"train_{name}", value, step=epoch)
            for name, value in val_metrics.items():
                mlflow.log_metric(f"val_{name}", value, step=epoch)
            mlflow.log_metric("learning_rate", optimizer.param_groups[0]["lr"], step=epoch)
            for metric in ["loss", "accuracy"]:
                history[f"train_{metric}"].append(train_metrics[metric])
                history[f"val_{metric}"].append(val_metrics[metric])

            # Meilleur modèle = meilleure Macro-F1 en validation
            improved = val_metrics["macro_f1"] > best_f1
            if improved:
                best_f1 = val_metrics["macro_f1"]
                epochs_without_progress = 0
                torch.save({"model": model.state_dict(), "architecture": args.model,
                            "channels": channels, "epoch": epoch,
                            "trainable_layers": args.trainable_layers, "dropout": args.dropout,
                            "phases": args.phases, "cnn_width": args.cnn_width}, best_path)
            else:
                epochs_without_progress += 1

            print(f"Époque {epoch:2d}/{args.epochs} | "
                  f"train loss {train_metrics['loss']:.3f} acc {train_metrics['accuracy']:.3f} | "
                  f"val loss {val_metrics['loss']:.3f} acc {val_metrics['accuracy']:.3f} "
                  f"F1 {val_metrics['macro_f1']:.3f} | {time.time() - start:.0f} s"
                  + ("  <- meilleur" if improved else ""))

            # Checkpoint complet pour pouvoir reprendre
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                        "epoch": epoch, "best_f1": best_f1, "history": history,
                        "epochs_without_progress": epochs_without_progress,
                        "run_id": run.info.run_id}, last_path)

            if epochs_without_progress >= args.patience:
                print(f"Arrêt anticipé : pas d'amélioration depuis {args.patience} époques")
                break

        # Résultats finaux dans MLflow
        mlflow.log_metric("best_val_macro_f1", best_f1)
        mlflow.log_figure(plot_curves(history), "figures/courbes_apprentissage.png")
        mlflow.log_artifact(str(best_path), artifact_path="model")
        print(f"\nMeilleure Macro-F1 validation : {best_f1:.3f}")
        print(f"Modèle enregistré : {best_path}")
        print(f"Run MLflow : {run.info.run_id}")


if __name__ == "__main__":
    main()