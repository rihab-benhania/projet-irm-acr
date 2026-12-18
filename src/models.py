"""
Partie B:

Les modèles de classification .
  - Approche 1 : SimpleCNN, un CNN construit "from scratch" 
  - Approche 2 : Transfer Learning 

Tester depuis la racine du projet :
    python -m src.models
"""
import torch
from torch import nn

NUM_CLASSES = 4   # ACR2, ACR3, ACR4, ACR5


def conv_block(in_channels, out_channels):
    """Un bloc : convolution -> normalisation -> activation -> réduction de taille."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),  # détecte des motifs locaux
        nn.BatchNorm2d(out_channels),                                    # stabilise l'apprentissage
        nn.ReLU(inplace=True),                                           # non-linéarité
        nn.MaxPool2d(2),                                                 # divise la taille par 2
    )


class SimpleCNN(nn.Module):
    """CNN from scratch : 4 blocs de convolution puis un classifieur."""

    def __init__(self, in_channels=1, num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(in_channels, 32),   # 224 -> 112 : bords, contrastes
            conv_block(32, 64),            # 112 -> 56  : textures simples
            conv_block(64, 128),           # 56  -> 28  : motifs plus complexes
            conv_block(128, 256),          # 28  -> 14  : formes, structures
        )
        self.pool = nn.AdaptiveAvgPool2d(1)      # moyenne de chaque carte -> 256 valeurs
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),                 # éteint 30 % des neurones au hasard (anti-overfitting)
            nn.Linear(256, num_classes),         # 256 valeurs -> 4 scores (un par classe)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def count_parameters(model):
    """Nombre de paramètres que le modèle va apprendre."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SimpleCNN().to(device)
    print(model)
    print(f"\nParamètres à apprendre : {count_parameters(model):,}")

    # Un faux batch de 16 images pour vérifier les tailles
    images = torch.randn(16, 1, 224, 224, device=device)
    x = images
    for i, block in enumerate(model.features, start=1):
        x = block(x)
        print(f"Après le bloc {i} : {tuple(x.shape)}")
    scores = model(images)
    print(f"Sortie du modèle : {tuple(scores.shape)}  (16 images x 4 classes)")
    print("Probabilités de la 1re image :", torch.softmax(scores[0], dim=0).detach().cpu().numpy().round(3))

    if device == "cuda":
        # Mémoire GPU utilisée pour un pas d'entraînement en mixed precision
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = nn.functional.cross_entropy(model(images), torch.zeros(16, dtype=torch.long, device=device))
        loss.backward()
        print(f"Mémoire GPU max pour un batch de 16 : {torch.cuda.max_memory_allocated() / 1024**2:.0f} Mo")