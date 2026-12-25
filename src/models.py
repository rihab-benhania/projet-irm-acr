"""
Les modèles de classification (partie B).
  - Approche 1 : SimpleCNN, un CNN construit "from scratch" 
  - Approche 2 : ResNet18Classifier, Transfer Learning depuis ImageNet 

Tester depuis la racine du projet :
    python -m src.models            # CNN from scratch
    python -m src.models resnet18   # ResNet18 préentraîné
"""
import sys

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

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
    """CNN from scratch : 4 blocs de convolution puis un classifieur.

    width = nombre de filtres du 1er bloc (il double à chaque bloc) :
      32 -> 32, 64, 128, 256 filtres (version de l'approche 1, ~390 000 paramètres)
      16 -> 16, 32, 64, 128 filtres (version plus simple, ~98 000 paramètres)
    """

    def __init__(self, in_channels=1, num_classes=NUM_CLASSES, dropout=0.3, width=32):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(in_channels, width),        # 224 -> 112 : bords, contrastes
            conv_block(width, width * 2),          # 112 -> 56  : textures simples
            conv_block(width * 2, width * 4),      # 56  -> 28  : motifs plus complexes
            conv_block(width * 4, width * 8),      # 28  -> 14  : formes, structures
        )
        self.pool = nn.AdaptiveAvgPool2d(1)        # moyenne de chaque carte -> width*8 valeurs
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),                   # éteint des neurones au hasard (anti-overfitting)
            nn.Linear(width * 8, num_classes),     # -> 4 scores (un par classe)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class ResNet18Classifier(nn.Module):
    """ResNet18 préentraîné sur ImageNet, avec une nouvelle couche finale à 4 classes.

    trainable_layers = nombre de blocs de ResNet que l'on ré-entraîne :
      0 -> seule la couche finale apprend (approche 2 : extraction de caractéristiques)
      1 ou 2 -> on adapte aussi layer4 (et layer3) aux IRM (approche 3 : fine-tuning)
    """

    def __init__(self, trainable_layers=0, num_classes=NUM_CLASSES, dropout=0.3, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = resnet18(weights=weights)   # téléchargé une seule fois, puis gardé en cache

        # 1) On fige tout le réseau : il garde ce qu'il a appris sur ImageNet
        for param in self.net.parameters():
            param.requires_grad = False

        # 2) On débloque éventuellement les derniers blocs (fine-tuning)
        self.trainable_blocks = [self.net.layer4, self.net.layer3][:trainable_layers]
        for block in self.trainable_blocks:
            for param in block.parameters():
                param.requires_grad = True

        # 3) Nouvelle couche finale : 512 caractéristiques -> 4 classes (toujours entraînée)
        self.net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, num_classes))

    def train(self, mode=True):
        """Les parties figées restent en mode évaluation : leurs BatchNorm ne changent pas."""
        super().train(mode)
        if mode:
            for name, module in self.net.named_children():
                if name != "fc" and module not in self.trainable_blocks:
                    module.eval()
        return self

    def forward(self, x):
        return self.net(x)


def count_parameters(model, trainable_only=True):
    """Nombre de paramètres (par défaut : seulement ceux qui vont apprendre)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = sys.argv[1] if len(sys.argv) > 1 else "cnn"

    if name == "resnet18":
        model, channels = ResNet18Classifier(trainable_layers=0).to(device), 3
    else:
        model, channels = SimpleCNN().to(device), 1
        print(model)
    print(f"\nParamètres au total     : {count_parameters(model, trainable_only=False):,}")
    print(f"Paramètres à apprendre  : {count_parameters(model):,}")

    # Un faux batch de 16 images pour vérifier les tailles
    images = torch.randn(16, channels, 224, 224, device=device)
    if name == "cnn":
        x = images
        for i, block in enumerate(model.features, start=1):
            x = block(x)
            print(f"Après le bloc {i} : {tuple(x.shape)}")
    scores = model(images)
    print(f"Sortie du modèle : {tuple(scores.shape)}  (16 images x 4 classes)")
    print("Probabilités de la 1re image :", torch.softmax(scores[0], dim=0).detach().cpu().numpy().round(3))

    if device == "cuda":
        # Mémoire GPU utilisée pour un pas d'entraînement en mixed precision (batch de 32)
        images = torch.randn(32, channels, 224, 224, device=device)
        torch.cuda.reset_peak_memory_stats()
        model.train()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = nn.functional.cross_entropy(model(images), torch.zeros(32, dtype=torch.long, device=device))
        loss.backward()
        print(f"Mémoire GPU max pour un batch de 32 : {torch.cuda.max_memory_allocated() / 1024**2:.0f} Mo")