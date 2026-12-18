"""
Prétraitement d'une image IRM .
"""
import numpy as np
from PIL import Image

IMAGE_SIZE = 224   # taille d'entrée des modèles (224 x 224)
WIDTH = 226        # les images font 226 ou 227 px de large : on garde 226 colonnes

# Zones du texte incrusté (mesurées à l'exploration, sur 2000 images)
TEXT_LINE_ROWS = slice(298, 311)                  # ligne de texte en bas, sur toute la largeur
TEXT_BLOCK = (slice(283, 311), slice(200, None))  # bloc "FS: / TR: TE:" en bas à droite


def mask_text(img):
    """Met en noir les deux zones de texte, sans toucher au reste de l'image."""
    img = img[:, :WIDTH].copy()
    img[TEXT_LINE_ROWS, :] = 0
    img[TEXT_BLOCK] = 0
    return img


def pad_to_square(img):
    """Ajoute du noir à gauche et à droite pour obtenir un carré (pas de déformation).
    
    On rend l'image carrée en ajoutant du noir à gauche et à droite, pour passer de 311 × 226 à 311 × 311. 
    Si on redimensionnait directement en 224 × 224, le sein serait écrasé, 
    ce qui déformerait les formes que le modèle doit apprendre
    """
    height, width = img.shape
    left = (height - width) // 2
    right = height - width - left
    return np.pad(img, ((0, 0), (left, right)))


def preprocess(path):
    """Ouvre une image, masque le texte, la rend carrée et la redimensionne en 224 x 224."""
    img = np.asarray(Image.open(path).convert("L"))
    img = pad_to_square(mask_text(img))
    return Image.fromarray(img).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)