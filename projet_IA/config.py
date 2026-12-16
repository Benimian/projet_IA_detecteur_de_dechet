"""Configuration centrale d'ECO VISION."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Modèle YOLO entraîné sur Colab (voir training/)
MODEL_PATH = BASE_DIR / "models" / "best.pt"
IMAGE_SIZE = 1024            # même taille que pendant l'entraînement

# Classifieur d'image entière (TrashNet) : optionnel, complète le détecteur
CLASSIFIER_PATH = BASE_DIR / "models" / "classifier.pt"
CLASSIFIER_IMAGE_SIZE = 224
# en dessous, la catégorie de l'image entière est signalée comme peu fiable
CLASSIFIER_MIN_CONFIDENCE = 0.70

# Détection
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
DEFAULT_CONFIDENCE = 0.25    # seuil par défaut (réglable dans l'API)
MIN_CONFIDENCE = 0.05
MAX_CONFIDENCE = 0.95
# Un même objet ne doit pas recevoir plusieurs boîtes de classes différentes :
# la suppression des doublons (NMS) ignore la classe, et se déclenche dès 50 % de recouvrement.
AGNOSTIC_NMS = True
NMS_IOU = 0.5
# Une boîte qui couvre presque toute l'image avec une confiance faible est un faux positif.
MAX_BOX_AREA_RATIO = 0.85
MAX_BOX_AREA_MIN_CONFIDENCE = 0.50

# Images acceptées
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024   # 10 Mo
