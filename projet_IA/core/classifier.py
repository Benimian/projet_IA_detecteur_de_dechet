"""Classifieur d'image entière : une catégorie pour toute la photo (modèle TrashNet)."""

from __future__ import annotations

import threading
from pathlib import Path

from PIL import Image

from config import CLASSIFIER_IMAGE_SIZE, CLASSIFIER_PATH


class Classifier:
    """Charge le modèle une seule fois, au premier usage (comme le Detector).

    Pour les tests, on peut fournir un faux `model` à la place des poids.
    """

    def __init__(self, weights: Path | str = CLASSIFIER_PATH,
                 imgsz: int = CLASSIFIER_IMAGE_SIZE, model=None):
        self.weights = Path(weights)
        self.imgsz = imgsz
        self._model = model
        self._lock = threading.Lock()
        self._predict_lock = threading.Lock()

    @property
    def status(self) -> str:
        """ready = modèle chargé ; idle = pas encore chargé ; missing = fichier absent."""
        if self._model is not None:
            return "ready"
        return "idle" if self.weights.is_file() else "missing"

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                if not self.weights.is_file():
                    raise FileNotFoundError(
                        f"Classifieur introuvable : {self.weights}. "
                        "Copie classifier.pt dans le dossier models/.")
                from ultralytics import YOLO
                self._model = YOLO(str(self.weights))
            return self._model

    def classify(self, image: Image.Image, top_k: int = 3) -> dict:
        """Renvoie la catégorie la plus probable et les `top_k` meilleures."""
        model = self.model
        with self._predict_lock:
            result = model.predict(image, imgsz=self.imgsz, verbose=False)[0]

        probabilities = [float(p) for p in result.probs.data.tolist()]
        ranked = sorted(
            ((result.names[i], p) for i, p in enumerate(probabilities)),
            key=lambda item: item[1], reverse=True)[:top_k]

        top = [{"category": name, "probability": round(p, 4)} for name, p in ranked]
        return {"category": top[0]["category"],
                "probability": top[0]["probability"],
                "top": top}
