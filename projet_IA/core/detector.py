"""Détecteur de déchets : enveloppe autour du modèle YOLO entraîné."""

from __future__ import annotations

import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from config import (AGNOSTIC_NMS, DEFAULT_CONFIDENCE, IMAGE_SIZE, MAX_BOX_AREA_MIN_CONFIDENCE,
                    MAX_BOX_AREA_RATIO, MODEL_PATH, NMS_IOU)


@dataclass(frozen=True)
class Detection:
    category: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "confidence": round(self.confidence, 4),
            "bbox": {"x1": round(self.x1, 1), "y1": round(self.y1, 1),
                     "x2": round(self.x2, 1), "y2": round(self.y2, 1)},
        }


def drop_oversized_boxes(detections: list[Detection], width: int, height: int) -> list[Detection]:
    """Retire les boîtes qui couvrent presque toute l'image avec une confiance faible."""
    image_area = max(width * height, 1)
    kept = []
    for item in detections:
        area = max(item.x2 - item.x1, 0) * max(item.y2 - item.y1, 0)
        if (area / image_area >= MAX_BOX_AREA_RATIO
                and item.confidence < MAX_BOX_AREA_MIN_CONFIDENCE):
            continue
        kept.append(item)
    return kept


class Detector:
    """Charge le modèle une seule fois, au premier usage.

    Les coordonnées renvoyées sont en pixels de l'image d'origine.
    Pour les tests, on peut fournir un faux `model` à la place des poids.
    """

    def __init__(self, weights: Path | str = MODEL_PATH,
                 imgsz: int = IMAGE_SIZE, model=None):
        self.weights = Path(weights)
        self.imgsz = imgsz
        self._model = model
        self._lock = threading.Lock()           # évite deux chargements simultanés
        self._predict_lock = threading.Lock()   # un seul calcul à la fois sur le modèle

    @property
    def status(self) -> str:
        """ready = modèle chargé ; idle = pas encore chargé ; missing = best.pt absent."""
        if self._model is not None:
            return "ready"
        return "idle" if self.weights.is_file() else "missing"

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                if not self.weights.is_file():
                    raise FileNotFoundError(
                        f"Modèle introuvable : {self.weights}. "
                        "Copie best.pt dans le dossier models/.")
                from ultralytics import YOLO  # import tardif : l'app démarre sans torch
                self._model = YOLO(str(self.weights))
            return self._model

    def detect(self, image: Image.Image, conf: float = DEFAULT_CONFIDENCE) -> list[Detection]:
        model = self.model
        with self._predict_lock:
            result = model.predict(image, imgsz=self.imgsz, conf=conf, iou=NMS_IOU,
                                   agnostic_nms=AGNOSTIC_NMS, verbose=False)[0]
        names = result.names
        detections = []
        for (x1, y1, x2, y2), score, class_id in zip(
                result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                result.boxes.cls.tolist()):
            detections.append(Detection(names[int(class_id)], float(score),
                                        x1, y1, x2, y2))
        detections = drop_oversized_boxes(detections, image.width, image.height)
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def analyse(self, image: Image.Image, conf: float = DEFAULT_CONFIDENCE) -> dict:
        """Détection + résumé, au format renvoyé par l'API."""
        _ = self.model                      # charge le modèle avant de chronométrer
        start = time.perf_counter()
        detections = self.detect(image, conf)
        elapsed_ms = (time.perf_counter() - start) * 1000
        return {
            "width": image.width,
            "height": image.height,
            "confidence_threshold": conf,
            "count": len(detections),
            "summary": dict(Counter(d.category for d in detections)),
            "detections": [d.to_dict() for d in detections],
            "inference_ms": round(elapsed_ms, 1),
        }
