"""Isolation des tests : aucun test ne doit charger un vrai modèle (models/*.pt)."""

import pytest

from backend import routes
from core.classifier import Classifier
from core.detector import Detector


@pytest.fixture(autouse=True)
def modeles_absents(monkeypatch, tmp_path):
    """Par défaut, détecteur et classifieur pointent vers un fichier inexistant.

    Chaque test qui a besoin d'un modèle installe son propre faux modèle.
    """
    monkeypatch.setattr(routes, "_detector", Detector(weights=tmp_path / "pas-de-modele.pt"))
    monkeypatch.setattr(routes, "_classifier", Classifier(weights=tmp_path / "pas-de-modele.pt"))
