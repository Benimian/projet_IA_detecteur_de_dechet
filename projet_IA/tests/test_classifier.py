"""Tests du classifieur d'image entière et de ses routes (faux modèle, sans torch)."""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import routes
from backend.main import app
from core.classifier import Classifier
from core.detector import Detector

NAMES = {0: "cardboard", 1: "glass", 2: "metal", 3: "paper", 4: "plastic", 5: "trash"}


class _Probs:
    data = type("T", (), {"tolist": lambda self: [0.02, 0.05, 0.10, 0.03, 0.78, 0.02]})()


class FakeClassResult:
    names = NAMES
    probs = _Probs()


class FakeClassModel:
    def __init__(self):
        self.calls = []

    def predict(self, image, imgsz, verbose):
        self.calls.append({"size": image.size, "imgsz": imgsz})
        return [FakeClassResult()]


class _Tensor(list):
    def tolist(self):
        return list(self)


class FakeDetResult:
    names = NAMES

    class boxes:
        xyxy = _Tensor([[5, 5, 50, 50]])
        conf = _Tensor([0.9])
        cls = _Tensor([4])


class FakeDetModel:
    def predict(self, image, imgsz, conf, verbose, **options):
        return [FakeDetResult()]


def _png():
    buffer = io.BytesIO()
    Image.new("RGB", (120, 80), "white").save(buffer, "PNG")
    return buffer.getvalue()


def test_classify_renvoie_les_meilleures_categories():
    model = FakeClassModel()
    result = Classifier(model=model).classify(Image.new("RGB", (120, 80)), top_k=3)
    assert result["category"] == "plastic"
    assert result["probability"] == 0.78
    assert [t["category"] for t in result["top"]] == ["plastic", "metal", "glass"]
    assert model.calls == [{"size": (120, 80), "imgsz": 224}]


def test_classifieur_absent_leve_une_erreur_claire(tmp_path):
    with pytest.raises(FileNotFoundError, match="classifier.pt"):
        Classifier(weights=tmp_path / "absent.pt").classify(Image.new("RGB", (10, 10)))


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(routes, "_classifier", Classifier(model=FakeClassModel()))
    return TestClient(app)


def test_route_classify(client):
    response = client.post("/api/classify", files={"file": ("a.png", _png(), "image/png")})
    assert response.status_code == 200
    assert response.json()["category"] == "plastic"


def test_route_classify_image_invalide(client):
    response = client.post("/api/classify", files={"file": ("a.png", b"xx", "image/png")})
    assert response.status_code == 400


def test_route_classify_modele_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(routes, "_classifier", Classifier(weights=tmp_path / "x.pt"))
    response = TestClient(app).post(
        "/api/classify", files={"file": ("a.png", _png(), "image/png")})
    assert response.status_code == 503


@pytest.fixture
def stored(monkeypatch, tmp_path):
    from database import db_manager
    monkeypatch.setattr(db_manager, "DATABASE_DIR", tmp_path)
    monkeypatch.setattr(db_manager, "DATABASE_PATH", tmp_path / "t.db")
    monkeypatch.setattr(routes, "BASE_DIR", tmp_path)
    monkeypatch.setattr(routes, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(routes, "_detector", Detector(model=FakeDetModel()))
    db_manager.init_db()
    return TestClient(app), tmp_path


def test_analyse_inclut_la_classification(stored, monkeypatch):
    client, _ = stored
    monkeypatch.setattr(routes, "_classifier", Classifier(model=FakeClassModel()))
    body = client.post("/api/analyses/detect",
                       files={"file": ("a.png", _png(), "image/png")}).json()
    assert body["count"] == 1
    assert body["classification"]["category"] == "plastic"


def test_analyse_fonctionne_sans_classifieur(stored, monkeypatch):
    client, tmp_path = stored
    monkeypatch.setattr(routes, "_classifier", Classifier(weights=tmp_path / "x.pt"))
    response = client.post("/api/analyses/detect",
                           files={"file": ("a.png", _png(), "image/png")})
    assert response.status_code == 200
    assert response.json()["classification"] is None
    assert response.json()["count"] == 1


def test_sante_indique_l_etat_du_classifieur(monkeypatch, tmp_path):
    monkeypatch.setattr(routes, "_classifier", Classifier(weights=tmp_path / "x.pt"))
    assert TestClient(app).get("/api/health").json()["classifier"] == "missing"
