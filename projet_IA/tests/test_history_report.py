"""Tests : classification dans l'historique, rapport PDF, erreurs inattendues."""

import io
import sqlite3

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import routes
from backend.main import app
from core.classifier import Classifier
from core.detector import Detector
from core.report import build_report, draw_boxes
from database import db_manager

NAMES = {0: "cardboard", 1: "glass", 2: "metal", 3: "paper", 4: "plastic", 5: "trash"}


class _Tensor(list):
    def tolist(self):
        return list(self)


class DetResult:
    names = NAMES

    class boxes:
        xyxy = _Tensor([[10, 20, 110, 70], [5, 5, 50, 40]])
        conf = _Tensor([0.80, 0.55])
        cls = _Tensor([4, 2])


class DetModel:
    def predict(self, image, imgsz, conf, verbose, **options):
        return [DetResult()]


class ClsResult:
    names = NAMES

    class probs:
        data = _Tensor([0.0, 0.1, 0.0, 0.0, 0.9, 0.0])


class ClsModel:
    def predict(self, image, imgsz, verbose):
        return [ClsResult()]


def _png(size=(200, 120)):
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def stored(monkeypatch, tmp_path):
    monkeypatch.setattr(db_manager, "DATABASE_DIR", tmp_path)
    monkeypatch.setattr(db_manager, "DATABASE_PATH", tmp_path / "t.db")
    monkeypatch.setattr(routes, "BASE_DIR", tmp_path)
    monkeypatch.setattr(routes, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(routes, "_detector", Detector(model=DetModel()))
    monkeypatch.setattr(routes, "_classifier", Classifier(model=ClsModel()))
    db_manager.init_db()
    return TestClient(app), tmp_path


def _analyse(client, name="photo.png"):
    return client.post("/api/analyses/detect", files={"file": (name, _png(), "image/png")})


# ---------- historique ----------

def test_classification_enregistree_dans_l_historique(stored):
    client, _ = stored
    assert _analyse(client).status_code == 200
    item = client.get("/api/analyses").json()["analyses"][0]
    assert item["classification_category"] == "plastic"
    assert item["classification_probability"] == 0.9
    assert item["objects_count"] == 2


def test_analyse_sans_classifieur_enregistree_sans_classification(stored, monkeypatch, tmp_path):
    client, _ = stored
    monkeypatch.setattr(routes, "_classifier", Classifier(weights=tmp_path / "x.pt"))
    assert _analyse(client).status_code == 200
    item = client.get("/api/analyses").json()["analyses"][0]
    assert item["classification_category"] is None


def test_ancienne_base_est_migree_sans_perdre_les_analyses(monkeypatch, tmp_path):
    """Une base créée avant la classification reçoit les nouvelles colonnes."""
    path = tmp_path / "old.db"
    connection = sqlite3.connect(path)
    connection.executescript("""
        CREATE TABLE analyses (id INTEGER PRIMARY KEY AUTOINCREMENT, image_filename TEXT NOT NULL,
            image_path TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
            processing_time REAL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        INSERT INTO analyses (image_filename, image_path, status) VALUES ('vieille.jpg', 'x', 'completed');
    """)
    connection.commit()
    connection.close()

    monkeypatch.setattr(db_manager, "DATABASE_DIR", tmp_path)
    monkeypatch.setattr(db_manager, "DATABASE_PATH", path)
    db_manager.init_db()
    db_manager.init_db()        # deux fois : ne doit pas échouer

    history = db_manager.get_analysis_history()
    assert history[0]["image_filename"] == "vieille.jpg"
    assert history[0]["classification_category"] is None


# ---------- détail et rapport PDF ----------

def test_detail_d_une_analyse(stored):
    client, _ = stored
    analysis_id = _analyse(client).json()["analysis_id"]
    body = client.get(f"/api/analyses/{analysis_id}").json()["analysis"]
    assert [d["category"] for d in body["detections"]] == ["plastic", "metal"]
    assert "image_path" not in body


def test_analyse_inconnue_404(stored):
    client, _ = stored
    assert client.get("/api/analyses/999").status_code == 404
    assert client.get("/api/analyses/999/report.pdf").status_code == 404
    assert client.get("/api/analyses/abc").status_code == 422


def test_rapport_pdf(stored):
    client, _ = stored
    analysis_id = _analyse(client, name="déchets <test>.png").json()["analysis_id"]
    response = client.get(f"/api/analyses/{analysis_id}/report.pdf")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert f"ecovision-analyse-{analysis_id}.pdf" in response.headers["content-disposition"]
    assert response.content.startswith(b"%PDF") and len(response.content) > 2000


def test_rapport_pdf_si_image_supprimee(stored):
    client, tmp_path = stored
    analysis_id = _analyse(client).json()["analysis_id"]
    for file in (tmp_path / "uploads").glob("*"):
        file.unlink()
    response = client.get(f"/api/analyses/{analysis_id}/report.pdf")
    assert response.status_code == 200 and response.content.startswith(b"%PDF")


def _fake_analysis(n_detections):
    return {
        "id": 1, "image_filename": "x.png", "image_path": "x.png", "status": "completed",
        "processing_time": 0.5, "created_at": "2026-11-30 10:00:00",
        "classification_category": None, "classification_probability": None,
        "detections": [{"category": "plastic", "display_name": "Plastique",
                        "confidence": 0.9 - i * 0.001, "x1": 1, "y1": 2, "x2": 30, "y2": 40}
                       for i in range(n_detections)],
    }


def test_rapport_beaucoup_de_detections_sur_plusieurs_pages():
    pdf = build_report(_fake_analysis(150))
    assert pdf.count(b"/Type /Page\n") >= 2 or pdf.count(b"/Type /Page ") >= 2


def test_rapport_sans_detection():
    assert build_report(_fake_analysis(0)).startswith(b"%PDF")


def test_boites_dessinees_sans_changer_la_taille():
    image = Image.new("RGB", (300, 200), "white")
    detections = _fake_analysis(3)["detections"]
    result = draw_boxes(image, detections)
    assert result.size == image.size
    assert result.tobytes() != image.tobytes()


# ---------- erreurs inattendues ----------

def test_erreur_imprevue_donne_un_message_json(stored, monkeypatch):
    client, _ = stored

    def boom(*args, **kwargs):
        raise RuntimeError("panne simulée")

    monkeypatch.setattr(routes, "save_analysis", boom)
    safe_client = TestClient(app, raise_server_exceptions=False)
    response = safe_client.post("/api/analyses/detect",
                                files={"file": ("a.png", _png(), "image/png")})
    assert response.status_code == 500
    assert "Erreur interne" in response.json()["detail"]
    assert "panne" not in response.text          # pas de détail technique côté client
