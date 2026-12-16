"""Tests du détecteur, de la lecture d'images et de la route /api/detect.

Le modèle YOLO est remplacé par un faux modèle : les tests sont rapides
et ne demandent ni torch ni best.pt.
"""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import routes
from backend.main import app
from core.detector import Detector
from core.image_processor import InvalidImageError, load_image


class _Tensor(list):
    def tolist(self):
        return list(self)


class FakeResult:
    names = {0: "cardboard", 1: "glass", 2: "metal", 3: "paper", 4: "plastic", 5: "trash"}

    class boxes:
        xyxy = _Tensor([[10, 20, 110, 90], [5, 5, 50, 50], [0, 0, 30, 30]])
        conf = _Tensor([0.40, 0.91, 0.65])
        cls = _Tensor([4, 2, 4])


class FakeModel:
    def __init__(self):
        self.calls = []

    def predict(self, image, imgsz, conf, verbose, iou=0.7, agnostic_nms=False):
        self.calls.append({"size": image.size, "imgsz": imgsz, "conf": conf,
                           "iou": iou, "agnostic_nms": agnostic_nms})
        return [FakeResult()]


def _png_bytes(size=(200, 100), mode="RGB"):
    buffer = io.BytesIO()
    Image.new(mode, size, "white").save(buffer, "PNG")
    return buffer.getvalue()


# ---------- lecture des images ----------

def test_image_valide():
    image = load_image(_png_bytes())
    assert image.mode == "RGB" and image.size == (200, 100)


def test_png_transparent_converti_en_rgb():
    assert load_image(_png_bytes(mode="RGBA")).mode == "RGB"


def test_rotation_exif_appliquee():
    exif = Image.Exif()
    exif[274] = 6                                  # « tourner de 90° »
    buffer = io.BytesIO()
    Image.new("RGB", (200, 100)).save(buffer, "JPEG", exif=exif)
    assert load_image(buffer.getvalue()).size == (100, 200)


@pytest.mark.parametrize("data", [b"", b"ceci n'est pas une image", _png_bytes()[:40]])
def test_fichier_invalide_refuse(data):
    with pytest.raises(InvalidImageError):
        load_image(data)


def test_format_non_accepte():
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buffer, "GIF")
    with pytest.raises(InvalidImageError, match="JPEG, PNG ou WEBP"):
        load_image(buffer.getvalue())


def test_image_trop_lourde(monkeypatch):
    monkeypatch.setattr("core.image_processor.MAX_UPLOAD_BYTES", 100)
    with pytest.raises(InvalidImageError, match="trop lourde"):
        load_image(_png_bytes((300, 300)))


# ---------- détecteur ----------

def test_detections_triees_et_noms_de_classes():
    model = FakeModel()
    detections = Detector(model=model).detect(Image.new("RGB", (200, 100)), conf=0.3)
    assert [d.category for d in detections] == ["metal", "plastic", "plastic"]
    assert [d.confidence for d in detections] == sorted(
        [d.confidence for d in detections], reverse=True)
    assert model.calls == [{"size": (200, 100), "imgsz": 1024, "conf": 0.3,
                            "iou": 0.5, "agnostic_nms": True}]


def test_analyse_resume():
    result = Detector(model=FakeModel()).analyse(Image.new("RGB", (200, 100)))
    assert result["count"] == 3
    assert result["summary"] == {"metal": 1, "plastic": 2}
    assert (result["width"], result["height"]) == (200, 100)
    assert result["detections"][0]["bbox"] == {"x1": 5.0, "y1": 5.0, "x2": 50.0, "y2": 50.0}


def test_modele_absent_donne_une_erreur_claire(tmp_path):
    with pytest.raises(FileNotFoundError, match="best.pt"):
        Detector(weights=tmp_path / "absent.pt").detect(Image.new("RGB", (10, 10)))


# ---------- route /api/detect ----------

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(routes, "_detector", Detector(model=FakeModel()))
    return TestClient(app)


def _post(client, data, name="photo.png", **params):
    return client.post("/api/detect", params=params,
                       files={"file": (name, data, "image/png")})


def test_route_detect_ok(client):
    response = _post(client, _png_bytes(), confidence=0.5)
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "photo.png"
    assert body["confidence_threshold"] == 0.5
    assert body["count"] == 3


def test_route_seuil_hors_limites(client):
    assert _post(client, _png_bytes(), confidence=2).status_code == 422


def test_route_fichier_non_image(client):
    response = _post(client, b"texte", name="faux.png")
    assert response.status_code == 400
    assert "image" in response.json()["detail"]


def test_route_modele_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(routes, "_detector", Detector(weights=tmp_path / "x.pt"))
    response = _post(TestClient(app), _png_bytes())
    assert response.status_code == 503


# ---------- route /api/analyses/detect (avec base de données) ----------

@pytest.fixture
def stored_client(monkeypatch, tmp_path):
    """Client dont la base et le dossier uploads sont temporaires."""
    from database import db_manager

    monkeypatch.setattr(db_manager, "DATABASE_DIR", tmp_path)
    monkeypatch.setattr(db_manager, "DATABASE_PATH", tmp_path / "test.db")
    monkeypatch.setattr(routes, "BASE_DIR", tmp_path)
    monkeypatch.setattr(routes, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(routes, "_detector", Detector(model=FakeModel()))
    db_manager.init_db()
    return TestClient(app), tmp_path


def _post_analysis(client, data, name="photo.png", **params):
    return client.post("/api/analyses/detect", params=params,
                       files={"file": (name, data, "image/png")})


def test_analyse_enregistree_dans_l_historique_et_les_statistiques(stored_client):
    client, tmp_path = stored_client
    response = _post_analysis(client, _png_bytes())
    assert response.status_code == 200
    body = response.json()
    assert body["analysis_id"] == 1 and body["count"] == 3

    history = client.get("/api/analyses").json()["analyses"]
    assert len(history) == 1
    assert history[0]["status"] == "completed"
    assert history[0]["objects_count"] == 3
    assert history[0]["image_filename"] == "photo.png"

    stats = client.get("/api/statistics").json()
    assert stats["total_objects"] == 3
    per_category = {c["name"]: c["total"] for c in stats["categories"]}
    assert per_category["plastic"] == 2 and per_category["metal"] == 1

    saved = list((tmp_path / "uploads").glob("*.png"))
    assert len(saved) == 1


def test_image_invalide_n_enregistre_rien(stored_client):
    client, tmp_path = stored_client
    assert _post_analysis(client, b"texte", name="faux.png").status_code == 400
    assert client.get("/api/analyses").json()["analyses"] == []
    assert not (tmp_path / "uploads").exists()


def test_modele_absent_n_enregistre_rien(stored_client, monkeypatch):
    client, tmp_path = stored_client
    monkeypatch.setattr(routes, "_detector", Detector(weights=tmp_path / "x.pt"))
    assert _post_analysis(client, _png_bytes()).status_code == 503
    assert client.get("/api/analyses").json()["analyses"] == []
    assert not (tmp_path / "uploads").exists()


def test_echec_base_supprime_le_fichier(stored_client, monkeypatch):
    client, tmp_path = stored_client

    def broken(**kwargs):
        raise RuntimeError("base indisponible")

    monkeypatch.setattr(routes, "save_analysis", broken)
    with pytest.raises(RuntimeError):
        _post_analysis(client, _png_bytes())
    assert list((tmp_path / "uploads").glob("*")) == []


# ---------- état du modèle ----------

def test_sante_indique_l_etat_du_modele(monkeypatch, tmp_path):
    client = TestClient(app)
    monkeypatch.setattr(routes, "_detector", Detector(model=FakeModel()))
    assert client.get("/api/health").json()["model"] == "ready"

    monkeypatch.setattr(routes, "_detector", Detector(weights=tmp_path / "absent.pt"))
    assert client.get("/api/health").json()["model"] == "missing"

    (tmp_path / "present.pt").write_bytes(b"x")
    monkeypatch.setattr(routes, "_detector", Detector(weights=tmp_path / "present.pt"))
    assert client.get("/api/health").json()["model"] == "idle"


# ---------- robustesse de la lecture d'image face à ultralytics ----------

def test_non_image_refusee_sans_ouvrir_le_fichier(monkeypatch):
    """Ultralytics remplace Image.open ; un texte ne doit jamais l'atteindre."""
    def boom(*args, **kwargs):
        raise AssertionError("Image.open ne doit pas être appelé")

    monkeypatch.setattr("core.image_processor._open", boom)
    with pytest.raises(InvalidImageError, match="JPEG, PNG ou WEBP"):
        load_image(b"ceci n'est pas une image")


def test_png_tronque_avec_bonne_signature_refuse():
    with pytest.raises(InvalidImageError):
        load_image(_png_bytes()[:30])


def test_erreur_inattendue_a_l_ouverture_donne_400_pas_500(monkeypatch):
    def broken(*args, **kwargs):
        raise ModuleNotFoundError("pi_heif")

    monkeypatch.setattr("core.image_processor._open", broken)
    with pytest.raises(InvalidImageError):
        load_image(_png_bytes())


def test_boite_geante_peu_sure_retiree_mais_pas_les_autres():
    from core.detector import Detection, drop_oversized_boxes

    boxes = [
        Detection("plastic", 0.32, 0, 0, 1000, 1000),    # toute l'image, peu sûre -> retirée
        Detection("metal", 0.32, 300, 300, 600, 900),    # objet normal -> gardé
        Detection("glass", 0.90, 0, 0, 990, 990),        # très grande mais sûre -> gardée
    ]
    kept = drop_oversized_boxes(boxes, 1000, 1000)
    assert [d.category for d in kept] == ["metal", "glass"]
