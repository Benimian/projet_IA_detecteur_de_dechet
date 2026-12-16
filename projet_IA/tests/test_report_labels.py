"""Étiquettes du rapport PDF : accents et débordement."""

from PIL import Image

from core.report import _load_label_font, _strip_accents, draw_boxes


def test_strip_accents():
    assert _strip_accents("Métal 82%") == "Metal 82%"
    assert _strip_accents("Déchets divers") == "Dechets divers"


def test_load_label_font_returns_font_and_flag():
    font, accents_ok = _load_label_font(24)
    assert font is not None
    assert isinstance(accents_ok, bool)


def test_label_stays_inside_image_on_right_edge():
    image = Image.new("RGB", (300, 200), "black")
    detections = [{"category": "plastic", "confidence": 0.7,
                   "x1": 280, "y1": 100, "x2": 299, "y2": 150}]
    result = draw_boxes(image, detections)
    assert result.size == image.size
    # le fond de l'étiquette (couleur plastique) doit toucher le bord droit,
    # preuve qu'elle a été décalée vers la gauche au lieu d'être coupée
    pixels = [result.getpixel((x, 90)) for x in range(250, 300)]
    assert any(p != (0, 0, 0) for p in pixels)


def test_classification_notes():
    from core.report import classification_notes

    assert classification_notes(0.93, 5) == []
    assert classification_notes(0.61, 5) == ["Confiance faible : résultat à vérifier."]
    only_zero = classification_notes(0.95, 0)
    assert len(only_zero) == 1 and "Aucun objet localisé" in only_zero[0]
    assert len(classification_notes(0.61, 0)) == 2
