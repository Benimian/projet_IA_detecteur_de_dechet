"""Outils de la phase 7 : nom de fichier, résumé des boîtes, calcul des mesures."""

import csv
from pathlib import Path

from training.evaluate_field_test import evaluate, format_report, main as evaluate_main
from training.run_field_test import guess_labels, summarise_detections


def test_guess_labels_from_filename():
    assert guess_labels("plastic_pile_03.jpg") == ("plastic", "pile")
    assert guess_labels("none_nonwaste_01.png") == ("none", "nonwaste")
    assert guess_labels("glass_01.jpg") == ("glass", "")
    assert guess_labels("IMG_2041.jpg") == ("", "")
    assert guess_labels("7.jpg") == ("", "")


def test_summarise_detections():
    boxes = [{"category": "plastic"}, {"category": "metal"}, {"category": "plastic"}]
    assert summarise_detections(boxes) == ("plastic:2;metal:1", "plastic")
    assert summarise_detections([]) == ("", "")


ROWS = [
    {"photo": "a", "verite": "plastic", "scene": "pile", "nb_objets": "11",
     "detecteur_categories": "plastic:11", "detecteur_dominante": "plastic",
     "classifieur": "plastic", "temps_detection_s": "2.5"},
    {"photo": "b", "verite": "glass", "scene": "pile", "nb_objets": "1",
     "detecteur_categories": "plastic:1", "detecteur_dominante": "plastic",
     "classifieur": "paper", "temps_detection_s": "0.8"},
    {"photo": "c", "verite": "metal", "scene": "isolated", "nb_objets": "1",
     "detecteur_categories": "metal:1", "detecteur_dominante": "metal",
     "classifieur": "metal", "temps_detection_s": "0.8"},
    {"photo": "d", "verite": "none", "scene": "nonwaste", "nb_objets": "2",
     "detecteur_categories": "trash:2", "detecteur_dominante": "trash",
     "classifieur": "trash", "temps_detection_s": "0.7"},
    {"photo": "e", "verite": "", "scene": "", "nb_objets": "0",
     "detecteur_categories": "", "detecteur_dominante": "", "classifieur": "",
     "temps_detection_s": ""},
]


def test_evaluate_metrics():
    result = evaluate(ROWS)
    assert result["labelled"] == 4 and result["waste"] == 3 and result["no_waste"] == 1
    assert abs(result["classifier"]["accuracy"] - 2 / 3) < 1e-9
    assert result["classifier"]["confusion"]["glass"] == {"paper": 1}
    assert abs(result["detector"]["found"] - 2 / 3) < 1e-9
    assert result["detector"]["false_alarms"] == 1
    assert result["by_scene"]["pile"]["classifier_accuracy"] == 0.5
    assert result["by_scene"]["isolated"]["detector_found"] == 1.0
    assert abs(result["time"]["mean"] - (2.5 + 0.8 + 0.8 + 0.7) / 4) < 1e-9


def test_evaluate_handles_empty_and_unlabelled():
    result = evaluate([{"photo": "x", "verite": ""}])
    assert result["labelled"] == 0
    assert result["classifier"]["accuracy"] is None
    assert "n/a" in format_report(result)


def test_report_text_and_cli(tmp_path: Path):
    grid = tmp_path / "grille.csv"
    with grid.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ROWS[0]))
        writer.writeheader()
        writer.writerows(ROWS)
    assert evaluate_main([str(grid)]) == 0
    text = (tmp_path / "resultats.md").read_text(encoding="utf-8")
    assert "Verre prise pour Papier" in text
    assert evaluate_main([str(tmp_path / "absente.csv")]) == 1
