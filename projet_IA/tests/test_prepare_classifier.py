"""Tests de la préparation et de l'évaluation du classifieur (sans torch)."""

import json

import pytest
from PIL import Image

from training.evaluate_classifier import classification_report
from training.prepare_classifier_dataset import (CLASSES, collect_images,
                                                  main, split_files)


def _make_dataset(root, per_class=20):
    for name in CLASSES:
        (root / name).mkdir(parents=True)
        for i in range(per_class):
            # couleur différente à chaque fichier : pas de faux doublons
            Image.new("RGB", (32, 24), (i * 5 % 256, CLASSES.index(name) * 40, i)).save(
                root / name / f"{name}{i}.jpg")


def test_collecte_simple(tmp_path):
    _make_dataset(tmp_path)
    images, issues = collect_images(tmp_path)
    assert all(len(images[name]) == 20 for name in CLASSES)
    assert not any(issues.values())


def test_dossier_de_classe_manquant(tmp_path):
    _make_dataset(tmp_path)
    (tmp_path / "glass" / "glass0.jpg").unlink()
    import shutil
    shutil.rmtree(tmp_path / "metal")
    with pytest.raises(ValueError, match="metal"):
        collect_images(tmp_path)


def test_fichier_illisible_ecarte(tmp_path):
    _make_dataset(tmp_path)
    (tmp_path / "paper" / "casse.jpg").write_bytes(b"pas une image")
    images, issues = collect_images(tmp_path)
    assert len(images["paper"]) == 20
    assert len(issues["illisibles"]) == 1


def test_doublon_dans_la_meme_classe_garde_une_copie(tmp_path):
    _make_dataset(tmp_path)
    source = tmp_path / "paper" / "paper0.jpg"
    (tmp_path / "paper" / "copie.jpg").write_bytes(source.read_bytes())
    images, issues = collect_images(tmp_path)
    assert len(images["paper"]) == 20
    assert len(issues["doublons"]) == 1


def test_meme_image_dans_deux_classes_est_ecartee_partout(tmp_path):
    _make_dataset(tmp_path)
    (tmp_path / "metal" / "intrus.jpg").write_bytes(
        (tmp_path / "glass" / "glass0.jpg").read_bytes())
    images, issues = collect_images(tmp_path)
    assert len(images["glass"]) == 19 and len(images["metal"]) == 20
    assert len(issues["conflits_de_classe"]) == 1


def test_split_sans_fuite_et_reproductible(tmp_path):
    files = [tmp_path / f"{i}.jpg" for i in range(100)]
    first = split_files(files, 0.15, 0.15, seed=42)
    second = split_files(files, 0.15, 0.15, seed=42)
    assert first == second
    assert {k: len(v) for k, v in first.items()} == {"train": 70, "val": 15, "test": 15}
    everything = [f for part in first.values() for f in part]
    assert len(everything) == len(set(everything)) == 100


def test_split_classe_trop_petite(tmp_path):
    with pytest.raises(ValueError):
        split_files([tmp_path / "a.jpg", tmp_path / "b.jpg"], 0.15, 0.15, seed=1)


def test_pipeline_complet(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    _make_dataset(raw, per_class=20)
    assert main(["--input", str(raw), "--output", str(out)]) == 0
    for split in ("train", "val", "test"):
        for name in CLASSES:
            assert any((out / split / name).glob("*.jpg"))
    stats = json.loads((out / "stats.json").read_text())
    assert sum(sum(c.values()) for c in stats["counts"].values()) == 120


# ---------- métriques ----------

def test_rapport_parfait():
    y = ["glass", "metal", "plastic", "paper"]
    report = classification_report(y, y)
    assert report["accuracy"] == 1.0
    assert report["per_class"]["glass"]["f1"] == 1.0


def test_rapport_avec_erreurs():
    y_true = ["glass", "glass", "metal", "metal"]
    y_pred = ["glass", "metal", "metal", "metal"]
    report = classification_report(y_true, y_pred)
    assert report["accuracy"] == 0.75
    glass, metal = report["per_class"]["glass"], report["per_class"]["metal"]
    assert (glass["precision"], glass["recall"]) == (1.0, 0.5)
    assert (metal["precision"], metal["recall"]) == (pytest.approx(0.6667, abs=1e-4), 1.0)
    # ligne = vraie classe, colonne = prédite : 1 verre pris pour du métal
    assert report["confusion_matrix"][1][2] == 1


def test_rapport_listes_incoherentes():
    with pytest.raises(ValueError):
        classification_report(["glass"], [])
