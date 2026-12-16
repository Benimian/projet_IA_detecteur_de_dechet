"""Tests de la préparation du dataset (conversion COCO -> YOLO)."""

import json

import pytest
from PIL import Image

from training.prepare_dataset import (
    DEFAULT_MAPPING,
    check_mapping_coverage,
    coco_bbox_to_yolo,
    load_image_matching_annotations,
    load_mapping,
    main,
    stratified_split,
)

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


# ---------- boîtes COCO -> YOLO ----------

def test_bbox_centre_et_taille_normalises():
    # boîte de 100x50 en (200, 100) dans une image 1000x500
    x, y, w, h = coco_bbox_to_yolo([200, 100, 100, 50], 1000, 500)
    assert x == pytest.approx(0.25)   # centre x = 250 / 1000
    assert y == pytest.approx(0.25)   # centre y = 125 / 500
    assert w == pytest.approx(0.10)
    assert h == pytest.approx(0.10)


def test_bbox_debordant_est_recadree():
    x, y, w, h = coco_bbox_to_yolo([-20, 450, 100, 100], 1000, 500)
    # visible : x de 0 à 80, y de 450 à 500
    assert (x, y) == pytest.approx((0.04, 0.95))
    assert (w, h) == pytest.approx((0.08, 0.10))
    assert all(0 <= v <= 1 for v in (x, y, w, h))


def test_bbox_trop_petite_est_ignoree():
    assert coco_bbox_to_yolo([10, 10, 1, 50], 1000, 500, min_px=2) is None


# ---------- table de correspondance ----------

def test_table_de_correspondance_valide():
    classes, mapping = load_mapping(DEFAULT_MAPPING)
    assert classes == CLASSES
    assert len(mapping) == 60
    assert set(mapping.values()) <= set(CLASSES)


def test_categorie_sans_regle_leve_une_erreur():
    _, mapping = load_mapping(DEFAULT_MAPPING)
    with pytest.raises(ValueError, match="sans règle"):
        check_mapping_coverage(["Categorie inventee"], mapping)


def test_classe_inconnue_dans_la_table(tmp_path):
    bad = tmp_path / "map.json"
    bad.write_text(json.dumps({"classes": ["a"], "mapping": {"x": "b"}}))
    with pytest.raises(ValueError, match="Classe inconnue"):
        load_mapping(bad)


def test_canette_n_est_pas_du_verre():
    _, mapping = load_mapping(DEFAULT_MAPPING)
    assert mapping["Drink can"] == "metal"
    assert mapping["Glass bottle"] == "glass"
    assert mapping["Clear plastic bottle"] == "plastic"


# ---------- découpage ----------

def test_split_par_image_sans_fuite_et_reproductible():
    image_classes = {i: {i % 6} for i in range(600)}
    first = stratified_split(image_classes, 0.15, 0.15, seed=42)
    second = stratified_split(image_classes, 0.15, 0.15, seed=42)

    assert first == second                       # même graine = même découpage
    assert set(first) == set(image_classes)      # chaque image dans UN seul ensemble
    counts = {s: list(first.values()).count(s) for s in ("train", "val", "test")}
    assert counts == {"train": 420, "val": 90, "test": 90}


def test_split_garde_les_classes_rares_dans_chaque_ensemble():
    # 100 images de classe 4, 20 de classe 1 (rare)
    image_classes = {i: {4} for i in range(100)}
    image_classes.update({100 + i: {1} for i in range(20)})
    split = stratified_split(image_classes, 0.15, 0.15, seed=1)
    rare = {split[i] for i in range(100, 120)}
    assert rare == {"train", "val", "test"}


# ---------- orientation EXIF ----------

def _image_exif_6(path, size):
    """Image `size` stockée avec l'étiquette EXIF « tourner de 90° »."""
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", size, "red").save(path, exif=exif)


def test_exif_annotations_faites_apres_rotation(tmp_path):
    path = tmp_path / "a.jpg"
    _image_exif_6(path, (200, 100))              # pixels bruts 200x100
    image = load_image_matching_annotations(path, 100, 200)   # JSON : 100x200
    assert image.size == (100, 200)


def test_exif_annotations_faites_avant_rotation(tmp_path):
    path = tmp_path / "b.jpg"
    _image_exif_6(path, (200, 100))
    image = load_image_matching_annotations(path, 200, 100)   # JSON : 200x100
    assert image.size == (200, 100)


def test_taille_incoherente_ecarte_l_image(tmp_path):
    path = tmp_path / "c.jpg"
    Image.new("RGB", (200, 100)).save(path)
    with pytest.raises(ValueError, match="différente du JSON"):
        load_image_matching_annotations(path, 999, 999)


# ---------- chaîne complète sur un mini dataset ----------

def test_pipeline_complet(tmp_path):
    images_dir = tmp_path / "raw"
    (images_dir / "batch_1").mkdir(parents=True)

    all_names = list(json.loads(DEFAULT_MAPPING.read_text())["mapping"])
    categories = [{"id": k, "name": n, "supercategory": "x"}
                  for k, n in enumerate(all_names)]
    glass_id = all_names.index("Glass bottle")
    can_id = all_names.index("Drink can")

    coco_images, anns = [], []
    # 40 images 400x300, chacune avec une bouteille en verre et une canette
    for i in range(40):
        name = f"batch_1/{i:06d}.jpg"
        Image.new("RGB", (400, 300), "gray").save(images_dir / name)
        coco_images.append({"id": i, "width": 400, "height": 300, "file_name": name})
        anns.append({"id": 2 * i, "image_id": i, "category_id": glass_id,
                     "bbox": [40, 30, 80, 60]})
        anns.append({"id": 2 * i + 1, "image_id": i, "category_id": can_id,
                     "bbox": [200, 100, 50, 50]})

    annotation_file = tmp_path / "annotations.json"
    annotation_file.write_text(json.dumps(
        {"images": coco_images, "annotations": anns, "categories": categories}))

    out = tmp_path / "yolo"
    assert main(["--annotations", str(annotation_file),
                 "--images-dir", str(images_dir),
                 "--output", str(out)]) == 0

    assert (out / "data.yaml").is_file()
    yaml_text = (out / "data.yaml").read_text()
    assert "1: glass" in yaml_text and "2: metal" in yaml_text

    for split in ("train", "val", "test"):
        images = {p.stem for p in (out / "images" / split).glob("*.jpg")}
        labels = {p.stem for p in (out / "labels" / split).glob("*.txt")}
        assert images == labels                  # une étiquette par image

    label = next((out / "labels" / "train").glob("*.txt")).read_text().split("\n")
    first = label[0].split()
    assert first[0] == "1"                       # Glass bottle -> glass (id 1)
    assert [float(v) for v in first[1:]] == pytest.approx(
        [(40 + 40) / 400, (30 + 30) / 300, 80 / 400, 60 / 300], abs=1e-5)
    assert label[1].split()[0] == "2"            # Drink can -> metal (id 2)
