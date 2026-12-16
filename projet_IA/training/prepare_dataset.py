"""
ECO VISION - Préparation du dataset TACO pour YOLO.

Ce script :
  1. lit les annotations TACO (format COCO) ;
  2. regroupe les 60 catégories TACO en 6 classes ECO VISION
     grâce à la table training/configs/taco_mapping.json ;
  3. convertit les boîtes COCO (x, y, largeur, hauteur en pixels)
     au format YOLO (classe, centre x, centre y, largeur, hauteur, normalisés) ;
  4. règle le problème d'orientation EXIF des photos ;
  5. réduit les images (les originaux font ~12 millions de pixels) ;
  6. sépare les images en train / val / test (par image, jamais par boîte) ;
  7. écrit data.yaml et un rapport stats.json.

Exemple :
    python training/prepare_dataset.py \
        --annotations /content/TACO/data/annotations.json \
        --images-dir /content/TACO/data \
        --output datasets/processed/taco_yolo
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MAPPING = ROOT / "training" / "configs" / "taco_mapping.json"
DEFAULT_OUTPUT = ROOT / "datasets" / "processed" / "taco_yolo"
SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Table de correspondance
# ---------------------------------------------------------------------------

def load_mapping(path: Path) -> tuple[list[str], dict[str, str]]:
    """Charge la liste des classes ECO VISION et la table TACO -> classe."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    classes = data["classes"]
    mapping = data["mapping"]

    for taco_name, target in mapping.items():
        if target != "ignore" and target not in classes:
            raise ValueError(
                f"Classe inconnue « {target} » pour la catégorie TACO "
                f"« {taco_name} ». Classes valides : {classes} ou « ignore »."
            )
    return classes, mapping


def check_mapping_coverage(taco_names, mapping: dict[str, str]) -> list[str]:
    """
    Vérifie que chaque catégorie TACO a une règle.
    Lève une erreur sinon (on ne devine jamais une correspondance).
    Retourne la liste des règles qui ne correspondent à aucune catégorie.
    """
    taco_names = set(taco_names)
    missing = sorted(taco_names - set(mapping))
    if missing:
        raise ValueError(
            "Catégories TACO sans règle dans le fichier de correspondance : "
            f"{missing}"
        )
    return sorted(set(mapping) - taco_names)


# ---------------------------------------------------------------------------
# Conversion des boîtes
# ---------------------------------------------------------------------------

def coco_bbox_to_yolo(bbox, img_w: int, img_h: int, min_px: float = 2.0):
    """
    COCO : [x_gauche, y_haut, largeur, hauteur] en pixels.
    YOLO : (centre_x, centre_y, largeur, hauteur) entre 0 et 1.

    La boîte est recadrée dans l'image. Retourne None si elle est
    plus petite que min_px pixels (inutilisable pour l'entraînement).
    """
    x, y, w, h = bbox
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(img_w), x + w), min(float(img_h), y + h)

    box_w, box_h = x2 - x1, y2 - y1
    if box_w < min_px or box_h < min_px:
        return None

    return (
        (x1 + x2) / 2 / img_w,
        (y1 + y2) / 2 / img_h,
        box_w / img_w,
        box_h / img_h,
    )


# ---------------------------------------------------------------------------
# Découpage train / val / test
# ---------------------------------------------------------------------------

def stratified_split(
    image_classes: dict[int, set[int]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[int, str]:
    """
    Sépare les IMAGES (jamais les boîtes d'une même image : ce serait une
    fuite de données). Pour garder les classes rares dans chaque ensemble,
    chaque image est rangée selon sa classe la plus rare, puis chaque groupe
    est mélangé et découpé dans les mêmes proportions.
    """
    rng = random.Random(seed)

    images_per_class = Counter()
    for classes in image_classes.values():
        images_per_class.update(classes)

    groups: dict[int, list[int]] = defaultdict(list)
    for image_id, classes in image_classes.items():
        rarest = min(classes, key=lambda c: (images_per_class[c], c))
        groups[rarest].append(image_id)

    split: dict[int, str] = {}
    for key in sorted(groups):
        ids = sorted(groups[key])
        rng.shuffle(ids)
        n_test = round(len(ids) * test_ratio)
        n_val = round(len(ids) * val_ratio)
        for position, image_id in enumerate(ids):
            if position < n_test:
                split[image_id] = "test"
            elif position < n_test + n_val:
                split[image_id] = "val"
            else:
                split[image_id] = "train"
    return split


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def load_image_matching_annotations(path: Path, json_w: int, json_h: int):
    """
    Les photos TACO peuvent porter une rotation EXIF. Selon que les
    annotations ont été faites avant ou après cette rotation, les boîtes
    ne tombent pas au même endroit. On compare donc la taille annoncée
    par le JSON avec la taille de l'image avec et sans rotation, et on
    garde celle qui correspond. Si aucune ne correspond, l'image est
    écartée (jamais de boîtes mal placées dans le dataset).
    """
    with Image.open(path) as image:
        raw = image.copy()
        rotated = ImageOps.exif_transpose(image)

    if rotated.size == (json_w, json_h):
        chosen = rotated
    elif raw.size == (json_w, json_h):
        chosen = raw
    else:
        raise ValueError(
            f"taille {raw.size} / {rotated.size} différente du JSON "
            f"({json_w}, {json_h})"
        )
    return chosen.convert("RGB")


def shrink(image: Image.Image, max_side: int) -> Image.Image:
    """Réduit l'image si son grand côté dépasse max_side (boîtes normalisées : rien à recalculer)."""
    width, height = image.size
    longest = max(width, height)
    if max_side <= 0 or longest <= max_side:
        return image
    scale = max_side / longest
    return image.resize(
        (round(width * scale), round(height * scale)), Image.LANCZOS
    )


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------

def prepare(args) -> dict:
    annotations = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    classes, mapping = load_mapping(args.mapping)

    taco_names = {c["id"]: c["name"] for c in annotations["categories"]}
    unused_rules = check_mapping_coverage(taco_names.values(), mapping)
    if unused_rules:
        print(f"Attention : règles sans catégorie TACO : {unused_rules}")

    class_index = {name: i for i, name in enumerate(classes)}
    images = {img["id"]: img for img in annotations["images"]}

    # image -> liste de (classe, boîte COCO)
    per_image: dict[int, list[tuple[int, list]]] = defaultdict(list)
    skipped = Counter()
    for ann in annotations["annotations"]:
        target = mapping[taco_names[ann["category_id"]]]
        if target == "ignore":
            skipped["boîtes de catégories ignorées"] += 1
            continue
        per_image[ann["image_id"]].append((class_index[target], ann["bbox"]))

    skipped["images sans aucune annotation retenue"] = sum(
        1 for image_id in images if image_id not in per_image
    )

    # Le découpage est calculé AVANT de regarder quelles images sont
    # téléchargées : ainsi, relancer le script après un téléchargement
    # incomplet ne change pas la répartition.
    image_classes = {
        image_id: {cls for cls, _ in boxes}
        for image_id, boxes in per_image.items()
    }
    split_of = stratified_split(
        image_classes, args.val, args.test, args.seed
    )

    output = Path(args.output)
    for sub in ("images", "labels"):
        shutil.rmtree(output / sub, ignore_errors=True)
    for split in SPLITS:
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    images_dir = Path(args.images_dir)
    box_count = {s: Counter() for s in SPLITS}
    image_count = {s: Counter() for s in SPLITS}
    problems: list[str] = []

    for image_id in sorted(per_image):
        info = images[image_id]
        source = images_dir / info["file_name"]
        split = split_of[image_id]

        if not source.is_file():
            skipped["images introuvables (non téléchargées)"] += 1
            continue

        try:
            picture = load_image_matching_annotations(
                source, info["width"], info["height"]
            )
        except Exception as error:  # image corrompue ou taille incohérente
            skipped["images écartées (taille/EXIF/corrompue)"] += 1
            problems.append(f"{info['file_name']}: {error}")
            continue

        lines = []
        kept_classes = set()
        for cls, bbox in per_image[image_id]:
            yolo = coco_bbox_to_yolo(
                bbox, info["width"], info["height"], args.min_box_px
            )
            if yolo is None:
                skipped["boîtes trop petites (< min-box-px)"] += 1
                continue
            lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in yolo))
            box_count[split][classes[cls]] += 1
            kept_classes.add(cls)

        if not lines:
            skipped["images sans boîte exploitable"] += 1
            continue

        stem = info["file_name"].replace("/", "_").rsplit(".", 1)[0]
        shrink(picture, args.max_side).save(
            output / "images" / split / f"{stem}.jpg", quality=95
        )
        (output / "labels" / split / f"{stem}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        for cls in kept_classes:
            image_count[split][classes[cls]] += 1

    # data.yaml lu par Ultralytics
    yaml_lines = [
        f"path: {output.resolve()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(classes)]
    (output / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    n_images = {
        s: len(list((output / "images" / s).glob("*.jpg"))) for s in SPLITS
    }
    report = {
        "classes": classes,
        "seed": args.seed,
        "max_side": args.max_side,
        "images_par_ensemble": n_images,
        "boites_par_ensemble_et_classe": {s: dict(box_count[s]) for s in SPLITS},
        "images_par_ensemble_et_classe": {s: dict(image_count[s]) for s in SPLITS},
        "ecarts": dict(skipped),
        "images_problematiques": problems[:50],
        "table_de_correspondance": mapping,
    }
    (output / "stats.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def print_report(report: dict) -> None:
    classes = report["classes"]
    print("\nImages par ensemble :", report["images_par_ensemble"])
    print(f"\n{'classe':<11}" + "".join(f"{s:>16}" for s in SPLITS))
    print(f"{'':<11}" + "".join(f"{'boîtes / images':>16}" for _ in SPLITS))
    for name in classes:
        row = f"{name:<11}"
        for split in SPLITS:
            boxes = report["boites_par_ensemble_et_classe"][split].get(name, 0)
            imgs = report["images_par_ensemble_et_classe"][split].get(name, 0)
            row += f"{f'{boxes} / {imgs}':>16}"
        print(row)

    if report["ecarts"]:
        print("\nÉcarts (éléments non utilisés) :")
        for reason, count in report["ecarts"].items():
            if count:
                print(f"  - {reason} : {count}")
    if report["images_problematiques"]:
        print("\nExemples d'images écartées :")
        for line in report["images_problematiques"][:5]:
            print("  ", line)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--annotations", required=True, help="annotations.json de TACO")
    parser.add_argument("--images-dir", required=True,
                        help="dossier contenant batch_1/, batch_2/, ...")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--mapping", default=str(DEFAULT_MAPPING))
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-side", type=int, default=1280,
                        help="réduit les images à ce grand côté (0 = ne pas réduire)")
    parser.add_argument("--min-box-px", type=float, default=2.0,
                        help="ignore les boîtes plus petites que ça (en pixels d'origine)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not 0 <= args.val + args.test < 1:
        print("val + test doit être inférieur à 1.", file=sys.stderr)
        return 1
    report = prepare(args)
    print_report(report)
    print(f"\nDataset prêt : {Path(args.output) / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
