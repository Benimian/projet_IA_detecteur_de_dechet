"""Phase 7 : fait passer un dossier de photos dans l'API et remplit la grille de test.

Usage (le serveur doit tourner : uvicorn backend.main:app) :

    python training/run_field_test.py field_test/photos

Nom des photos (facultatif mais pratique) : <classe>_<scène>_<nom>.jpg
    classe : cardboard, glass, metal, paper, plastic, trash, none (aucun déchet)
    scène  : isolated, pile, dark, cluttered, nonwaste
    ex. : plastic_isolated_01.jpg, glass_pile_02.jpg, none_nonwaste_03.jpg
Sinon, la grille est remplie avec des colonnes `verite` et `scene` vides à compléter
(dans Excel ou un éditeur) avant de lancer evaluate_field_test.py.

Relancer le script conserve les colonnes verite, scene et remarque déjà saisies.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import requests

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
TRUTHS = CLASSES + ["none"]
SCENES = ["isolated", "pile", "dark", "cluttered", "nonwaste"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

COLUMNS = ["photo", "verite", "scene", "nb_objets", "detecteur_categories",
           "detecteur_dominante", "classifieur", "classifieur_proba",
           "temps_detection_s", "temps_total_s", "remarque"]


def guess_labels(filename: str) -> tuple[str, str]:
    """Déduit (vérité, scène) du nom de fichier ; chaînes vides si non reconnu."""
    parts = Path(filename).stem.lower().split("_")
    truth = parts[0] if parts and parts[0] in TRUTHS else ""
    scene = parts[1] if truth and len(parts) > 1 and parts[1] in SCENES else ""
    return truth, scene


def summarise_detections(detections: list[dict]) -> tuple[str, str]:
    """(« plastic:3;metal:1 », catégorie la plus fréquente) ; chaînes vides si rien."""
    if not detections:
        return "", ""
    counts = Counter(item["category"] for item in detections)
    ordered = counts.most_common()
    return ";".join(f"{name}:{n}" for name, n in ordered), ordered[0][0]


def analyse_photo(path: Path, base_url: str, confidence: float | None) -> dict:
    """Appelle /api/detect puis /api/classify ; retourne une ligne de la grille."""
    row = {key: "" for key in COLUMNS}
    row["photo"] = path.name
    params = {"confidence": confidence} if confidence is not None else {}
    started = time.perf_counter()
    try:
        with path.open("rb") as handle:
            detect = requests.post(f"{base_url}/api/detect", params=params,
                                   files={"file": (path.name, handle)}, timeout=300)
        detect.raise_for_status()
        data = detect.json()
        row["nb_objets"] = data["count"]
        row["detecteur_categories"], row["detecteur_dominante"] = summarise_detections(
            data["detections"])
        row["temps_detection_s"] = round(data["inference_ms"] / 1000, 2)

        with path.open("rb") as handle:
            classify = requests.post(f"{base_url}/api/classify",
                                     files={"file": (path.name, handle)}, timeout=300)
        if classify.ok:
            result = classify.json()
            row["classifieur"] = result["category"]
            row["classifieur_proba"] = round(result["probability"], 3)
        else:
            row["remarque"] = f"classifieur indisponible ({classify.status_code})"
    except (requests.RequestException, KeyError, ValueError) as error:
        row["remarque"] = f"erreur : {error}"
    row["temps_total_s"] = round(time.perf_counter() - started, 2)
    return row


def load_existing(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["photo"]: row for row in csv.DictReader(handle)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", type=Path, help="dossier contenant les photos")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--out", type=Path, default=Path("field_test/grille.csv"))
    parser.add_argument("--confidence", type=float, default=None,
                        help="seuil de confiance (défaut : celui du serveur)")
    args = parser.parse_args(argv)

    photos = sorted(p for p in args.photos.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not photos:
        print(f"Aucune photo (jpg, png, webp) dans {args.photos}", file=sys.stderr)
        return 1
    try:
        requests.get(f"{args.url}/api/health", timeout=5).raise_for_status()
    except requests.RequestException:
        print(f"Serveur injoignable sur {args.url}. Lance : uvicorn backend.main:app",
              file=sys.stderr)
        return 1

    previous = load_existing(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, path in enumerate(photos, start=1):
        row = analyse_photo(path, args.url, args.confidence)
        old = previous.get(path.name, {})
        guessed_truth, guessed_scene = guess_labels(path.name)
        row["verite"] = old.get("verite") or guessed_truth
        row["scene"] = old.get("scene") or guessed_scene
        if old.get("remarque") and not row["remarque"]:
            row["remarque"] = old["remarque"]
        rows.append(row)
        print(f"[{index}/{len(photos)}] {path.name}: {row['detecteur_categories'] or '—'} "
              f"| classifieur {row['classifieur'] or '—'} | {row['temps_total_s']} s")

    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    missing = sum(1 for row in rows if not row["verite"])
    print(f"\nGrille écrite dans {args.out}")
    if missing:
        print(f"{missing} photo(s) sans `verite` : complète la colonne avant d'évaluer.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
