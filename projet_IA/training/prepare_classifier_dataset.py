"""
ECO VISION - Préparation du dataset de classification (TrashNet).

TrashNet : environ 2500 photos, UNE classe par image (pas de boîtes).
Entrée attendue :   dossier/<classe>/*.jpg   (cardboard, glass, metal, paper, plastic, trash)
Sortie :            sortie/{train,val,test}/<classe>/*.jpg   (format lu par YOLOv8-cls)

Ce que fait le script :
  1. vérifie que chaque image est lisible (les fichiers abîmés sont écartés et signalés) ;
  2. détecte les doublons exacts (même contenu) : sinon une même image pourrait se
     retrouver à la fois dans train et dans test. Une image rangée dans deux classes
     différentes est écartée (étiquette ambiguë) ;
  3. découpe chaque classe séparément en train / val / test (même proportion partout,
     graine fixe = résultat reproductible).

Exemple :
    python training/prepare_classifier_dataset.py \
        --input datasets/raw/trashnet/dataset-resized \
        --output datasets/processed/trashnet_cls
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")


def is_readable(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def file_hash(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def collect_images(root: Path) -> tuple[dict[str, list[Path]], dict]:
    """Liste les images de chaque classe et écarte ce qui fausserait l'entraînement.

    - fichiers illisibles : écartés ;
    - doublon exact dans la MÊME classe : une seule copie est gardée ;
    - même image rangée dans des classes DIFFÉRENTES : toutes les copies sont
      écartées, car on ne sait pas laquelle des étiquettes est la bonne.
    """
    missing = [name for name in CLASSES if not (root / name).is_dir()]
    if missing:
        raise ValueError(f"Dossiers de classes introuvables dans {root} : {missing}")

    issues = {"illisibles": [], "doublons": [], "conflits_de_classe": []}
    by_hash: dict[str, list[tuple[str, Path]]] = {}

    for name in CLASSES:
        for path in sorted((root / name).iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES or path.name.startswith("."):
                continue
            if not is_readable(path):
                issues["illisibles"].append(str(path))
                continue
            by_hash.setdefault(file_hash(path), []).append((name, path))

    images: dict[str, list[Path]] = {name: [] for name in CLASSES}
    for copies in by_hash.values():
        classes_of_copies = {name for name, _ in copies}
        if len(classes_of_copies) > 1:
            issues["conflits_de_classe"].append(
                " = ".join(f"{name}/{path.name}" for name, path in copies))
            continue
        name, first = copies[0]
        images[name].append(first)
        for _, extra in copies[1:]:
            issues["doublons"].append(f"{extra} = {first}")

    for name in CLASSES:
        images[name].sort()
    return images, issues


def split_files(files: list[Path], val_ratio: float, test_ratio: float,
                seed: int) -> dict[str, list[Path]]:
    """Découpe UNE classe en train / val / test (au moins 1 image dans val et test)."""
    if len(files) < 3:
        raise ValueError("Il faut au moins 3 images par classe pour faire un découpage.")
    shuffled = sorted(files)
    random.Random(seed).shuffle(shuffled)

    n_test = max(1, round(len(shuffled) * test_ratio))
    n_val = max(1, round(len(shuffled) * val_ratio))
    return {
        "test": shuffled[:n_test],
        "val": shuffled[n_test:n_test + n_val],
        "train": shuffled[n_test + n_val:],
    }


def prepare(args) -> dict:
    root = Path(args.input)
    output = Path(args.output)

    images, issues = collect_images(root)

    if output.exists():
        shutil.rmtree(output)

    stats = {split: {name: 0 for name in CLASSES} for split in SPLITS}
    for name in CLASSES:
        parts = split_files(images[name], args.val, args.test, args.seed)
        for split, files in parts.items():
            target = output / split / name
            target.mkdir(parents=True, exist_ok=True)
            for path in files:
                shutil.copy2(path, target / path.name)
            stats[split][name] = len(files)

    report = {"issues": issues, "counts": stats, "seed": args.seed}
    (output / "stats.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def print_report(report: dict) -> None:
    counts = report["counts"]
    print(f"\n{'classe':<11}{'train':>7}{'val':>6}{'test':>6}{'total':>7}")
    print("-" * 37)
    for name in CLASSES:
        row = [counts[split][name] for split in SPLITS]
        print(f"{name:<11}{row[0]:>7}{row[1]:>6}{row[2]:>6}{sum(row):>7}")
    totals = [sum(counts[split].values()) for split in SPLITS]
    print("-" * 37)
    print(f"{'TOTAL':<11}{totals[0]:>7}{totals[1]:>6}{totals[2]:>6}{sum(totals):>7}")

    issues = report["issues"]
    print(f"\nImages illisibles écartées : {len(issues['illisibles'])}")
    print(f"Doublons exacts écartés    : {len(issues['doublons'])}")
    print(f"Images dans 2 classes (écartées) : {len(issues['conflits_de_classe'])}")
    for line in issues["illisibles"] + issues["doublons"] + issues["conflits_de_classe"]:
        print("  -", line)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", required=True,
                        help="dossier contenant un sous-dossier par classe")
    parser.add_argument("--output", default=str(ROOT / "datasets" / "processed" / "trashnet_cls"))
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.val + args.test >= 0.9:
        print("Erreur : val + test doivent rester nettement sous 1.", file=sys.stderr)
        return 2
    report = prepare(args)
    print_report(report)
    print(f"\nDataset prêt : {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
