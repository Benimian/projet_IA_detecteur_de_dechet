"""
ECO VISION - Entraînement du classifieur d'images (TrashNet).

Complète le détecteur YOLO : au lieu d'entourer chaque objet, ce modèle donne
UNE classe pour toute l'image (cardboard, glass, metal, paper, plastic, trash).

À lancer sur Google Colab avec GPU (voir training/colab/train_classifier_colab.ipynb).

Exemple :
    python training/train_classifier.py \
        --data datasets/processed/trashnet_cls \
        --model yolov8n-cls.pt --epochs 40 --imgsz 224
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", required=True,
                        help="dossier contenant train/ et val/ (voir prepare_classifier_dataset.py)")
    parser.add_argument("--model", default="yolov8n-cls.pt",
                        help="poids de départ (yolov8n-cls.pt, yolov8s-cls.pt, ...)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=32,
                        help="mettre 16 en cas d'erreur « CUDA out of memory »")
    parser.add_argument("--patience", type=int, default=10,
                        help="arrêt anticipé si aucune amélioration pendant N époques")
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default=str(ROOT / "results" / "runs"))
    parser.add_argument("--name", default="trashnet_cls")
    parser.add_argument("--resume", action="store_true",
                        help="reprendre un entraînement interrompu (last.pt)")
    parser.add_argument("--export-to", default=None,
                        help="copie best.pt ici à la fin (ex. models/classifier.pt)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    from ultralytics import YOLO  # import tardif : le script reste importable sans torch

    run_dir = Path(args.project) / args.name
    last_weights = run_dir / "weights" / "last.pt"

    if args.resume:
        if not last_weights.is_file():
            raise SystemExit(f"Rien à reprendre : {last_weights} n'existe pas.")
        YOLO(str(last_weights)).train(resume=True)
    else:
        YOLO(args.model).train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            device=args.device,
            workers=args.workers,
            seed=args.seed,
            project=args.project,
            name=args.name,
            exist_ok=True,
            plots=True,
        )

    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit("Entraînement terminé mais best.pt est introuvable.")

    print(f"\nMeilleurs poids : {best}")
    if args.export_to:
        destination = Path(args.export_to)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, destination)
        print(f"Copiés vers : {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
