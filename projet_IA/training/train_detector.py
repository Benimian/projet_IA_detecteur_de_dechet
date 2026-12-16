"""
ECO VISION - Entraînement du détecteur YOLOv8 (fine-tuning).

À lancer sur Google Colab avec GPU (voir training/colab/).

Exemple :
    python training/train_detector.py \
        --data datasets/processed/taco_yolo/data.yaml \
        --model yolov8n.pt --epochs 100 --imgsz 1024 --batch 16

Le modèle yolov8n.pt est préentraîné sur COCO : on le « spécialise »
(fine-tuning) sur nos six classes de déchets.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", required=True, help="data.yaml du dataset YOLO")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="poids de départ (yolov8n.pt, yolov8s.pt, ...)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1024,
                        help="1024 car les déchets TACO sont petits (640 les rendrait presque invisibles)")
    parser.add_argument("--batch", type=int, default=16,
                        help="mettre 8 en cas d'erreur « CUDA out of memory »")
    parser.add_argument("--patience", type=int, default=25,
                        help="arrêt anticipé si aucune amélioration pendant N époques")
    parser.add_argument("--device", default="0",
                        help="0 = premier GPU, cpu = processeur, mps = puce Apple")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default=str(ROOT / "results" / "runs"),
                        help="dossier où sont écrits les résultats d'entraînement")
    parser.add_argument("--name", default="taco_yolov8n")
    parser.add_argument("--resume", action="store_true",
                        help="reprendre un entraînement interrompu (last.pt)")
    parser.add_argument("--export-to", default=None,
                        help="copie best.pt ici à la fin (ex. models/best.pt)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    from ultralytics import YOLO  # import tardif : le script reste importable sans torch

    run_dir = Path(args.project) / args.name
    last_weights = run_dir / "weights" / "last.pt"

    if args.resume:
        if not last_weights.is_file():
            raise SystemExit(f"Rien à reprendre : {last_weights} n'existe pas.")
        model = YOLO(str(last_weights))
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        model.train(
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
