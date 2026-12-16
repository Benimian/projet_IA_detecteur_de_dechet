"""
ECO VISION - Évaluation scientifique d'un ou plusieurs modèles.

Mesure, sur des images JAMAIS vues pendant l'entraînement (ensemble test) :
précision, rappel, F1, mAP@50, mAP@50-95 et temps d'inférence,
au global et pour chaque classe.

Exemples :
    python training/evaluate.py --weights models/best.pt \
        --data datasets/processed/taco_yolo/data.yaml

    # comparer deux modèles (ex. yolov8n et yolov8s) :
    python training/evaluate.py --weights runs/n/weights/best.pt runs/s/weights/best.pt \
        --data datasets/processed/taco_yolo/data.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def f1_score(precision: float, recall: float) -> float:
    """Moyenne harmonique de la précision et du rappel."""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate_weights(weights: str, data: str, split: str, imgsz: int,
                     device: str, out_dir: Path) -> dict:
    from ultralytics import YOLO

    model = YOLO(weights)
    metrics = model.val(
        data=data,
        split=split,
        imgsz=imgsz,
        device=device,
        plots=True,
        project=str(out_dir),
        name=Path(weights).parent.parent.name or "eval",
        exist_ok=True,
    )

    box = metrics.box
    precision, recall = float(box.mp), float(box.mr)

    per_class = {}
    for position, class_id in enumerate(box.ap_class_index):
        p, r = float(box.p[position]), float(box.r[position])
        per_class[model.names[int(class_id)]] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1_score(p, r), 4),
            "mAP50": round(float(box.ap50[position]), 4),
            "mAP50-95": round(float(box.ap[position]), 4),
        }

    return {
        "weights": str(weights),
        "split": split,
        "imgsz": imgsz,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1_score(precision, recall), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50-95": round(float(box.map), 4),
        "inference_ms_per_image": round(float(metrics.speed["inference"]), 1),
        "per_class": per_class,
    }


def print_comparison(results: list[dict]) -> None:
    header = f"{'modèle':<38}{'P':>7}{'R':>7}{'F1':>7}{'mAP50':>8}{'mAP50-95':>10}{'ms/img':>8}"
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        print(f"{r['weights'][-36:]:<38}{r['precision']:>7.3f}{r['recall']:>7.3f}"
              f"{r['f1']:>7.3f}{r['mAP50']:>8.3f}{r['mAP50-95']:>10.3f}"
              f"{r['inference_ms_per_image']:>8.1f}")

    for r in results:
        print(f"\nPar classe — {r['weights']}")
        print(f"{'classe':<11}{'P':>7}{'R':>7}{'F1':>7}{'mAP50':>8}{'mAP50-95':>10}")
        for name, m in r["per_class"].items():
            print(f"{name:<11}{m['precision']:>7.3f}{m['recall']:>7.3f}"
                  f"{m['f1']:>7.3f}{m['mAP50']:>8.3f}{m['mAP50-95']:>10.3f}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", nargs="+", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"],
                        help="test = images jamais vues (à utiliser pour les résultats finaux)")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", default=str(ROOT / "results" / "evaluation"))
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = [
        evaluate_weights(w, args.data, args.split, args.imgsz, args.device, out_dir)
        for w in args.weights
    ]
    print_comparison(results)

    report = out_dir / f"evaluation_{args.split}.json"
    report.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRapport enregistré : {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
