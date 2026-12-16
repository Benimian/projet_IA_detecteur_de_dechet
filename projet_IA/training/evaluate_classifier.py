"""
ECO VISION - Évaluation du classifieur sur des images JAMAIS vues (ensemble test).

Calcule : exactitude (accuracy), précision, rappel et F1 par classe, F1 moyen
et matrice de confusion, puis le temps de prédiction par image.

Exemple :
    python training/evaluate_classifier.py --weights models/classifier.pt \
        --data datasets/processed/trashnet_cls
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def classification_report(y_true: list[str], y_pred: list[str],
                          classes: list[str] = CLASSES) -> dict:
    """Métriques à partir des vraies classes et des classes prédites."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true et y_pred doivent avoir la même taille, non nulle.")

    index = {name: i for i, name in enumerate(classes)}
    matrix = [[0] * len(classes) for _ in classes]   # ligne = vraie classe, colonne = prédite
    for truth, pred in zip(y_true, y_pred):
        matrix[index[truth]][index[pred]] += 1

    per_class = {}
    for name, i in index.items():
        true_positive = matrix[i][i]
        predicted = sum(row[i] for row in matrix)
        actual = sum(matrix[i])
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": round(precision, 4), "recall": round(recall, 4),
                           "f1": round(f1, 4), "support": actual}

    correct = sum(matrix[i][i] for i in range(len(classes)))
    return {
        "accuracy": round(correct / len(y_true), 4),
        "macro_f1": round(sum(c["f1"] for c in per_class.values()) / len(classes), 4),
        "images": len(y_true),
        "per_class": per_class,
        "classes": classes,
        "confusion_matrix": matrix,
    }


def list_test_images(data: Path, split: str) -> list[tuple[Path, str]]:
    items = []
    for name in CLASSES:
        folder = data / split / name
        if not folder.is_dir():
            raise SystemExit(f"Dossier introuvable : {folder}")
        items += [(p, name) for p in sorted(folder.iterdir())
                  if p.suffix.lower() in IMAGE_SUFFIXES]
    if not items:
        raise SystemExit(f"Aucune image dans {data / split}")
    return items


def predict_all(weights: str, paths: list[Path], imgsz: int, device: str):
    from ultralytics import YOLO

    model = YOLO(weights)
    names = model.names
    predictions = []
    start = time.perf_counter()
    for result in model.predict([str(p) for p in paths], imgsz=imgsz, device=device,
                                verbose=False, stream=True):
        predictions.append(names[int(result.probs.top1)])
    elapsed_ms = (time.perf_counter() - start) * 1000 / len(paths)
    return predictions, elapsed_ms


def print_report(report: dict, ms_per_image: float) -> None:
    print(f"\nImages testées : {report['images']}")
    print(f"Exactitude (accuracy) : {report['accuracy']:.3f}")
    print(f"F1 moyen              : {report['macro_f1']:.3f}")
    print(f"Temps par image       : {ms_per_image:.1f} ms\n")

    print(f"{'classe':<11}{'P':>7}{'R':>7}{'F1':>7}{'images':>8}")
    for name, m in report["per_class"].items():
        print(f"{name:<11}{m['precision']:>7.3f}{m['recall']:>7.3f}{m['f1']:>7.3f}{m['support']:>8}")

    print("\nMatrice de confusion (ligne = vraie classe, colonne = prédite)")
    print(f"{'':<11}" + "".join(f"{c[:5]:>7}" for c in report["classes"]))
    for name, row in zip(report["classes"], report["confusion_matrix"]):
        print(f"{name:<11}" + "".join(f"{v:>7}" for v in row))


def save_confusion_png(report: dict, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    matrix = report["confusion_matrix"]
    classes = report["classes"]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap="Greens")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Vraie classe")
    ax.set_title("Matrice de confusion (test)")
    top = max(max(row) for row in matrix) or 1
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, value, ha="center", va="center",
                    color="white" if value > top / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True, help="dossier contenant test/ (et train/, val/)")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", default=str(ROOT / "results" / "evaluation"))
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = list_test_images(Path(args.data), args.split)
    paths = [p for p, _ in items]
    y_true = [name for _, name in items]

    y_pred, ms_per_image = predict_all(args.weights, paths, args.imgsz, args.device)
    report = classification_report(y_true, y_pred)
    report["weights"] = str(args.weights)
    report["split"] = args.split
    report["ms_per_image"] = round(ms_per_image, 1)

    print_report(report, ms_per_image)

    json_path = out_dir / f"evaluation_classifier_{args.split}.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    png_path = out_dir / f"confusion_classifier_{args.split}.png"
    saved_png = save_confusion_png(report, png_path)

    print(f"\nRapport enregistré : {json_path}")
    if saved_png:
        print(f"Matrice enregistrée : {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
