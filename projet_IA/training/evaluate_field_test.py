"""Phase 7 : calcule les résultats de la grille de test (field_test/grille.csv).

Usage : python training/evaluate_field_test.py [field_test/grille.csv]

Colonnes utilisées : verite (cardboard, glass, metal, paper, plastic, trash, none),
scene, nb_objets, detecteur_categories, detecteur_dominante, classifieur,
temps_detection_s. Les lignes sans `verite` sont ignorées.
"""

from __future__ import annotations

import csv
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
NAMES = {"cardboard": "Carton", "glass": "Verre", "metal": "Métal", "paper": "Papier",
         "plastic": "Plastique", "trash": "Déchets divers", "none": "Aucun déchet"}


def _detected_categories(row: dict) -> set[str]:
    return {part.split(":")[0] for part in (row.get("detecteur_categories") or "").split(";")
            if part}


def _to_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _rate(hits: int, total: int) -> float | None:
    return hits / total if total else None


def evaluate(rows: list[dict]) -> dict:
    """Calcule les mesures à partir des lignes de la grille (listes de dict)."""
    labelled = [row for row in rows if (row.get("verite") or "").strip()]
    waste = [row for row in labelled if row["verite"] in CLASSES]
    no_waste = [row for row in labelled if row["verite"] == "none"]

    # classifieur : une catégorie pour toute l'image
    classified = [row for row in waste if row.get("classifieur")]
    confusion: dict[str, Counter] = defaultdict(Counter)
    for row in classified:
        confusion[row["verite"]][row["classifieur"]] += 1
    cls_hits = sum(1 for row in classified if row["classifieur"] == row["verite"])
    per_class = {}
    for name in CLASSES:
        total = sum(confusion[name].values())
        if total:
            per_class[name] = {"n": total, "recall": confusion[name][name] / total}

    # détecteur : la bonne catégorie est-elle trouvée / dominante ?
    det_found = sum(1 for row in waste if row["verite"] in _detected_categories(row))
    det_dominant = sum(1 for row in waste if row.get("detecteur_dominante") == row["verite"])
    false_alarms = sum(1 for row in no_waste if _to_float(row.get("nb_objets")) or 0)

    # par type de scène (exactitude du classifieur et détection de la bonne catégorie)
    by_scene = {}
    for scene in sorted({(row.get("scene") or "").strip() for row in waste} - {""}):
        group = [row for row in waste if (row.get("scene") or "").strip() == scene]
        graded = [row for row in group if row.get("classifieur")]
        by_scene[scene] = {
            "n": len(group),
            "classifier_accuracy": _rate(
                sum(1 for row in graded if row["classifieur"] == row["verite"]), len(graded)),
            "detector_found": _rate(
                sum(1 for row in group if row["verite"] in _detected_categories(row)),
                len(group)),
        }

    times = [t for t in (_to_float(row.get("temps_detection_s")) for row in rows)
             if t is not None]
    errors = [row for row in rows if (row.get("remarque") or "").startswith("erreur")]

    return {
        "photos": len(rows), "labelled": len(labelled), "waste": len(waste),
        "no_waste": len(no_waste), "errors": len(errors),
        "classifier": {"n": len(classified), "accuracy": _rate(cls_hits, len(classified)),
                       "per_class": per_class,
                       "confusion": {k: dict(v) for k, v in confusion.items()}},
        "detector": {"found": _rate(det_found, len(waste)),
                     "dominant": _rate(det_dominant, len(waste)),
                     "false_alarms": false_alarms, "no_waste_n": len(no_waste)},
        "by_scene": by_scene,
        "time": ({"mean": statistics.mean(times), "median": statistics.median(times),
                  "max": max(times), "n": len(times)} if times else None),
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f} %"


def format_report(result: dict) -> str:
    """Rapport en Markdown, prêt à coller dans le rapport de projet."""
    lines = ["# Résultats du test sur photos réelles", ""]
    lines.append(f"- Photos : {result['photos']} (annotées : {result['labelled']}, "
                 f"dont {result['waste']} avec déchets et {result['no_waste']} sans)")
    if result["errors"]:
        lines.append(f"- Photos en erreur : {result['errors']}")
    cls = result["classifier"]
    det = result["detector"]
    lines += ["", "## Classifieur (catégorie de l'image entière)", "",
              f"Exactitude : **{_pct(cls['accuracy'])}** sur {cls['n']} photos", ""]
    if cls["per_class"]:
        lines += ["| Classe réelle | Photos | Bien classées |", "|---|---|---|"]
        for name, stats in cls["per_class"].items():
            lines.append(f"| {NAMES[name]} | {stats['n']} | {_pct(stats['recall'])} |")
    confusions = [(real, pred, n) for real, row in cls["confusion"].items()
                  for pred, n in row.items() if pred != real]
    if confusions:
        lines += ["", "Confusions les plus fréquentes :", ""]
        for real, pred, n in sorted(confusions, key=lambda item: -item[2])[:5]:
            lines.append(f"- {NAMES[real]} prise pour {NAMES.get(pred, pred)} : {n} fois")
    lines += ["", "## Détecteur (boîtes)", "",
              f"- La bonne catégorie est trouvée dans l'image : **{_pct(det['found'])}**",
              f"- La bonne catégorie est la plus fréquente : **{_pct(det['dominant'])}**"]
    if det["no_waste_n"]:
        lines.append(f"- Fausses alertes sur photos sans déchet : "
                     f"{det['false_alarms']} sur {det['no_waste_n']}")
    if result["by_scene"]:
        lines += ["", "## Par type de scène", "",
                  "| Scène | Photos | Classifieur | Détecteur (catégorie trouvée) |",
                  "|---|---|---|---|"]
        for scene, stats in result["by_scene"].items():
            lines.append(f"| {scene} | {stats['n']} | {_pct(stats['classifier_accuracy'])} "
                         f"| {_pct(stats['detector_found'])} |")
    if result["time"]:
        t = result["time"]
        lines += ["", "## Temps de détection", "",
                  f"Moyenne {t['mean']:.2f} s · médiane {t['median']:.2f} s · "
                  f"maximum {t['max']:.2f} s ({t['n']} photos)"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    path = Path(args[0]) if args else Path("field_test/grille.csv")
    if not path.is_file():
        print(f"Grille introuvable : {path}", file=sys.stderr)
        return 1
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    result = evaluate(rows)
    if not result["labelled"]:
        print("Aucune photo annotée : remplis la colonne `verite` de la grille.",
              file=sys.stderr)
        return 1
    report = format_report(result)
    print(report)
    out = path.with_name("resultats.md")
    out.write_text(report, encoding="utf-8")
    print(f"Rapport enregistré dans {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
