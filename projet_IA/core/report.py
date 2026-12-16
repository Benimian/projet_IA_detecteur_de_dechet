"""Rapport PDF d'une analyse ECO VISION."""

from __future__ import annotations

import io
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image as PdfImage, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from config import CLASSIFIER_MIN_CONFIDENCE
from core.image_processor import InvalidImageError, load_image

# mêmes couleurs que la charte graphique (frontend/css/style.css)
CATEGORY_COLORS = {
    "cardboard": "#B5762F",
    "glass": "#14857F",
    "metal": "#4F6A93",
    "paper": "#C9A400",
    "plastic": "#D9552B",
    "trash": "#6B7280",
}
CATEGORY_NAMES = {
    "cardboard": "Carton",
    "glass": "Verre",
    "metal": "Métal",
    "paper": "Papier",
    "plastic": "Plastique",
    "trash": "Déchets divers",
}

INK = colors.HexColor("#10261E")
GREEN = colors.HexColor("#1F7A4D")
PAPER = colors.HexColor("#F4F1E8")
LINE = colors.HexColor("#D9D4C3")
MAX_IMAGE_SIDE = 1600


def classification_notes(probability: float, detections_count: int) -> list[str]:
    """Avertissements à afficher sous la classification de l'image entière."""
    notes = []
    if probability < CLASSIFIER_MIN_CONFIDENCE:
        notes.append("Confiance faible : résultat à vérifier.")
    if detections_count == 0:
        notes.append("Aucun objet localisé : la catégorie décrit l'image entière "
                     "et peut être imprécise.")
    return notes


def _name(category: str) -> str:
    return CATEGORY_NAMES.get(category, category)


_FONT_CANDIDATES = (
    "/System/Library/Fonts/Helvetica.ttc",                      # macOS
    "/System/Library/Fonts/Supplemental/Arial.ttf",             # macOS
    "/Library/Fonts/Arial.ttf",                                 # macOS
    "C:/Windows/Fonts/arial.ttf",                               # Windows
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",          # Linux
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "DejaVuSans.ttf",
    "Arial.ttf",
)


def _supports_accents(font: ImageFont.FreeTypeFont) -> bool:
    """Vrai si la police dessine « é » autrement que par le carré « manquant »."""
    try:
        accent, missing = font.getmask("\u00e9"), font.getmask("\u2610")
        return accent.size != missing.size or bytes(accent) != bytes(missing)
    except Exception:
        return False


def _load_label_font(size: int):
    """Police des étiquettes : une police système avec accents si possible.

    Retourne (police, accents_ok). Sans police adaptée, les accents sont retirés
    des étiquettes pour ne pas afficher de carrés.
    """
    for path in _FONT_CANDIDATES:
        try:
            font = ImageFont.truetype(path, size)
        except OSError:
            continue
        if _supports_accents(font):
            return font, True
    font = ImageFont.load_default(size=size)
    return font, _supports_accents(font)


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text)
                   if unicodedata.category(c) != "Mn")


def draw_boxes(image: Image.Image, detections: list[dict]) -> Image.Image:
    """Dessine les boîtes et leurs étiquettes sur une copie de l'image."""
    picture = image.convert("RGB").copy()
    draw = ImageDraw.Draw(picture)
    width = picture.width

    line_width = max(4, width // 200)
    font, accents_ok = _load_label_font(max(18, width // 28))

    # de la moins sûre à la plus sûre : l'étiquette la plus fiable reste visible
    for item in sorted(detections, key=lambda d: d["confidence"]):
        x1, y1, x2, y2 = item["x1"], item["y1"], item["x2"], item["y2"]
        if None in (x1, y1, x2, y2):
            continue
        color = CATEGORY_COLORS.get(item["category"], "#6B7280")
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        label = f"{_name(item['category'])} {round(item['confidence'] * 100)}%"
        if not accents_ok:
            label = _strip_accents(label)
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        pad = max(4, line_width * 2)
        box_w, box_h = right - left + pad * 2, bottom - top + pad * 2
        label_y = y1 - box_h if y1 - box_h >= 0 else y1
        # l'étiquette ne doit pas dépasser du bord droit de l'image
        label_x = max(0, min(x1, picture.width - box_w))
        draw.rectangle([label_x, label_y, label_x + box_w, label_y + box_h], fill=color)
        draw.text((label_x + pad - left, label_y + pad - top), label, fill="white", font=font)
    return picture


def _annotated_image_flowable(analysis: dict, image_path: Path | None, max_width: float):
    """Image annotée prête pour le PDF, ou None si le fichier n'est plus disponible."""
    if image_path is None or not image_path.is_file():
        return None
    try:
        image = load_image(image_path.read_bytes())
    except (InvalidImageError, OSError):
        return None

    annotated = draw_boxes(image, analysis["detections"])
    annotated.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))

    buffer = io.BytesIO()
    annotated.save(buffer, "JPEG", quality=85)
    buffer.seek(0)

    ratio = annotated.height / annotated.width
    height = min(max_width * ratio, 120 * mm)       # image haute : on limite sa hauteur
    return PdfImage(buffer, width=height / ratio, height=height)


def _format_date(value: str | None) -> str:
    if not value:
        return "-"
    try:
        return datetime.fromisoformat(value).strftime("%d/%m/%Y %H:%M") + " (UTC)"
    except ValueError:
        return value


def _footer(canvas, document):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#5C6B64"))
    canvas.drawString(20 * mm, 10 * mm, "ECO VISION - Rapport généré automatiquement")
    canvas.drawRightString(A4[0] - 20 * mm, 10 * mm, f"Page {document.page}")
    canvas.restoreState()


def build_report(analysis: dict, image_path: Path | None = None) -> bytes:
    """Construit le PDF d'une analyse (dictionnaire renvoyé par get_analysis)."""
    styles = getSampleStyleSheet()
    title = ParagraphStyle("title", parent=styles["Title"], fontName="Helvetica-Bold",
                           fontSize=22, textColor=INK, alignment=0, spaceAfter=2)
    kicker = ParagraphStyle("kicker", parent=styles["Normal"], fontName="Helvetica-Bold",
                            fontSize=9, textColor=GREEN, spaceAfter=2)
    heading = ParagraphStyle("heading", parent=styles["Heading2"], fontName="Helvetica-Bold",
                             fontSize=13, textColor=INK, spaceBefore=14, spaceAfter=6,
                             keepWithNext=1)
    body = ParagraphStyle("body", parent=styles["Normal"], fontName="Helvetica",
                          fontSize=10, textColor=INK, leading=14)
    note = ParagraphStyle("note", parent=body, fontSize=8.5, textColor=colors.HexColor("#5C6B64"))

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm,
        title=f"Rapport ECO VISION - analyse {analysis['id']}", author="ECO VISION")
    content_width = A4[0] - 40 * mm

    detections = analysis["detections"]
    story = [Paragraph("ECO VISION", kicker),
             Paragraph("Rapport d'analyse", title), Spacer(1, 6)]

    # --- informations générales ---
    duration = analysis.get("processing_time")
    meta = [
        ["Analyse n°", str(analysis["id"])],
        ["Image", analysis["image_filename"]],
        ["Date", _format_date(analysis.get("created_at"))],
        ["Durée de détection", f"{duration:.2f} s" if duration is not None else "-"],
        ["Objets détectés", str(len(detections))],
    ]
    meta_table = Table([[Paragraph(f"<b>{k}</b>", body), Paragraph(_escape(v), body)]
                        for k, v in meta], colWidths=[45 * mm, content_width - 45 * mm])
    meta_table.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(meta_table)

    # --- classification de l'image entière ---
    story.append(Paragraph("Classification de l'image entière", heading))
    category = analysis.get("classification_category")
    if category:
        probability = round((analysis.get("classification_probability") or 0) * 100)
        story.append(Paragraph(
            f"Matériau dominant : <b>{_name(category)}</b> ({probability} %)", body))
        for text in classification_notes(
                analysis.get("classification_probability") or 0, len(detections)):
            story.append(Paragraph(_escape(text), note))
    else:
        story.append(Paragraph("Non disponible pour cette analyse.", body))

    # --- image annotée ---
    story.append(Paragraph("Image analysée", heading))
    picture = _annotated_image_flowable(analysis, image_path, content_width)
    if picture is not None:
        story.append(picture)
    else:
        story.append(Paragraph("L'image d'origine n'est plus disponible.", note))

    # --- résumé par catégorie ---
    story.append(Paragraph("Résumé par catégorie", heading))
    if detections:
        grouped = defaultdict(list)
        for item in detections:
            grouped[item["category"]].append(item["confidence"])
        rows = [["Catégorie", "Objets", "Confiance moyenne"]]
        for name, values in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
            rows.append([_name(name), str(len(values)),
                         f"{round(sum(values) / len(values) * 100)} %"])
        summary = Table(rows, colWidths=[70 * mm, 30 * mm, content_width - 100 * mm])
        summary.setStyle(_table_style())
        story.append(summary)
    else:
        story.append(Paragraph("Aucun objet détecté au seuil utilisé.", body))

    # --- liste détaillée (se répartit sur plusieurs pages si besoin) ---
    if detections:
        story.append(Paragraph("Détail des détections", heading))
        rows = [["N°", "Catégorie", "Confiance", "Position en pixels (x1, y1, x2, y2)"]]
        for number, item in enumerate(detections, start=1):
            box = ", ".join(str(round(item[key])) for key in ("x1", "y1", "x2", "y2"))
            rows.append([str(number), _name(item["category"]),
                         f"{round(item['confidence'] * 100)} %", box])
        table = Table(rows, repeatRows=1,
                      colWidths=[14 * mm, 50 * mm, 28 * mm, content_width - 92 * mm])
        table.setStyle(_table_style())
        story.append(table)

    story += [Spacer(1, 12),
              Paragraph("Ces résultats sont produits par un modèle d'intelligence artificielle : "
                        "ils peuvent comporter des erreurs et doivent être vérifiés.", note)]

    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue()


def _table_style() -> TableStyle:
    return TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("TEXTCOLOR", (0, 0), (-1, 0), PAPER),
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8F6EF")]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ])


def _escape(text: str) -> str:
    """Neutralise les caractères spéciaux d'un nom de fichier dans un Paragraph."""
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
