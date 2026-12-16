from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import Response

from config import (
    DEFAULT_CONFIDENCE,
    MAX_CONFIDENCE,
    MAX_UPLOAD_BYTES,
    MIN_CONFIDENCE,
)
from core.classifier import Classifier
from core.detector import Detector
from core.image_processor import InvalidImageError, load_image
from core.report import build_report
from database.db_manager import (
    create_analysis,
    get_analysis,
    get_analysis_history,
    get_statistics,
    save_analysis,
)

router = APIRouter(prefix="/api", tags=["ECO VISION API"])

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"

MAX_FILE_SIZE = MAX_UPLOAD_BYTES
ALLOWED_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png"
}
FORMAT_EXTENSIONS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}

_detector: Detector | None = None
_classifier: Classifier | None = None


def get_detector() -> Detector:
    """Un seul détecteur pour toute l'application (le modèle se charge une fois)."""
    global _detector
    if _detector is None:
        _detector = Detector()
    return _detector


def get_classifier() -> Classifier:
    """Classifieur d'image entière (modèle optionnel : models/classifier.pt)."""
    global _classifier
    if _classifier is None:
        _classifier = Classifier()
    return _classifier


def _classify_or_none(image):
    """Classification de l'image entière, ou None si le modèle n'est pas installé.

    Le classifieur est un plus : son absence ne doit jamais empêcher la détection.
    """
    try:
        return get_classifier().classify(image)
    except FileNotFoundError:
        return None


def _read_and_validate(file: UploadFile):
    """Lit l'image envoyée (10 Mo max) et la valide. Renvoie (octets, image)."""
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    try:
        return data, load_image(data)
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error))


def _run_detection(image, confidence: float) -> dict:
    try:
        return get_detector().analyse(image, confidence)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))


@router.post("/detect")
def detect(
    file: UploadFile = File(..., description="Image JPEG, PNG ou WEBP"),
    confidence: float = Query(DEFAULT_CONFIDENCE, ge=MIN_CONFIDENCE, le=MAX_CONFIDENCE,
                              description="Seuil de confiance minimal"),
):
    """Détecter les déchets d'une image, sans rien enregistrer."""
    _, image = _read_and_validate(file)
    result = _run_detection(image, confidence)
    result["filename"] = file.filename
    return result


@router.post("/classify")
def classify(file: UploadFile = File(..., description="Image JPEG, PNG ou WEBP")):
    """Donner une seule catégorie pour toute l'image (sans rien enregistrer)."""
    _, image = _read_and_validate(file)
    try:
        result = get_classifier().classify(image)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))
    result["filename"] = file.filename
    return result


@router.post("/analyses/detect")
def detect_and_save(
    file: UploadFile = File(..., description="Image JPEG, PNG ou WEBP"),
    confidence: float = Query(DEFAULT_CONFIDENCE, ge=MIN_CONFIDENCE, le=MAX_CONFIDENCE,
                              description="Seuil de confiance minimal"),
):
    """Détecter les déchets d'une image et enregistrer l'analyse (historique, statistiques).

    L'image et la base ne sont écrites qu'une fois la détection réussie :
    en cas d'erreur, il ne reste ni fichier orphelin ni analyse vide.
    """
    data, image = _read_and_validate(file)
    result = _run_detection(image, confidence)
    classification = _classify_or_none(image)

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    extension = FORMAT_EXTENSIONS.get(getattr(image, "original_format", None), ".jpg")
    destination = UPLOAD_DIR / f"{uuid4().hex}{extension}"
    destination.write_bytes(data)

    try:
        analysis_id = save_analysis(
            image_filename=file.filename or destination.name,
            image_path=destination.relative_to(BASE_DIR),
            detections=result["detections"],
            processing_time=round(result["inference_ms"] / 1000, 3),
            classification=classification,
        )
    except Exception:
        destination.unlink(missing_ok=True)
        raise

    result["analysis_id"] = analysis_id
    result["filename"] = file.filename
    result["classification"] = classification
    return result


@router.post("/analyses/upload")
async def upload_image(file: UploadFile = File(...)):
    """Importer et enregistrer une image."""

    extension = ALLOWED_TYPES.get(file.content_type)

    if not extension:
        raise HTTPException(
            status_code=400,
            detail="Format accepté : JPG ou PNG."
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    filename = f"{uuid4().hex}{extension}"
    destination = UPLOAD_DIR / filename

    size = 0

    try:
        with destination.open("wb") as buffer:
            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                size += len(chunk)

                if size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Image trop volumineuse. Maximum : 10 Mo."
                    )

                buffer.write(chunk)

        if size == 0:
            raise HTTPException(
                status_code=400,
                detail="Le fichier est vide."
            )

        analysis_id = create_analysis(
            image_filename=file.filename or filename,
            image_path=str(destination.relative_to(BASE_DIR))
        )

        return {
            "success": True,
            "message": "Image enregistrée avec succès.",
            "analysis_id": analysis_id,
            "filename": file.filename,
            "status": "pending"
        }

    except Exception:
        if destination.exists():
            destination.unlink()
        raise

    finally:
        await file.close()


@router.get("/analyses")
def analyses_history():
    """Afficher les dernières analyses."""
    return {
        "success": True,
        "analyses": get_analysis_history()
    }


def _existing_analysis(analysis_id: int) -> dict:
    analysis = get_analysis(analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analyse introuvable.")
    return analysis


@router.get("/analyses/{analysis_id}")
def analysis_detail(analysis_id: int):
    """Afficher une analyse avec toutes ses détections."""
    analysis = _existing_analysis(analysis_id)
    analysis.pop("image_path", None)     # chemin interne du serveur : inutile côté client
    return {"success": True, "analysis": analysis}


@router.get("/analyses/{analysis_id}/report.pdf")
def analysis_report(analysis_id: int):
    """Télécharger le rapport PDF d'une analyse."""
    analysis = _existing_analysis(analysis_id)
    image_path = BASE_DIR / analysis["image_path"]
    pdf = build_report(analysis, image_path)
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition":
                 f'attachment; filename="ecovision-analyse-{analysis_id}.pdf"'},
    )


@router.get("/statistics")
def statistics():
    """Afficher les statistiques générales."""
    return {
        "success": True,
        **get_statistics()
    }
