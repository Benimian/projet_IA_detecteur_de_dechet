"""Lecture et validation des images envoyées par l'utilisateur."""

from __future__ import annotations

import io

from PIL import Image, ImageOps

from config import ALLOWED_FORMATS, MAX_UPLOAD_BYTES

# Ultralytics remplace PIL.Image.open dès qu'il est importé, et, face à un fichier qui n'est
# pas une image, tente d'installer un paquet (pi-heif) en pleine requête. On garde donc
# l'original de PIL, et on reconnaît le type du fichier AVANT de l'ouvrir.
_open = Image.open

_SIGNATURES = (
    (b"\xff\xd8\xff", None),                 # JPEG
    (b"\x89PNG\r\n\x1a\n", None),             # PNG
    (b"RIFF", b"WEBP"),                        # WEBP (octets 0-3 et 8-11)
)


def _has_image_signature(data: bytes) -> bool:
    for start, tail in _SIGNATURES:
        if data.startswith(start) and (tail is None or data[8:12] == tail):
            return True
    return False


class InvalidImageError(ValueError):
    """L'image est absente, trop lourde, corrompue ou d'un format non géré."""


def load_image(data: bytes) -> Image.Image:
    """Transforme des octets en image RGB, prête pour la détection.

    - vérifie que le fichier est vraiment une image (pas seulement son extension) ;
    - applique la rotation EXIF : sans cela, les boîtes seraient décalées
      pour les photos prises au téléphone ;
    - convertit en RGB (PNG avec transparence, images en niveaux de gris...).
    """
    if not data:
        raise InvalidImageError("Le fichier est vide.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise InvalidImageError(
            f"Image trop lourde (maximum {MAX_UPLOAD_BYTES // (1024 * 1024)} Mo).")

    if not _has_image_signature(data):
        raise InvalidImageError(
            "Fichier illisible : ce n'est pas une image JPEG, PNG ou WEBP.")

    try:
        probe = _open(io.BytesIO(data))
        image_format = probe.format
        probe.verify()                       # détecte les fichiers corrompus
        image = _open(io.BytesIO(data))      # verify() rend l'objet inutilisable
        image.load()
    except Exception:                        # image abîmée, trop grande, etc.
        raise InvalidImageError("Fichier illisible : ce n'est pas une image valide.") from None

    if image_format not in ALLOWED_FORMATS:
        raise InvalidImageError(
            "Format non accepté. Formats possibles : JPEG, PNG, WEBP.")

    result = ImageOps.exif_transpose(image).convert("RGB")
    result.original_format = image_format      # JPEG, PNG ou WEBP (sert à nommer le fichier)
    return result
