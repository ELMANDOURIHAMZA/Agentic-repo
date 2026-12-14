from io import BytesIO
from pathlib import Path
from shutil import which
from typing import Any

from app.config import get_settings
from app.services.document_crypto import DocumentEncryptionError, decrypt_document_bytes


class DocumentReadError(ValueError):
    """Document absent, vide, corrompu ou illisible."""


def _upload_root() -> Path:
    return Path(get_settings().upload_dir).resolve()


def to_stored_path(path: Path) -> str:
    """Chemin enregistré en base : relatif à UPLOAD_DIR (portable hôte ↔ conteneur)."""
    root = _upload_root()
    resolved = Path(path).resolve()
    if root not in resolved.parents:
        raise DocumentReadError("Le chemin du document est hors de UPLOAD_DIR.")
    return resolved.relative_to(root).as_posix()


def resolve_upload_path(stored_path: str | Path) -> Path:
    """Chemin réel d'un document, toujours confiné dans UPLOAD_DIR.

    Les nouveaux documents ont un chemin relatif. Les anciens chemins absolus restent
    lisibles s'ils sont dans UPLOAD_DIR ; si UPLOAD_DIR a été déplacé (ex. hôte → Docker),
    seul le nom de fichier est recherché dans le dossier courant (jamais un autre dossier).
    """
    root = _upload_root()
    candidate = Path(stored_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if resolved != root and root not in resolved.parents:
        fallback = (root / Path(stored_path).name).resolve()
        if Path(stored_path).is_absolute() and fallback.parent == root and fallback.is_file():
            return fallback
        raise DocumentReadError("Le chemin du document est hors de UPLOAD_DIR.")
    if not resolved.is_file():
        raise DocumentReadError("Le document est introuvable.")
    return resolved


def delete_stored_file(stored_path: str | Path) -> None:
    """Supprime un document stocké s'il existe (jamais hors de UPLOAD_DIR)."""
    try:
        resolve_upload_path(stored_path).unlink(missing_ok=True)
    except DocumentReadError:
        return


def _ensure_text(text: str) -> str:
    cleaned = "\n".join(line.strip() for line in text.splitlines()).strip()
    if not cleaned:
        raise DocumentReadError("Le document est vide ou ne contient aucun texte lisible.")
    return cleaned


def _ocr_languages() -> str:
    """Langues demandées (OCR_LANGUAGES) restreintes à celles réellement installées."""
    wanted = [lang for lang in get_settings().ocr_languages.split("+") if lang]
    try:
        import pytesseract

        installed = set(pytesseract.get_languages(config=""))
    except Exception:
        return "eng"
    usable = [lang for lang in wanted if lang in installed]
    return "+".join(usable) or "eng"


def _ocr_image(image: Any) -> str:
    import pytesseract

    return pytesseract.image_to_string(image, lang=_ocr_languages())


def _ocr_pdf(content: bytes, page_indices: list[int]) -> dict[int, str]:
    """OCR des pages scannées qui n'ont pas de couche texte exploitable."""
    if which("tesseract") is None:
        raise DocumentReadError("PDF avec pages scannées : OCR indisponible.")
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise DocumentReadError("PDF avec pages scannées : OCR indisponible.") from exc
    try:
        pdf = pdfium.PdfDocument(content)
        if any(index >= 5 for index in page_indices):
            raise DocumentReadError("L'OCR des PDF est limité aux cinq premières pages.")
        pages = {index: _ocr_image(pdf[index].render(scale=2.5).to_pil()) for index in page_indices}
    except DocumentReadError:
        raise
    except Exception as exc:
        raise DocumentReadError("Une page scannée du PDF est illisible.") from exc
    return pages


def _read_pdf(content: bytes) -> str:
    import pdfplumber

    try:
        with pdfplumber.open(BytesIO(content)) as pdf:
            pages_text = [page.extract_text() or "" for page in pdf.pages]
            image_pages = [
                index
                for index, (page, text) in enumerate(zip(pdf.pages, pages_text, strict=True))
                if not text.strip() and page.images
            ]
    except Exception as exc:
        raise DocumentReadError("Le PDF est corrompu ou illisible.") from exc
    if image_pages:
        scanned_text = _ocr_pdf(content, image_pages)
        for index, text in scanned_text.items():
            if not text.strip():
                raise DocumentReadError(
                    f"La page scannée {index + 1} ne contient aucun texte lisible."
                )
            pages_text[index] = text
    return _ensure_text("\n".join(pages_text))


def _read_docx(content: bytes) -> str:
    from docx import Document

    try:
        document = Document(BytesIO(content))
        parts = [paragraph.text for paragraph in document.paragraphs]
        parts.extend(
            cell.text for table in document.tables for row in table.rows for cell in row.cells
        )
    except Exception as exc:
        raise DocumentReadError("Le document DOCX est corrompu ou illisible.") from exc
    return _ensure_text("\n".join(parts))


def _read_image(content: bytes) -> str:
    if which("tesseract") is None:
        raise DocumentReadError("OCR indisponible.")
    try:
        import pytesseract  # noqa: F401
        from PIL import Image
    except ImportError as exc:
        raise DocumentReadError("OCR indisponible.") from exc
    try:
        with Image.open(BytesIO(content)) as image:
            text = _ocr_image(image)
    except Exception as exc:
        raise DocumentReadError("L'image est corrompue ou illisible.") from exc
    return _ensure_text(text)


def read_document_bytes(stored_path: str | Path) -> bytes:
    """Return plaintext bytes in memory; encrypted files are never unpacked to disk."""
    path = resolve_upload_path(stored_path)
    try:
        return decrypt_document_bytes(path.read_bytes())
    except (OSError, DocumentEncryptionError) as exc:
        raise DocumentReadError(
            "Le document chiffré est illisible ou sa clé est invalide."
        ) from exc


def read_document(stored_path: str | Path) -> str:
    suffix = Path(stored_path).suffix.casefold()
    readers: dict[str, Any] = {
        ".pdf": _read_pdf,
        ".docx": _read_docx,
        ".jpg": _read_image,
        ".jpeg": _read_image,
        ".png": _read_image,
    }
    reader = readers.get(suffix)
    if reader is None:
        raise DocumentReadError(f"Format de document non supporté: {suffix or 'inconnu'}.")
    return reader(read_document_bytes(stored_path))
