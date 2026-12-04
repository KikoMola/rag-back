"""Servicio de OCR: imágenes y PDFs a Markdown.

Dos motores:
- "docling": OCR clásico con Docling (IBM). Fiel al texto, conserva tablas y estructura.
- "vision":  modelo con visión vía LM Studio (Gemma 4). Mejor para fotos o letra a mano.

Si Docling no extrae texto, se recurre automáticamente al modelo con visión.
"""
import asyncio
import base64
import logging
import mimetypes
from pathlib import Path
from typing import Literal

import fitz  # PyMuPDF

from app.config import settings
from app.services.document_processor import convert_with_docling
from app.services.llm_service import ocr_image

logger = logging.getLogger(__name__)

OcrEngine = Literal["docling", "vision"]

# Formatos de imagen soportados como entrada
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff", ".tif"}
PDF_EXTENSIONS = {".pdf"}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | PDF_EXTENSIONS

# Formatos de imagen que Docling procesa directamente
_DOCLING_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}


def _image_bytes_to_b64(data: bytes) -> str:
    return base64.b64encode(data).decode("utf-8")


def _pdf_page_to_png_b64(page: fitz.Page, dpi: int = 200) -> str:
    """Renderiza una página PDF a PNG y devuelve base64."""
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    return _image_bytes_to_b64(pix.tobytes("png"))


async def _run_docling(filepath: Path) -> tuple[str, int]:
    markdown, page_count = await asyncio.to_thread(convert_with_docling, str(filepath))
    return markdown.strip(), max(page_count, 1)


async def _run_vision(filepath: Path) -> tuple[str, int]:
    ext = filepath.suffix.lower()

    if ext in IMAGE_EXTENSIONS:
        content_type = mimetypes.guess_type(filepath.name)[0] or "image/png"
        b64 = _image_bytes_to_b64(filepath.read_bytes())
        markdown = await ocr_image(b64, content_type=content_type)
        return markdown.strip(), 1

    doc = fitz.open(str(filepath))
    try:
        page_count = doc.page_count
        parts: list[str] = []
        for i, page in enumerate(doc):
            page_md = await ocr_image(_pdf_page_to_png_b64(page), content_type="image/png")
            header = f"## Página {i + 1}\n\n" if page_count > 1 else ""
            parts.append(header + page_md.strip())
    finally:
        doc.close()
    separator = "\n\n---\n\n" if page_count > 1 else ""
    return separator.join(parts), page_count


async def run_ocr(filepath: Path, fmt: str, engine: OcrEngine | None = None) -> tuple[str, int]:
    """Ejecuta OCR sobre el archivo y devuelve (markdown_content, page_count)."""
    filepath = Path(filepath)
    ext = filepath.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Formato no soportado para OCR: {ext}")

    engine = engine or settings.ocr_engine  # type: ignore[assignment]

    if engine == "docling" and (ext in PDF_EXTENSIONS or ext in _DOCLING_IMAGE_EXTENSIONS):
        try:
            markdown, page_count = await _run_docling(filepath)
            if markdown:
                return markdown, page_count
            logger.warning("Docling no extrajo texto de %s; usando modelo con visión", filepath.name)
        except Exception:
            logger.exception("Docling falló con %s; usando modelo con visión", filepath.name)

    return await _run_vision(filepath)
