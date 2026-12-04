import logging
import re
import threading
from pathlib import Path

import fitz  # PyMuPDF
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from ebooklib import epub

from app.config import settings

logger = logging.getLogger(__name__)

_converter = None
_converter_lock = threading.Lock()


def extract_text(filepath: str) -> str:
    """Extract text from a document based on its extension."""
    path = Path(filepath)
    ext = path.suffix.lower()
    extractors = {
        ".pdf": _extract_pdf,
        ".docx": _extract_docx,
        ".epub": _extract_epub,
        ".html": _extract_html,
        ".htm": _extract_html,
        ".txt": _extract_text,
        ".md": _extract_text,
    }
    extractor = extractors.get(ext)
    if not extractor:
        raise ValueError(f"Formato no soportado: {ext}")

    # Docling (IBM) entiende maquetación, tablas, columnas y PDFs escaneados (OCR).
    if settings.docling_enabled and ext in (".pdf", ".docx"):
        try:
            text = _extract_docling(filepath)
            if text.strip():
                return text
            logger.warning("Docling no extrajo texto de %s; usando extractor básico", path.name)
        except Exception:
            logger.exception("Docling falló con %s; usando extractor básico", path.name)

    return extractor(filepath)


def _get_converter():
    global _converter
    with _converter_lock:
        if _converter is None:
            from docling.document_converter import DocumentConverter

            logger.info("Inicializando Docling (la primera vez descarga sus modelos)...")
            _converter = DocumentConverter()
        return _converter


def convert_with_docling(filepath: str) -> tuple[str, int]:
    """Convierte un documento o imagen a Markdown con Docling. Devuelve (markdown, nº de páginas)."""
    result = _get_converter().convert(filepath)
    markdown = result.document.export_to_markdown()
    # Quitar los marcadores de imagen que Docling deja en el Markdown
    markdown = re.sub(r"<!-- image -->\n?", "", markdown)
    return markdown, len(result.document.pages)


def _extract_docling(filepath: str) -> str:
    return convert_with_docling(filepath)[0]


def _extract_pdf(filepath: str) -> str:
    doc = fitz.open(filepath)
    text_parts = []
    for page in doc:
        text_parts.append(page.get_text())
    doc.close()
    return "\n\n".join(text_parts)


def _extract_docx(filepath: str) -> str:
    doc = DocxDocument(filepath)
    return "\n\n".join(para.text for para in doc.paragraphs if para.text.strip())


def _extract_epub(filepath: str) -> str:
    book = epub.read_epub(filepath)
    text_parts = []
    for item in book.get_items_of_type(9):  # ITEM_DOCUMENT
        soup = BeautifulSoup(item.get_content(), "html.parser")
        text = soup.get_text(separator="\n")
        if text.strip():
            text_parts.append(text.strip())
    return "\n\n".join(text_parts)


def _extract_html(filepath: str) -> str:
    with open(filepath, encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return soup.get_text(separator="\n")


def _extract_text(filepath: str) -> str:
    with open(filepath, encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[str]:
    """Trocea el texto respetando párrafos (y tablas Markdown) hasta ~chunk_size palabras.

    Los párrafos más largos que chunk_size se parten por palabras. Cada fragmento
    arranca con las últimas ~chunk_overlap palabras del anterior para no perder contexto.
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []

    # Unidades: párrafos; los gigantes se parten en trozos de chunk_size palabras
    units: list[str] = []
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        words = para.split()
        if len(words) <= chunk_size:
            units.append(para)
        else:
            step = max(1, chunk_size - chunk_overlap)
            for i in range(0, len(words), step):
                units.append(" ".join(words[i:i + chunk_size]))
                if i + chunk_size >= len(words):
                    break

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0
    for unit in units:
        n = len(unit.split())
        if current and current_words + n > chunk_size:
            chunks.append("\n\n".join(current))
            # Solape: últimas palabras del fragmento anterior
            tail = " ".join(" ".join(current).split()[-chunk_overlap:]) if chunk_overlap else ""
            current = [tail] if tail else []
            current_words = len(tail.split())
        current.append(unit)
        current_words += n
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def get_format_from_filename(filename: str) -> str:
    ext = Path(filename).suffix.lower().lstrip(".")
    format_map = {"htm": "html"}
    return format_map.get(ext, ext)
