"""PDF parsing: Docling for structure, pypdf for page labels and scan detection."""
from functools import lru_cache
from pathlib import Path

from pypdf import PdfReader

from research_rag.blocks import ParsedDoc, docling_items_to_blocks

_SCAN_PROBE_PAGES = 5
_SCAN_MIN_CHARS = 50


@lru_cache(maxsize=1)
def _converter():
    # Imported lazily: loading Docling is slow and the MCP server must not pay for it.
    from docling.document_converter import DocumentConverter

    return DocumentConverter()


def _page_labels(reader: PdfReader) -> list[str] | None:
    labels = list(reader.page_labels)
    if all(label == str(i + 1) for i, label in enumerate(labels)):
        return None
    return labels


def _is_scanned(reader: PdfReader) -> bool:
    text = "".join(p.extract_text() or "" for p in reader.pages[:_SCAN_PROBE_PAGES])
    return len("".join(text.split())) < _SCAN_MIN_CHARS


def parse_pdf(path: Path) -> ParsedDoc:
    reader = PdfReader(path)
    doc = _converter().convert(path).document
    return ParsedDoc(
        blocks=docling_items_to_blocks(doc),
        page_labels=_page_labels(reader),
        scanned=_is_scanned(reader),
    )
