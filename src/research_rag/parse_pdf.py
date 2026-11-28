"""PDF parsing: Docling for structure, pypdf for page labels and scan detection."""
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from research_rag.blocks import ParsedDoc, docling_items_to_blocks
from research_rag.docling_converter import checked_document, get_converter

_SCAN_PROBE_PAGES = 5
_SCAN_MIN_CHARS = 50


def _page_labels(reader: PdfReader) -> list[str] | None:
    labels = list(reader.page_labels)
    if all(label == str(i + 1) for i, label in enumerate(labels)):
        return None
    return labels


def _is_scanned(reader: PdfReader) -> bool:
    """True when the probe pages hold almost no text layer.

    Pages that pypdf cannot tokenise (dense vector figures exceed its content-stream
    limit) say nothing about scanning, so they are skipped. With no readable probe
    page there is no evidence of a scan.
    """
    texts = []
    for page in reader.pages[:_SCAN_PROBE_PAGES]:
        try:
            texts.append(page.extract_text() or "")
        except PyPdfError:
            continue
    if not texts:
        return False
    return len("".join("".join(texts).split())) < _SCAN_MIN_CHARS


def parse_pdf(path: Path) -> ParsedDoc:
    reader = PdfReader(path)
    doc = checked_document(get_converter().convert(path))
    return ParsedDoc(
        blocks=docling_items_to_blocks(doc),
        page_labels=_page_labels(reader),
        scanned=_is_scanned(reader),
    )
