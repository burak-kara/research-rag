import pytest
from fixtures.make_pdf import make_spec_pdf

from research_rag.parse_pdf import parse_pdf


@pytest.mark.slow
def test_parse_pdf_structure(tmp_path):
    p = tmp_path / "spec.pdf"
    make_spec_pdf(p)
    doc = parse_pdf(p)
    heads = [b for b in doc.blocks if b.kind == "heading"]
    assert [h.section for h in heads if h.section] == ["8.8.12", "8.8.12.1"]
    assert next(h for h in heads if h.section == "8.8.12.1").level == 4
    table = next(b for b in doc.blocks if b.kind == "table")
    assert "Semantics" in table.text and "|" in table.text and table.page == 2
    assert not any("All rights reserved" in b.text for b in doc.blocks)
    assert doc.page_labels == ["i", "1", "2"] and doc.scanned is False


class _Page:
    def __init__(self, text=None, error=None):
        self._text, self._error = text, error

    def extract_text(self):
        if self._error:
            raise self._error
        return self._text


class _Reader:
    def __init__(self, pages):
        self.pages = pages


def test_is_scanned_skips_pages_pypdf_cannot_tokenise():
    from pypdf.errors import LimitReachedError

    from research_rag.parse_pdf import _is_scanned

    reader = _Reader([_Page("word " * 40), _Page(error=LimitReachedError("too many tokens"))])
    assert _is_scanned(reader) is False


def test_is_scanned_is_false_when_no_probe_page_is_readable():
    from pypdf.errors import LimitReachedError

    from research_rag.parse_pdf import _is_scanned

    reader = _Reader([_Page(error=LimitReachedError("too many tokens"))] * 2)
    assert _is_scanned(reader) is False
