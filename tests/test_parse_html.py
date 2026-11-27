from pathlib import Path

import pytest

from research_rag.parse_html import parse_html

FIXTURES = Path(__file__).parent / "fixtures"

pytestmark = pytest.mark.slow


def test_html_anchors_and_sections():
    doc = parse_html(FIXTURES / "spec.html")
    heads = {b.section: b.anchor for b in doc.blocks if b.kind == "heading"}
    assert heads["4.1"] == "general" and heads["4.4.4.9"] == "part-tag"
    table = next(b for b in doc.blocks if b.kind == "table")
    assert table.anchor == "part-tag" and "Attribute" in table.text
    assert doc.page_labels is None and doc.scanned is False
    assert all(b.page is None for b in doc.blocks)


def test_heading_without_id_uses_section_id():
    doc = parse_html(FIXTURES / "spec.html")
    assert any(b.kind == "heading" and b.anchor == "preload" for b in doc.blocks)
