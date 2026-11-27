from pathlib import Path

import pytest

from research_rag.parse_ietf import parse_ietf

FIXTURES = Path(__file__).parent / "fixtures"


def test_ietf_sections_levels_and_pages():
    doc = parse_ietf(FIXTURES / "draft.txt")
    heads = [b for b in doc.blocks if b.kind == "heading"]
    assert [h.section for h in heads if h.section] == ["1", "1.1", "5.2", "Appendix A"]
    assert next(h for h in heads if h.section == "1.1").level == 2
    assert next(h for h in heads if h.section == "5.2").text.endswith("Titles That Wrap")
    assert next(b for b in doc.blocks if "baseline paragraph on page three" in b.text).page == 3
    assert {h.text for h in heads if not h.section} >= {"Abstract", "Authors' Addresses"}
    assert doc.page_labels is None and doc.scanned is False
    assert all(b.anchor is None for b in doc.blocks)


def test_ietf_boilerplate_and_furniture_removed():
    texts = "\n".join(b.text for b in parse_ietf(FIXTURES / "draft.txt").blocks)
    assert "[Page" not in texts and "Status of This Memo" not in texts and ". . ." not in texts
    assert "Copyright Notice" not in texts and "BCP 78" not in texts
    assert "example-draft              November 2026" not in texts


def test_ietf_front_matter_is_not_headings():
    doc = parse_ietf(FIXTURES / "draft.txt")
    heads = [b.text for b in doc.blocks if b.kind == "heading"]
    assert not any(h.startswith(("Network Working Group", "Internet-Draft")) for h in heads)
    front = doc.blocks[0]
    assert front.kind == "text" and front.page == 1 and "Example Inc." in front.text


def test_ietf_paragraph_spanning_page_break_stays_whole():
    doc = parse_ietf(FIXTURES / "draft.txt")
    para = next(b for b in doc.blocks if "spans two pages" in b.text)
    assert "without being split" in para.text and para.page == 1


def test_ietf_artwork_keeps_line_breaks():
    art = next(b for b in parse_ietf(FIXTURES / "draft.txt").blocks if "+--------+" in b.text)
    assert art.text.splitlines()[0].startswith("+--------+") and len(art.text.splitlines()) > 1


def test_ietf_without_form_feeds_pages_end_at_footers(tmp_path):
    src = (FIXTURES / "draft.txt").read_text().replace("\f", "")
    path = tmp_path / "flat.txt"
    path.write_text(src)
    doc = parse_ietf(path)
    assert next(b for b in doc.blocks if "baseline paragraph on page three" in b.text).page == 3


REAL = Path(__file__).parents[1] / "library/ietf-drafts/draft-ietf-moq-transport-23.txt"


@pytest.mark.skipif(not REAL.exists(), reason="library file not present")
def test_real_moq_transport_draft():
    doc = parse_ietf(REAL)
    heads = {b.section: b for b in doc.blocks if b.kind == "heading" and b.section}
    assert "Delivery Timeouts" in heads["5.2"].text and len(heads) > 100
    assert max(b.page for b in doc.blocks) >= 170
