from conftest import chunk, doc_rec

from research_rag.citation import format_citation
from research_rag.store import ChunkRecord


def ch(section=None, path=None, pl=(None, None), pages=(None, None), anchor=None) -> ChunkRecord:
    return ChunkRecord(id=1, doc_id="d", ord=0, text="t", heading_path=path or [], section=section,
                       page_start=pages[0], page_end=pages[1], page_label_start=pl[0],
                       page_label_end=pl[1], anchor=anchor, token_count=1)


def doc(cite_as, type, origin=None):
    return doc_rec("d", type=type, cite_as=cite_as, origin=origin, path="/lib/d.html")


def test_pdf_citation_uses_labels_and_range():
    assert format_citation(doc("ISO/IEC 14496-12:2022", "spec-pdf"), ch(section="8.8.12", pl=("12", "13"))) \
        == "ISO/IEC 14496-12:2022, §8.8.12, p. 12–13"


def test_citation_falls_back_to_heading_and_physical_page():
    assert format_citation(doc("Smith 2024", "paper"), ch(section=None, path=["Introduction"], pages=(3, 3))) \
        == "Smith 2024, “Introduction”, p. 3"


def test_ietf_text_citation_uses_draft_page():
    assert format_citation(doc("draft-ietf-moq-transport-23", "ietf-draft"), ch(section="5.2", pages=(41, 41))) \
        == "draft-ietf-moq-transport-23, §5.2, p. 41"


def test_html_citation_with_url_anchor():
    origin = "https://datatracker.ietf.org/doc/draft-pantos-hls-rfc8216bis/"
    assert format_citation(doc("RFC 8216bis-15", "spec-html", origin=origin), ch(section="4.4.4.9", anchor="part-tag")) \
        == f"RFC 8216bis-15, §4.4.4.9, {origin}#part-tag"


def test_html_citation_without_origin_uses_path_and_no_anchor():
    assert format_citation(doc("Spec", "spec-html"), ch(section="1")) == "Spec, §1, /lib/d.html"


def test_missing_parts_drop_their_separators():
    assert format_citation(doc("Smith 2024", "paper"), ch()) == "Smith 2024"
    assert format_citation(doc("Smith 2024", "paper"), ch(section="2")) == "Smith 2024, §2"
    assert format_citation(doc("Smith 2024", "paper"), ch(pages=(5, 6))) == "Smith 2024, p. 5–6"


def test_citation_shows_the_range_of_covered_sections():
    from research_rag.citation import format_citation
    from conftest import doc_rec
    from research_rag.store import ChunkRecord
    def ch(sections):
        return ChunkRecord(1, "d", 0, "t", ["5 Frames"], sections[0], 3, 3, None, None, None, 10, sections=sections)
    doc = doc_rec("d", type="ietf-draft", cite_as="RFC 9221")
    assert format_citation(doc, ch(["5.3", "5.4"])) == "RFC 9221, §5.3–5.4, p. 3"
    assert format_citation(doc, ch(["7.6", "7.6.1"])) == "RFC 9221, §7.6, p. 3"
    assert format_citation(doc, ch(["5", "5.3", "5.4"])) == "RFC 9221, §5, p. 3"
