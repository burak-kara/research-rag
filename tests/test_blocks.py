import pytest

from research_rag.blocks import HeadingState, classify_heading, is_furniture, parse_section_number


@pytest.mark.parametrize("h,exp", [
    ("8.8.12 Track fragment decode time box", ("8.8.12", 3)),
    ("Annex B Media profiles", ("Annex B", 1)),
    ("Appendix A.  Change Log", ("Appendix A", 1)),
    ("5.2.  Delivery Timeouts", ("5.2", 2)),
    ("A.2.1 Brand semantics", ("A.2.1", 3)),
    ("3. Method", ("3", 1)),
    ("Introduction", (None, None)),
    ("2 seconds of video", (None, None)),
    ("10.4 iframe Attacks", ("10.4", 2)),
    ("3. method", ("3", 1)),
    ("A. References", ("A", 1)),
    ("I. Introduction", ("I", 1)),
    ("II. RELATED WORK", ("II", 1)),
    ("IV. Evaluation", ("IV", 1)),
    ("IV characteristics", (None, None)),
])
def test_parse_section_number(h, exp):
    assert parse_section_number(h) == exp


@pytest.mark.parametrize("t", ["© ISO/IEC 2022 – All rights reserved", "xiv", "  17 "])
def test_is_furniture(t):
    assert is_furniture(t)


def test_is_furniture_keeps_content():
    assert not is_furniture("The tfdt box carries baseMediaDecodeTime.")


def _classify(headings):
    state, got = HeadingState(), []
    for h in headings:
        section, level, state = classify_heading(h, state)
        got.append((section, level))
    return got


@pytest.mark.parametrize("headings,levels", [
    (["Foreword", "Introduction"], [1, 1]),
    (["8.8.12 Box", "Syntax", "Semantics"], [3, 4, 4]),
    (["8.8.12 Box", "Syntax", "9 Next"], [3, 4, 1]),
])
def test_heading_levels_do_not_cascade(headings, levels):
    assert [lv for _, lv in _classify(headings)] == levels


def test_bare_letter_nests_under_roman_section():
    got = _classify(["I. Introduction", "II. Related Work", "A. Adaptive Streaming", "B. CDNs", "III. Design"])
    assert got == [("I", 1), ("II", 1), ("II.A", 2), ("II.B", 2), ("III", 1)]


def test_bare_letter_is_annex_without_roman_section():
    assert _classify(["10.4 iframe Attacks", "A. References"]) == [("10.4", 2), ("A", 1)]


def test_roman_looking_letters_are_subsections_when_expected():
    got = _classify(["II. Related", "A. x", "B. y", "C. z", "D. w", "III. Next"])
    assert got == [("II", 1), ("II.A", 2), ("II.B", 2), ("II.C", 2), ("II.D", 2), ("III", 1)]


def test_roman_letter_out_of_sequence_is_roman():
    got = _classify(["I. Intro", "A. a", "B. b", "C. c", "V. Five"])
    assert got[-1] == ("V", 1)


def test_letter_i_after_h_is_subsection():
    heads = ["IV. Eval"] + [f"{c}. t" for c in "ABCDEFGHI"]
    assert _classify(heads)[-1] == ("IV.I", 2)


def test_roman_looking_letter_continues_annex_sequence():
    got = _classify(["1. Intro", "2. Body", "A. Refs", "B. Notes", "C. Changes", "D. Examples", "E. Index"])
    assert got == [("1", 1), ("2", 1), ("A", 1), ("B", 1), ("C", 1), ("D", 1), ("E", 1)]


def test_annex_sequence_survives_annex_subsections():
    got = _classify(["2. Body", "A. Refs", "B. Notes", "B.1 Detail", "C. Changes", "D. Examples"])
    assert got == [("2", 1), ("A", 1), ("B", 1), ("B.1", 2), ("C", 1), ("D", 1)]


def _doc_with_list(item_pages: list[int]):
    from docling_core.types.doc import BoundingBox, DoclingDocument, ProvenanceItem, Size

    doc = DoclingDocument(name="t")
    for n in sorted(set(item_pages)):
        doc.add_page(page_no=n, size=Size(width=100, height=100))
    group = doc.add_list_group()
    for i, page in enumerate(item_pages):
        prov = ProvenanceItem(page_no=page, bbox=BoundingBox(l=0, t=0, r=1, b=1), charspan=(0, 1))
        doc.add_list_item(f"item {i}", parent=group, prov=prov)
    return doc


def test_list_spanning_pages_is_split_per_page():
    from research_rag.blocks import docling_items_to_blocks

    blocks = docling_items_to_blocks(_doc_with_list([3, 3, 4, 5, 5]))
    assert [(b.kind, b.page, b.text) for b in blocks] == [
        ("list", 3, "- item 0\n- item 1"),
        ("list", 4, "- item 2"),
        ("list", 5, "- item 3\n- item 4"),
    ]


def test_list_on_one_page_stays_one_block():
    from research_rag.blocks import docling_items_to_blocks

    blocks = docling_items_to_blocks(_doc_with_list([7, 7, 7]))
    assert [(b.page, b.text) for b in blocks] == [(7, "- item 0\n- item 1\n- item 2")]
