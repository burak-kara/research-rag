from research_rag.blocks import Block, ParsedDoc
from research_rag.chunking import CHUNKER_VERSION, Chunk, chunk_document, estimate_tokens, split_chunk

BUDGET = 1024 - 64


def _body(tokens: int, tag: str = "x") -> str:
    """Text of about `tokens` estimated tokens, made of short sentences."""
    sentence = f"{tag} alpha beta gamma. "
    text = sentence * (int(tokens * 3.5) // len(sentence) + 1)
    return text[: int(tokens * 3.5)].strip()


def doc_with_sections(n: int, tokens_each: int) -> ParsedDoc:
    blocks = []
    for i in range(1, n + 1):
        blocks.append(Block("heading", f"{i} Section {i}", page=1, section=str(i), level=1))
        blocks.append(Block("text", _body(tokens_each), page=1))
    return ParsedDoc(blocks)


def doc_nested(page_labels: list[str] | None = None) -> ParsedDoc:
    return ParsedDoc(
        [
            Block("heading", "8 Movie structure", page=3, section="8", level=1),
            Block("text", _body(40, "a"), page=3),
            Block("heading", "8.8 Fragments", page=3, section="8.8", level=2),
            Block("text", _body(40, "b"), page=3),
            Block("heading", "8.8.12 Track fragment decode time box", page=3, section="8.8.12", level=3),
            Block("text", _body(40, "c"), page=3),
            Block("text", _body(40, "d"), page=4),
        ],
        page_labels=page_labels,
    )


def doc_with_table(rows: int) -> ParsedDoc:
    lines = ["| Field | Value |", "| --- | --- |"] + [f"| f{i} | {i} |" for i in range(rows)]
    return ParsedDoc(
        [
            Block("heading", "1 Syntax", page=1, section="1", level=1),
            Block("table", "\n".join(lines), page=1),
        ]
    )


def doc_single_text(text: str) -> ParsedDoc:
    return ParsedDoc([Block("text", text, page=1)])


def test_small_sections_merge_up_to_target():
    chunks = chunk_document(doc_with_sections(3, tokens_each=100), target=500)
    assert len(chunks) == 1 and chunks[0].section == "1"
    assert chunks[0].text.count("\n# ") + chunks[0].text.startswith("# ") == 3


def test_unit_past_target_starts_new_chunk():
    chunks = chunk_document(doc_with_sections(3, tokens_each=100), target=250)
    assert [c.section for c in chunks] == ["1", "3"]
    assert [c.ord for c in chunks] == [0, 1]


def test_heading_path_and_pages():
    chunks = chunk_document(doc_nested(), target=50)
    c = next(c for c in chunks if c.section == "8.8.12")
    assert c.heading_path == ["8 Movie structure", "8.8 Fragments", "8.8.12 Track fragment decode time box"]
    assert (c.page_start, c.page_end) == (3, 4)
    assert c.text.startswith("### 8.8.12 Track fragment decode time box\n\n")


def test_heading_stack_pops_to_sibling():
    doc = ParsedDoc(
        [
            Block("heading", "1 A", section="1", level=1),
            Block("heading", "1.1 B", section="1.1", level=2),
            Block("heading", "2 C", section="2", level=1),
            Block("text", "body"),
        ]
    )
    chunks = chunk_document(doc, target=1)
    assert chunks[-1].heading_path == ["2 C"]


def test_page_labels_mapped():
    chunks = chunk_document(doc_nested(page_labels=["i", "ii", "1", "2"]), target=50)
    c = next(c for c in chunks if c.section == "8.8.12")
    assert (c.page_label_start, c.page_label_end) == ("1", "2")


def test_page_label_falls_back_to_page_number():
    c = next(c for c in chunk_document(doc_nested(), target=50) if c.section == "8.8.12")
    assert (c.page_label_start, c.page_label_end) == ("3", "4")


def test_html_chunk_has_anchor_and_no_pages():
    doc = ParsedDoc(
        [
            Block("heading", "1 Intro", anchor="intro", section="1", level=1),
            Block("text", "hello"),
            Block("heading", "2 Next", anchor="next", section="2", level=1),
            Block("text", "world"),
        ]
    )
    (c,) = chunk_document(doc)
    assert c.anchor == "intro"
    assert (c.page_start, c.page_end, c.page_label_start, c.page_label_end) == (None, None, None, None)


def test_front_matter_is_chunked_with_empty_path():
    doc = ParsedDoc(
        [
            Block("text", "Abstract text before any heading.", page=1),
            Block("heading", "1 Intro", page=1, section="1", level=1),
            Block("text", "body", page=1),
        ]
    )
    chunks = chunk_document(doc, target=5)
    assert chunks[0].heading_path == [] and chunks[0].section is None
    assert "Abstract text before any heading." in chunks[0].text
    assert chunks[1].heading_path == ["1 Intro"]


def test_empty_document():
    assert chunk_document(ParsedDoc([])) == []


def test_table_never_split_mid_row():
    chunks = chunk_document(doc_with_table(rows=400), target=500, cap=1024)
    assert len(chunks) > 1
    for c in chunks:
        table_lines = [l for l in c.text.splitlines() if l.startswith("|")]
        assert table_lines[0].startswith("| Field") and set(table_lines[1]) <= set("|-: ")
    rows = [l for c in chunks for l in c.text.splitlines() if l.startswith("| f")]
    assert rows == [f"| f{i} | {i} |" for i in range(400)]


def test_split_pieces_repeat_heading_and_fit():
    chunks = chunk_document(doc_with_table(rows=400), target=500, cap=1024)
    assert all(c.text.startswith("# 1 Syntax\n\n") for c in chunks)
    assert all(estimate_tokens(c.text) <= BUDGET for c in chunks)
    assert all(c.heading_path == ["1 Syntax"] and c.section == "1" for c in chunks)


def test_oversize_block_is_split_not_dropped():
    words = " ".join(f"w{i}" for i in range(6000))  # one paragraph, no sentence breaks
    chunks = chunk_document(doc_single_text(words), target=500, cap=1024)
    assert all(estimate_tokens(c.text) <= 1024 - 64 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert "w0 " in joined and "w5999" in joined
    assert set(joined.split()) == {f"w{i}" for i in range(6000)}


def test_oversize_text_splits_on_sentences():
    sentences = [f"Sentence number {i} ends here." for i in range(500)]
    chunks = chunk_document(doc_single_text(" ".join(sentences)), target=500, cap=1024)
    assert len(chunks) > 1
    assert all(c.text.endswith(".") for c in chunks)
    assert " ".join(c.text for c in chunks) == " ".join(sentences)


def test_unbroken_string_is_hard_windowed():
    blob = "a" * 10_000
    chunks = chunk_document(doc_single_text(blob), target=500, cap=1024)
    assert all(estimate_tokens(c.text) <= BUDGET for c in chunks)
    assert "".join(c.text for c in chunks) == blob


def test_oversize_list_splits_between_items():
    items = [f"- item number {i}" for i in range(600)]
    doc = ParsedDoc([Block("heading", "1 L", section="1", level=1), Block("list", "\n".join(items))])
    chunks = chunk_document(doc, target=500, cap=1024)
    assert len(chunks) > 1
    got = [l for c in chunks for l in c.text.splitlines() if l.startswith("- ")]
    assert got == items


GRID_HEADER = [
    "+======+================================+",
    "| ID   | Message                        |",
    "|      | (wrapped header cell)          |",
    "+======+================================+",
]


def _grid_rows(n: int) -> list[str]:
    """RFC-style grid table body rows, each two text lines plus its closing border."""
    return [f"| {i:<4} | MESSAGE_{i:<23}|\n|      | continued {i:<20} |\n+------+--------------------------------+"
            for i in range(n)]


def _assert_grid_pieces(texts: list[str], rows: list[str], lead: str, max_tokens: int) -> None:
    head = "\n".join(GRID_HEADER)
    assert len(texts) > 1
    for t in texts:
        assert t.startswith(lead + head + "\n") and estimate_tokens(t) <= max_tokens
    for row in rows:
        assert sum(row in t for t in texts) == 1  # every row intact, in exactly one piece
    body = [t[len(lead + head) + 1:] for t in texts]
    assert "\n".join(body) == "\n".join(rows)


def test_oversize_grid_table_splits_by_rows_with_header():
    rows = _grid_rows(150)
    doc = ParsedDoc([Block("heading", "9 Control Messages", page=1, section="9", level=1),
                     Block("text", "\n".join(GRID_HEADER + rows), page=1)])
    chunks = chunk_document(doc, target=500, cap=1024)
    _assert_grid_pieces([c.text for c in chunks], rows, "# 9 Control Messages\n\n", BUDGET)


def test_split_chunk_splits_grid_table_with_header():
    rows = _grid_rows(30)
    c = Chunk(0, "# 9 Control Messages\n\n" + "\n".join(GRID_HEADER + rows), ["9 Control Messages"], "9",
              None, None, None, None, None)
    pieces = split_chunk(c, 150)
    _assert_grid_pieces([p.text for p in pieces], rows, "# 9 Control Messages\n\n", 150)


def test_oversize_preformatted_block_keeps_line_breaks():
    lines = [f"   field_{i} (i),  // {'x' * 30}" for i in range(400)]
    chunks = chunk_document(doc_single_text("\n".join(lines)), target=500, cap=1024)
    assert len(chunks) > 1
    assert [l for c in chunks for l in c.text.split("\n")] == lines


def test_split_pieces_track_their_own_pages():
    blocks = [Block("heading", "1 Big", page=1, section="1", level=1)]
    blocks += [Block("text", _body(300, f"p{p}"), page=p) for p in range(1, 7)]
    chunks = chunk_document(ParsedDoc(blocks), target=500, cap=1024)
    assert len(chunks) > 1
    assert chunks[0].page_start == 1 and chunks[-1].page_end == 6
    assert all(c.page_start <= c.page_end for c in chunks)
    assert chunks[-1].page_start > 1


def test_split_chunk_noop_when_it_fits():
    c = Chunk(0, "# 1 A\n\nbody", ["1 A"], "1", 1, 1, "1", "1", None)
    assert split_chunk(c, 100) == [c]


def test_split_chunk_resplits_by_same_rules():
    text = "# 1 A\n\n" + " ".join(f"Sentence {i} is here." for i in range(300))
    c = Chunk(7, text, ["1 A"], "1", 2, 3, "ii", "iii", "a1")
    pieces = split_chunk(c, 100)
    assert len(pieces) > 1
    assert all(estimate_tokens(p.text) <= 100 for p in pieces)
    assert all(p.text.startswith("# 1 A\n\n") for p in pieces)
    for p in pieces:
        assert (p.heading_path, p.section, p.page_start, p.page_end) == (["1 A"], "1", 2, 3)
        assert (p.page_label_start, p.page_label_end, p.anchor) == ("ii", "iii", "a1")
    for i in range(300):
        assert f"Sentence {i} is here." in "\n".join(p.text for p in pieces)


def test_split_chunk_splits_table_with_header():
    rows = [f"| r{i} | {i} |" for i in range(200)]
    text = "\n".join(["| Field | Value |", "| --- | --- |"] + rows)
    c = Chunk(0, text, [], None, None, None, None, None, None)
    pieces = split_chunk(c, 150)
    assert len(pieces) > 1
    assert all(estimate_tokens(p.text) <= 150 for p in pieces)
    assert all(p.text.startswith("| Field | Value |\n| --- | --- |\n") for p in pieces)
    assert [l for p in pieces for l in p.text.splitlines() if l.startswith("| r")] == rows


def test_split_chunk_merged_chunk_keeps_heading_with_its_text():
    text = "# 1 A\n\n" + _body(40, "a") + "\n\n## 1.1 B\n\n" + _body(40, "b")
    c = Chunk(0, text, ["1 A"], "1", None, None, None, None, None)
    pieces = split_chunk(c, 60)
    assert len(pieces) > 1
    assert not pieces[0].text.rstrip().endswith("## 1.1 B")
    assert all(estimate_tokens(p.text) <= 60 for p in pieces)


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("a" * 7) == 2
    assert estimate_tokens("a" * 8) == 3


def test_chunker_version():
    assert CHUNKER_VERSION == "3"


def _h(text, section, level, page=1):
    return Block("heading", text, page=page, section=section, level=level)


def test_sibling_subsections_do_not_merge_across_their_parent():
    doc = ParsedDoc([_h("5 Frames", "5", 1), Block("text", _body(480, "z"), page=1),
                     _h("5.3 Ack", "5.3", 2), Block("text", _body(30, "a"), page=1),
                     _h("5.4 Congestion", "5.4", 2), Block("text", _body(30, "b"), page=1),
                     _h("6 Next", "6", 1), Block("text", _body(30, "c"), page=1)])
    chunks = chunk_document(doc, target=500)
    assert [c.sections for c in chunks] == [["5"], ["5.3", "5.4"], ["6"]]  # 6 is outside 5.3's parent
    doc2 = ParsedDoc([_h("5 Frames", "5", 1), _h("5.3 Ack", "5.3", 2), Block("text", _body(30, "a"), page=1),
                      _h("6.1 Other", "6.1", 2), Block("text", _body(30, "b"), page=1)])
    (c,) = chunk_document(doc2, target=1000)  # a top-level start may take in anything: cited as a range
    assert c.sections == ["5", "5.3", "6.1"]
    assert [u for u in chunk_document(doc2, target=1)][-1].heading_path == ["6.1 Other"]  # not under "5 Frames"


def test_child_merges_into_its_parent_and_records_both():
    doc = ParsedDoc([_h("7.6 Persistent congestion", "7.6", 2), Block("text", _body(40, "a"), page=1),
                     _h("7.6.1 Duration", "7.6.1", 3), Block("text", _body(40, "b"), page=1)])
    (c,) = chunk_document(doc, target=500)
    assert (c.section, c.sections) == ("7.6", ["7.6", "7.6.1"])


def test_unnumbered_subheading_inherits_the_enclosing_section():
    doc = ParsedDoc([_h("4.2.3 Efficiency", "4.2.3", 3), Block("text", _body(600, "a"), page=1),
                     _h("Operational Efficiency Ranges", None, 4), Block("text", _body(600, "b"), page=2),
                     _h("References", None, 4), Block("text", _body(600, "c"), page=3)])
    chunks = chunk_document(doc, target=500)
    by_head = {c.heading_path[-1]: c.section for c in chunks}
    assert by_head["Operational Efficiency Ranges"] == "4.2.3"
    assert by_head["References"] is None  # back matter is not part of the last section


def test_unnumbered_chapter_titles_become_the_root_of_their_chapter():
    doc = ParsedDoc([
        _h("INTRODUCTION AND RESEARCH SCOPE", None, 1), _h("1.5 Thesis Outline", "1.5", 2),
        Block("text", _body(600, "a")), _h("Sub", None, 3), Block("text", _body(600, "s")),
        _h("Chapter 2", None, 3), _h("BACKGROUND AND STATE OF THE ART", None, 3), Block("text", _body(600, "b")),
        _h("2.1 Foundations", "2.1", 2), Block("text", _body(600, "c")),
    ])
    chunks = chunk_document(doc, target=500)
    paths = [c.heading_path for c in chunks]
    assert ["INTRODUCTION AND RESEARCH SCOPE", "1.5 Thesis Outline"] in paths
    assert ["BACKGROUND AND STATE OF THE ART", "2.1 Foundations"] in paths
    assert all(not (p[:1] == ["INTRODUCTION AND RESEARCH SCOPE"] and len(p) > 1 and p[1].startswith("2.")) for p in paths)
    sub = next(c for c in chunks if "s alpha" in c.text)
    assert (sub.heading_path, sub.section) == (["INTRODUCTION AND RESEARCH SCOPE", "1.5 Thesis Outline", "Sub"], "1.5")
    chapter = next(c for c in chunks if "b alpha" in c.text)
    assert chapter.heading_path == ["BACKGROUND AND STATE OF THE ART"] and chapter.section is None


def test_top_level_numbering_change_keeps_normal_pops():
    doc = ParsedDoc([_h("1 Intro", "1", 1), Block("text", "a"), _h("2 Conventions", "2", 1), Block("text", "b"),
                     _h("2.1 Terms", "2.1", 2), Block("text", "c")])
    chunks = chunk_document(doc, target=1)
    assert chunks[-1].heading_path == ["2 Conventions", "2.1 Terms"]


def test_appendix_subsection_stays_under_its_appendix():
    doc = ParsedDoc([_h("9. Security", "9", 1), Block("text", "a"), _h("Appendix A.  Changes", "Appendix A", 1),
                     Block("text", "b"), _h("A.1.  Since -17", "A.1", 2), Block("text", "c")])
    assert chunk_document(doc, target=1)[-1].heading_path == ["Appendix A.  Changes", "A.1.  Since -17"]
