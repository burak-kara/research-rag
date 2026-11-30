import pytest
from conftest import chunk, doc_rec, unit_vec

from research_rag.quote import NOTE, edition_family, quote_key, tool_verify_quote
from research_rag.store import Store

TAIL_OF_CHUNK_0 = "A sender MUST NOT exceed the congestion window"
HEAD_OF_CHUNK_1 = "unless the packet is sent on a probe timeout."
ONLY_IN_02 = "Relays MUST forward the new FETCH_HEADER without delay."
CONT_TAIL = "CUBIC updates W_max and reduces the window"
CONT_HEAD = "immediately upon entering loss recovery."


def _put(store, doc_id, texts, cite_as=None, sections=None):
    store.replace_document(
        doc_rec(doc_id, type="ietf-draft", cite_as=cite_as or doc_id),
        [(chunk(i, t, ["H"], section=(sections or [None] * len(texts))[i]), unit_vec(i), 8)
         for i, t in enumerate(texts)])


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "q.sqlite")
    _put(s, "hls", ["The EXT-X-PART tag identifies a Partial Segment.", "A part of the playlist"],
         cite_as="RFC 8216bis-15", sections=["4.4.4.9", "4.1"])
    _put(s, "doc", ["## 7.  Congestion Control\n\nIntro text. " + TAIL_OF_CHUNK_0,
                    HEAD_OF_CHUNK_1 + " More text follows here."], sections=["7", "7"])
    # a continuation chunk repeats its section's heading line at the top, as the chunker does
    _put(s, "cubic", ["## 4.6.  Multiplicative Decrease\n\nWhen a congestion event is detected, " + CONT_TAIL,
                      "## 4.6.  Multiplicative Decrease\n\n" + CONT_HEAD,
                      "## 4.7.  Fast Convergence\n\nTo improve convergence speed, CUBIC uses a heuristic."],
         sections=["4.6", "4.6", "4.7"])
    _put(s, "draft-x-01", ["Relays forward objects in order. Nothing else is said here."])
    _put(s, "draft-x-02", ["Relays forward objects in order. " + ONLY_IN_02])
    _put(s, "draft-y-02", [ONLY_IN_02])  # another draft family: never an edition of draft-x
    yield s
    s.close()


def test_quote_key_ignores_layout_not_words():
    assert quote_key("re-\ntrans­mitted  “packets”") == quote_key("retransmitted packets")
    assert quote_key("ﬁle") == quote_key("file")
    assert quote_key("MUST NOT send") != quote_key("MUST send")
    assert quote_key("MUST") != quote_key("must")


def test_edition_family():
    assert edition_family("draft-ietf-moq-transport-22") == edition_family("draft-ietf-moq-transport-23")
    assert edition_family("draft-x-01") != edition_family("draft-y-02")
    assert edition_family("rfc9000") is None


def test_verify_quote_finds_exact_sentence(store):
    out = tool_verify_quote(store, "hls", "The EXT-X-PART tag identifies a Partial Segment.")
    assert out["found"] and len(out["chunks"]) == 1
    assert out["chunks"][0]["citation"].startswith("RFC 8216bis-15")
    assert out["other_editions"] == [] and NOTE in out["note"]


def test_verify_quote_spans_chunk_boundary(store):  # quote = end of ord 0 + start of ord 1
    out = tool_verify_quote(store, "doc", TAIL_OF_CHUNK_0 + " " + HEAD_OF_CHUNK_1)
    assert out["found"] and len(out["chunks"]) == 2


def test_verify_quote_spans_repeated_heading(store):  # ord 1 repeats ord 0's heading line
    out = tool_verify_quote(store, "cubic", CONT_TAIL + " " + CONT_HEAD)
    assert out["found"] and len(out["chunks"]) == 2


def test_verify_quote_keeps_real_headings(store):  # a new section's heading is document text
    out = tool_verify_quote(store, "cubic", CONT_HEAD + " 4.7. Fast Convergence To improve convergence speed")
    assert out["found"] and len(out["chunks"]) == 2


def test_verify_quote_reports_other_edition(store):  # sentence only in draft-x-02, asked of draft-x-01
    out = tool_verify_quote(store, "draft-x-01", ONLY_IN_02)
    assert not out["found"] and out["chunks"] == [] and out["other_editions"] == ["draft-x-02"]


def test_verify_quote_changed_word_fails(store):
    assert not tool_verify_quote(store, "hls", "The EXT-X-PART tag identifies a Full Segment.")["found"]


def test_verify_quote_too_short_unknown_doc_and_empty(store):
    assert "too short" in tool_verify_quote(store, "hls", "EXT-X-PART")["note"]
    assert "Unknown" in tool_verify_quote(store, "nope", "x" * 40)["note"]
    out = tool_verify_quote(store, "hls", "  — “” ")
    assert not out["found"] and "Empty" in out["note"] and NOTE in out["note"]


def test_doc_chunks_in_order(store):
    assert [c.ord for c in store.doc_chunks("cubic")] == [0, 1, 2]
    assert store.doc_chunks("nope") == []
