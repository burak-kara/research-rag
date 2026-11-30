"""Check a quoted sentence against a document's indexed text."""

import re
import unicodedata

from research_rag.citation import format_citation
from research_rag.store import ChunkRecord, Store

MIN_QUOTE_CHARS = 20  # letters and digits in the quote's key
NOTE = "Checked against the indexed text, not the source file; take clause and step numbers from the source file."

_KEEP = re.compile(r"[^\W_]")
_EDITION = re.compile(r"draft-(.+)-\d{2}")


def quote_key(text: str) -> str:
    """Letters and digits only, after NFKC: layout, punctuation, hyphenation and ligatures do not count.

    Case is kept, because RFC 2119 keywords are upper case.
    """
    return "".join(_KEEP.findall(unicodedata.normalize("NFKC", text)))


def edition_family(doc_id: str) -> str | None:
    """The draft name without its edition number, or None for a document that is not an Internet-Draft."""
    m = _EDITION.fullmatch(doc_id)
    return m.group(1) if m else None


def _texts(chunks: list[ChunkRecord]) -> list[str]:
    """Chunk texts without the heading line the chunker repeats atop a section's continuation chunks."""
    out, last = [], None
    for ch in chunks:
        text = ch.text
        first, _, rest = text.partition("\n")
        if last is not None and first == last:
            text = rest
        heads = [line for line in text.split("\n") if line.startswith("#")]
        last = heads[-1] if heads else last
        out.append(text)
    return out


def _find(chunks: list[ChunkRecord], key: str) -> list[ChunkRecord]:
    """The chunks that the first match of `key` in the joined document text overlaps (empty if none)."""
    keys = [quote_key(t) for t in _texts(chunks)]
    at = "".join(keys).find(key)
    if at < 0:
        return []
    hit, start = [], 0
    for ch, k in zip(chunks, keys, strict=True):
        end = start + len(k)
        if k and start < at + len(key) and end > at:
            hit.append(ch)
        start = end
    return hit


def _result(found: bool, chunks: list[dict], other: list[str], note: str | None) -> dict:
    return {"found": found, "chunks": chunks, "other_editions": other,
            "note": f"{note} {NOTE}" if note else NOTE}


def tool_verify_quote(store: Store, doc_id: str, quote: str) -> dict:
    key = quote_key(quote)
    if not key:
        return _result(False, [], [], "Empty quote: it has no letters or digits.")
    if len(key) < MIN_QUOTE_CHARS:
        return _result(False, [], [], f"Quote too short: give at least {MIN_QUOTE_CHARS} letters or digits.")
    doc = store.doc(doc_id)
    if doc is None:
        return _result(False, [], [], f"Unknown doc_id {doc_id}; list_documents shows the ids.")
    hit = _find(store.doc_chunks(doc_id), key)
    if hit:
        return _result(True, [{"chunk_id": c.id, "citation": format_citation(doc, c)} for c in hit], [], None)
    family = edition_family(doc_id)
    other = sorted(d.id for d in store.docs() if family and d.id != doc_id and edition_family(d.id) == family
                   and _find(store.doc_chunks(d.id), key))
    note = f"Not found in {doc_id}." + (f" Found in: {', '.join(other)}." if other else "")
    return _result(False, [], other, note)
