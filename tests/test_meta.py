import json

import httpx
import pytest

from conftest import put
from research_rag import cli
from research_rag.bib import load_bib
from research_rag.manifest import Entry, Manifest
from research_rag.meta import (Registry, discover_ids, format_cite_as, match_bib, propose, run_meta)


def entry(id="p", path="papers/p.pdf", title=None, cite_as=None, type="paper", origin=None, edition=None, **kw):
    title = title if title is not None else path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return Entry(id=id, path=path, sha256="s", title=title, cite_as=cite_as or title, type=type,
                 edition=edition, origin=origin, added="2026-11-29", **kw)


BIB = b"""@inproceedings{kara2023studying,
    author = {Kara, Burak and Simon, Gwendal},
    doi    = {10.1145/3593908.3593944},
    title  = {Studying Green Video Distribution as a Whole},
    year   = {2023}
}
@misc{spiteri2016bola,
    author       = {Spiteri, Kevin and Urgaonkar, Rahul and Sitaraman, Ramesh K.},
    howpublished = {arXiv:1601.06748},
    title        = {{BOLA}: Near-Optimal Bitrate Adaptation for Online Videos},
    year         = {2016}
}
@misc{draft-moqt-18,
    author = {Nandakumar, Suhas},
    note   = {Internet-Draft draft-ietf-moq-transport-18, work in progress},
    title  = {Media over {QUIC} Transport},
    year   = {2026}
}
@misc{draft-moqt-17,
    howpublished = {[Online] Available: \\url{https://datatracker.ietf.org/doc/draft-ietf-moq-transport/17/}},
    title        = {Media over {QUIC} Transport},
    year         = 2026
}
@misc{draft-moqt-23,
    author = {Nandakumar, Suhas},
    note   = {Internet-Draft draft-ietf-moq-transport-23, work in progress},
    title  = {Media over {QUIC} Transport},
    year   = {2026}
}
@misc{rfc9000,
    author = {Iyengar, J. and Thomson, M.},
    title  = {{QUIC}: A {UDP}-Based Multiplexed and Secure Transport},
    note   = {RFC 9000},
    year   = {2021}
}
@book{osborne1994course,
    author = {Osborne, Martin J. and Rubinstein, Ariel},
    title  = {A Course in Game Theory},
    year   = {1994},
    file   = {books/osborne.pdf}
}
"""


@pytest.fixture
def bib(cfg):
    put(cfg, "references.bib", BIB)
    return load_bib(cfg.library_dir)


# --- discovery / formatting ---------------------------------------------------------------

def test_discover_ids_sources_and_precedence():
    e = entry(id="3593908-3593944", origin="https://doi.org/10.1000/ORIGIN", doi="10.1000/manifest")
    ids = discover_ids(e, ["Header doi: 10.5555/page1.", "References 10.9999/ref"])
    assert ids.dois == (("10.1000/manifest", "manifest"), ("10.1000/origin", "origin"),
                        ("10.1145/3593908.3593944", "acm-id"), ("10.5555/page1", "pdf-page-1"))
    assert discover_ids(entry(origin="https://arxiv.org/pdf/1601.06748v3")).arxiv == "1601.06748"
    assert discover_ids(entry(path="papers/2608.10741v1.pdf")).arxiv == "2608.10741"


def test_reference_list_doi_on_page_2_is_not_preferred():
    ids = discover_ids(entry(), ["No identifier on the title page", "[1] doi 10.9999/ref"])
    assert ids.dois == (("10.9999/ref", "pdf-page-2"),)  # found, but only as a weak (review) source
    ids = discover_ids(entry(), ["DOI 10.1111/mine", "[1] 10.9999/ref"])
    assert [d for d, _ in ids.dois] == ["10.1111/mine"]


@pytest.mark.parametrize("families,year,expected", [
    (["Kara"], "2023", "Kara 2023"),
    (["Kara", "Simon"], "2024", "Kara and Simon 2024"),
    (["Kara", "Simon", "Tuffin"], "2026", "Kara et al. 2026"),
    (["van der Berg"], "2020", "van der Berg 2020"),
    (["DASH-IF"], None, "DASH-IF"),
    ([], "2020", None),
])
def test_format_cite_as(families, year, expected):
    assert format_cite_as(families, year) == expected


# --- BibTeX matching ---------------------------------------------------------------------

def test_match_rules(bib):
    def rule(e, pages=None):
        m = match_bib(e, bib, discover_ids(e, pages))
        return (m.entry.key, m.rule, m.certain) if m else None

    assert rule(entry(path="books/osborne.pdf")) == ("osborne1994course", "file", True)
    assert rule(entry(id="3593908-3593944")) == ("kara2023studying", "doi", True)
    assert rule(entry(origin="https://arxiv.org/abs/1601.06748")) == ("spiteri2016bola", "arxiv", True)
    assert rule(entry(title="BOLA: Near-Optimal Bitrate Adaptation for Online Videos")) == \
        ("spiteri2016bola", "title", True)
    assert rule(entry(title="Studying Green Video Distribution as Whole")) == ("kara2023studying", "fuzzy", False)
    assert rule(entry(bibkey="rfc9000")) == ("rfc9000", "linked", True)
    assert rule(entry()) is None  # default title, no identifier


def test_drafts_match_by_exact_edition_only(bib):
    def key(id):
        e = entry(id=id, path=f"ietf-drafts/{id}.txt", type="ietf-draft", title="Media over QUIC Transport")
        m = match_bib(e, bib, discover_ids(e))
        return m.entry.key if m else None

    assert key("draft-ietf-moq-transport-23") == "draft-moqt-23"
    assert key("draft-ietf-moq-transport-18") == "draft-moqt-18"
    assert key("draft-ietf-moq-transport-17") == "draft-moqt-17"  # datatracker URL form
    assert key("draft-ietf-moq-transport-2") is None  # not a prefix match of -23
    assert key("draft-ietf-moq-transport-22") is None  # same title, no entry for this edition
    assert key("rfc9000") == "rfc9000"


# --- registry clients --------------------------------------------------------------------

CROSSREF = {"message": {"DOI": "10.1145/3098822.3098843", "title": ["Neural Adaptive Video Streaming with Pensieve"],
                        "author": [{"family": "Mao", "given": "Hongzi"}, {"family": "Netravali", "given": "Ravi"},
                                   {"family": "Alizadeh", "given": "Mohammad"}],
                        "issued": {"date-parts": [[2017, 8, 7]]}}}
CROSSREF_BIB = "@inproceedings{Mao_2017, title={Neural Adaptive Video Streaming with Pensieve}, year={2017}}"
ARXIV = b"""<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns="http://www.w3.org/2005/Atom"><entry>
  <title>BOLA: Near-Optimal Bitrate
   Adaptation for Online Videos</title>
  <published>2016-01-25T20:13:07Z</published>
  <author><name>Kevin Spiteri</name></author><author><name>Rahul Urgaonkar</name></author>
</entry></feed>"""


def transport(routes: dict):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        for prefix, response in routes.items():
            if str(request.url).startswith(prefix):
                return response(request) if callable(response) else response
        return httpx.Response(404)

    t = httpx.MockTransport(handler)
    t.calls = calls
    return t


def test_crossref_success_with_bibtex():
    t = transport({"https://api.crossref.org/works/10.1145/3098822.3098843/transform":
                   httpx.Response(200, text=CROSSREF_BIB),
                   "https://api.crossref.org/works/10.1145/3098822.3098843": httpx.Response(200, json=CROSSREF)})
    w = Registry(t).crossref("10.1145/3098822.3098843")
    assert (w.title, w.year, w.authors[0], w.bibtex) == (
        "Neural Adaptive Video Streaming with Pensieve", "2017", ("Mao", "Hongzi"), CROSSREF_BIB)


@pytest.mark.parametrize("response,error", [
    (httpx.Response(404), None),
    (httpx.Response(500), "HTTP 500"),
    (httpx.Response(200, text="not json"), "malformed"),
    (httpx.Response(200, json={"message": {"title": []}}), None),
])
def test_crossref_failures_return_none(response, error):
    r = Registry(transport({"https://api.crossref.org/": response}))
    assert r.crossref("10.1000/x") is None
    assert (error is None and r.errors == []) or (error and error in r.errors[0])


def test_crossref_timeout_is_recorded():
    def timeout(request):
        raise httpx.ConnectTimeout("slow", request=request)
    r = Registry(httpx.MockTransport(timeout))
    assert r.crossref("10.1000/x") is None and "ConnectTimeout" in r.errors[0]


def test_crossref_missing_authors_and_year():
    msg = {"message": {"title": ["T"], "DOI": "10.1000/x"}}
    w = Registry(transport({"https://api.crossref.org/works/10.1000/x": httpx.Response(200, json=msg)})).crossref("10.1000/x")
    assert (w.authors, w.year) == ((), None)


def test_arxiv_parses_atom():
    w = Registry(transport({"https://export.arxiv.org/api/query": httpx.Response(200, content=ARXIV)}),
                 arxiv_delay=0).arxiv("1601.06748")
    assert w.title == "BOLA: Near-Optimal Bitrate Adaptation for Online Videos"
    assert (w.year, w.authors[0], w.arxiv) == ("2016", ("Spiteri", "Kevin"), "1601.06748")


# --- proposals ---------------------------------------------------------------------------

def test_bib_match_proposes_fields_and_rewrites_only_default_cite_as(bib):
    p = propose(entry(id="3593908-3593944"), bib, None)
    assert (p.source, p.bibkey, p.doi, p.year) == ("bib:doi", "kara2023studying", "10.1145/3593908.3593944", "2023")
    assert p.authors == ["Kara, Burak", "Simon, Gwendal"]
    assert (p.title, p.cite_as) == ("Studying Green Video Distribution as a Whole", "Kara and Simon 2023")
    assert p.reembeds and p.new_bibtex is None

    hand = propose(entry(id="3593908-3593944", title="Studying green video", cite_as="Kara et al. 2022"), bib, None)
    assert (hand.title, hand.cite_as) == (None, None) and not hand.reembeds
    assert hand.notes == ["year in cite_as (2022) differs from bib:doi (2023)"]


def test_network_fallback_builds_a_bibtex_entry(bib):
    t = transport({"https://api.crossref.org/works/10.1145/3098822.3098843/transform": httpx.Response(200, text=CROSSREF_BIB),
                   "https://api.crossref.org/works/10.1145/3098822.3098843": httpx.Response(200, json=CROSSREF)})
    e = entry(id="3098822-3098843", title="Neural adaptive video streaming with Pensieve", cite_as="Mao et al. 2017")
    p = propose(e, bib, Registry(t))
    assert (p.source, p.bibkey, p.certain) == ("crossref:acm-id", "mao2017neural", True)
    assert p.new_bibtex.startswith("@inproceedings{mao2017neural,")
    assert p.cite_as is None  # hand-set cite_as is kept


def test_registry_title_disagreement_needs_review(bib):
    t = transport({"https://api.crossref.org/works/10.1000/x": httpx.Response(200, json=CROSSREF)})
    p = propose(entry(title="Something else entirely", doi="10.1000/x"), bib, Registry(t))
    assert not p.certain and p.notes[0].startswith("registry title differs")


def test_pdf_text_doi_with_default_title_needs_review(bib):
    t = transport({"https://api.crossref.org/works/10.1145/3098822.3098843": httpx.Response(200, json=CROSSREF)})
    p = propose(entry(), bib, Registry(t), page_texts=["doi 10.1145/3098822.3098843"])
    assert p.source == "crossref:pdf-page-1" and not p.certain


def test_title_search_is_opt_in(bib):
    search = {"message": {"items": [CROSSREF["message"]]}}
    t = transport({"https://api.crossref.org/works?": httpx.Response(200, json=search)})
    e = entry(title="Neural Adaptive Video Streaming with Pensieve")
    assert propose(e, load_bib_empty(), Registry(t)).bibkey is None and t.calls == []
    p = propose(e, load_bib_empty(), Registry(t), title_search=True)
    assert p.source == "crossref-title" and p.doi == "10.1145/3098822.3098843"
    assert p.certain is False and p.notes[-1].startswith("title search hit, review it")  # exact title, still review


def load_bib_empty():
    from research_rag.bib import BibIndex
    return BibIndex()


# --- run_meta / CLI ----------------------------------------------------------------------

def _manifest(cfg, *entries):
    rows = [{k: v for k, v in e.__dict__.items() if v is not None or k in
             ("edition", "origin")} for e in entries]
    (cfg.library_dir / "manifest.json").write_text(json.dumps({"entries": rows}))


def test_dry_run_writes_nothing_and_apply_writes(cfg, bib):
    _manifest(cfg, entry(id="3593908-3593944", path="papers/3593908.3593944.pdf"),
              entry(id="fuzzy", title="Studying Green Video Distribution as Whole", cite_as="Kara 2023x"))
    before = (cfg.library_dir / "manifest.json").read_text()
    r = run_meta(cfg, offline=True)
    assert [p.id for p in r.proposals] == ["3593908-3593944", "fuzzy"]
    assert (cfg.library_dir / "manifest.json").read_text() == before

    r = run_meta(cfg, offline=True, apply=True)
    assert r.applied == ["3593908-3593944"]  # the fuzzy match is shown, not applied
    e = Manifest.load(cfg).by_id("3593908-3593944")
    assert (e.bibkey, e.cite_as, e.year) == ("kara2023studying", "Kara and Simon 2023", "2023")
    assert Manifest.load(cfg).by_id("fuzzy").bibkey is None

    r = run_meta(cfg, ids=["fuzzy"], offline=True, apply=True)  # naming it applies the review item
    assert r.applied == ["fuzzy"] and Manifest.load(cfg).by_id("fuzzy").cite_as == "Kara 2023x"


def test_apply_inserts_network_entries_into_references_bib(cfg, bib):
    _manifest(cfg, entry(id="3098822-3098843", title="Neural Adaptive Video Streaming with Pensieve",
                         cite_as="Mao et al. 2017"))
    t = transport({"https://api.crossref.org/works/10.1145/3098822.3098843/transform": httpx.Response(200, text=CROSSREF_BIB),
                   "https://api.crossref.org/works/10.1145/3098822.3098843": httpx.Response(200, json=CROSSREF)})
    path = cfg.library_dir / "references.bib"
    run_meta(cfg, transport=t)
    assert path.read_bytes() == BIB  # a dry run leaves the file alone
    run_meta(cfg, apply=True, transport=t)
    new = load_bib(cfg.library_dir).get("mao2017neural")
    assert new.source == "references.bib" and not (cfg.library_dir / "fetched.bib").exists()
    assert path.read_text().replace(new.text + "\n\n", "", 1).encode() == BIB  # every other byte is unchanged
    assert path.read_text().index("{mao2017neural,") < path.read_text().index("@misc{spiteri2016bola")  # first key after it
    assert run_meta(cfg, transport=t).proposals == []  # complete entries are not re-proposed


def test_new_key_that_differs_only_in_case_gets_a_number(cfg):
    put(cfg, "references.bib", b"@misc{Mao2017Neural,\n    title = {Other Work}\n}\n")
    _manifest(cfg, entry(id="p", title="Neural Adaptive Video Streaming with Pensieve", doi="10.1145/3098822.3098843"))
    t = transport({"https://api.crossref.org/works/10.1145/3098822.3098843": httpx.Response(200, json=CROSSREF)})
    r = run_meta(cfg, transport=t, apply=True)
    assert r.proposals[0].bibkey == "mao2017neural2"
    assert [e.key for e in load_bib(cfg.library_dir).entries.values()] == ["Mao2017Neural", "mao2017neural2"]


def test_own_work_is_never_title_searched_unless_named(cfg):
    _manifest(cfg, entry(id="sub", path="own-work/sub.pdf", title="Secret Submission Title"))
    t = transport({})
    run_meta(cfg, title_search=True, transport=t)
    assert t.calls == []
    run_meta(cfg, ids=["sub"], title_search=True, transport=t)
    assert any("query.bibliographic=Secret" in c for c in t.calls)


def test_cli_meta_unknown_id_exits_2(cfg, capsys):
    assert cli.main(["meta", "--offline", "--id", "nope"]) == 2
    assert "unknown document id" in capsys.readouterr().err


def test_cli_meta_prints_proposals(cfg, bib, capsys):
    _manifest(cfg, entry(id="3593908-3593944"))
    assert cli.main(["meta", "--offline"]) == 0
    out = capsys.readouterr().out
    assert "3593908-3593944\tbib:doi\tkara2023studying" in out and "re-embed" in out and "dry run" in out


def test_year_check_ignores_numbers_that_are_not_years(bib):
    e = entry(title="BOLA: Near-Optimal Bitrate Adaptation for Online Videos", cite_as="ITU-T Y.1910 (2016)")
    assert propose(e, bib, None).notes == []
    e = entry(title="BOLA: Near-Optimal Bitrate Adaptation for Online Videos", cite_as="Spiteri et al. 2015b")
    assert propose(e, bib, None).notes == ["year in cite_as (2015) differs from bib:title (2016)"]


def test_pdf_text_is_read_only_when_needed(bib):
    reads = []
    def pages():
        reads.append(1)
        return ["doi 10.1145/3593908.3593944"]
    assert propose(entry(id="3593908-3593944"), bib, None, page_texts=pages).bibkey == "kara2023studying"
    assert reads == []
    assert propose(entry(), bib, None, page_texts=pages).bibkey == "kara2023studying"
    assert reads == [1]


DATATRACKER = """%% You should probably cite draft-ietf-moq-transport-23 instead of this revision.
@techreport{ietf-moq-transport-22,
    number =    {draft-ietf-moq-transport-22},
    type =      {Internet-Draft},
    author =    {Suhas Nandakumar and Victor Vasiliev},
    title =     {{Media over QUIC Transport}},
    year =      2026,
    abstract =  {A long abstract.},
}
"""


def test_drafts_fall_back_to_datatracker_bibtex(bib):
    t = transport({"https://datatracker.ietf.org/doc/draft-ietf-moq-transport/22/bibtex/":
                   httpx.Response(200, text=DATATRACKER)})
    e = entry(id="draft-ietf-moq-transport-22", path="ietf-drafts/draft-ietf-moq-transport-22.txt",
              type="ietf-draft", title="Media over QUIC Transport", cite_as="draft-ietf-moq-transport-22")
    p = propose(e, bib, Registry(t))
    assert (p.source, p.bibkey, p.year, p.certain) == ("datatracker", "ietf-moq-transport-22", "2026", True)
    assert p.authors == ["Suhas Nandakumar", "Victor Vasiliev"]
    assert "abstract" not in p.new_bibtex and p.new_bibtex.startswith("@techreport{ietf-moq-transport-22,")
    assert p.cite_as is None  # the draft name stays the citation


def test_rfc_uses_datatracker_rfc_url(bib):
    t = transport({"https://datatracker.ietf.org/doc/rfc9221/bibtex/":
                   httpx.Response(200, text="@misc{rfc9221, title={{An Unreliable Datagram Extension to QUIC}}, year=2022, doi={10.17487/RFC9221}}")})
    e = entry(id="rfc9221", path="rfcs/rfc9221.txt", type="ietf-draft", title="An Unreliable Datagram Extension to QUIC")
    p = propose(e, bib, Registry(t))
    assert (p.bibkey, p.doi) == ("rfc9221", "10.17487/rfc9221")


def test_network_hit_for_a_known_doi_links_the_existing_entry(bib):
    known = {"message": {**CROSSREF["message"], "DOI": "10.1145/3593908.3593944",
                         "title": ["Studying Green Video Distribution as a Whole"]}}
    t = transport({"https://api.crossref.org/works/10.1000/slides": httpx.Response(200, json=known)})
    p = propose(entry(title="Studying green video distribution as a whole (slides)", doi="10.1000/slides"),
                bib, Registry(t))
    assert (p.bibkey, p.new_bibtex) == ("kara2023studying", None)


def test_two_documents_of_one_work_share_one_new_entry(cfg, bib):
    t = transport({"https://api.crossref.org/works/10.1145/3098822.3098843": httpx.Response(200, json=CROSSREF)})
    _manifest(cfg, entry(id="a", title="Neural Adaptive Video Streaming with Pensieve", doi="10.1145/3098822.3098843"),
              entry(id="b", path="papers/b.pdf", title="Neural adaptive video streaming with Pensieve",
                    doi="10.1145/3098822.3098843"))
    r = run_meta(cfg, transport=t, apply=True)
    assert [p.bibkey for p in r.proposals] == ["mao2017neural", "mao2017neural"]
    assert (cfg.library_dir / "references.bib").read_bytes().count(b"@") == BIB.count(b"@") + 1


def test_network_hit_with_a_known_title_links_the_existing_entry(bib):
    other = {"message": {"DOI": "10.1000/slides", "title": ["Studying Green Video Distribution as a Whole"]}}
    t = transport({"https://api.crossref.org/works/10.1000/slides": httpx.Response(200, json=other)})
    p = propose(entry(title="Studying green video distribution as a whole", doi="10.1000/slides"), bib, Registry(t))
    assert (p.bibkey, p.new_bibtex) == ("kara2023studying", None)


def test_tidy_bibtex_makes_registry_entries_safe_for_plain_bibtex():
    from research_rag.meta import tidy_bibtex
    raw = ("@inproceedings{Wu_2025, series={HPDC ’25}, title={CarbonEdge}, year={2025}, month=July, "
           "pages={1–13}, abstract={long}, note={}, url={http://dx.doi.org/10.1145/x}}")
    out = tidy_bibtex(raw, "wu2025carbonedge")
    assert out.startswith("@inproceedings{wu2025carbonedge,\n")
    assert "month  = jul" in out and "pages  = {1--13}" in out and "year   = 2025" in out
    assert "abstract" not in out and "note" not in out


def test_undated_datatracker_edition_takes_the_date_from_the_draft(bib):
    undated = ("%% You should probably cite draft-ietf-moq-msf-02 instead of this revision.\n"
               "@techreport{ietf-moq-msf-01, number = {draft-ietf-moq-msf-01}, author = {Will Law},\n"
               "  title = {{MOQT Streaming Format}}, year = , month = , day = ,}\n")
    t = transport({"https://datatracker.ietf.org/doc/draft-ietf-moq-msf/01/bibtex/": httpx.Response(200, text=undated)})
    header = "Internet-Draft    Akamai\nExpires: 4 December 2026     Cisco\n                    2 June 2026\n"
    e = entry(id="draft-ietf-moq-msf-01", path="ietf-drafts/draft-ietf-moq-msf-01.txt", type="ietf-draft",
              title="MOQT Streaming Format", cite_as="draft-ietf-moq-msf-01")
    p = propose(e, bib, Registry(t), draft_header=lambda: header)
    assert p.year == "2026" and "year   = 2026" in p.new_bibtex and "month  = jun" in p.new_bibtex
    assert "day" not in p.new_bibtex
    assert "title  = {{MOQT Streaming Format}}" in p.new_bibtex  # case protection survives


# --- propose: lookup order and fallbacks --------------------------------------------------

def test_offline_without_a_bib_match_only_notes_it():
    p = propose(entry(title="Unmatched work"), load_bib_empty(), None)
    assert (p.source, p.bibkey, p.notes) == (None, None, ["no BibTeX match (offline)"])


def test_draft_with_no_datatracker_record_and_no_identifier_is_not_found():
    t = transport({})
    e = entry(id="draft-x-y-01", path="ietf-drafts/draft-x-y-01.txt", type="ietf-draft", title="X Y")
    p = propose(e, load_bib_empty(), Registry(t))
    assert (p.source, p.bibkey, p.notes) == (None, None, ["no BibTeX match and no identifier"])
    assert t.calls == ["https://datatracker.ietf.org/doc/draft-x-y/01/bibtex/"]


def test_crossref_miss_falls_through_to_the_next_doi():
    t = transport({"https://api.crossref.org/works/10.1145/3098822.3098843": httpx.Response(200, json=CROSSREF)})
    e = entry(title="Neural Adaptive Video Streaming with Pensieve", doi="10.1000/miss",
              origin="https://doi.org/10.1145/3098822.3098843")
    p = propose(e, load_bib_empty(), Registry(t))
    assert (p.source, p.bibkey, p.certain) == ("crossref:origin", "mao2017neural", True)


def test_every_identifier_missing_lists_them_all():
    e = entry(title="Some title", doi="10.1000/miss", origin="https://arxiv.org/abs/1601.06748")
    p = propose(e, load_bib_empty(), Registry(transport({}), arxiv_delay=0))
    assert (p.source, p.bibkey, p.notes) == (None, None, ["not found: 10.1000/miss, 1601.06748"])


def test_arxiv_hit_with_default_title_is_certain_and_builds_an_entry():
    t = transport({"https://export.arxiv.org/api/query": httpx.Response(200, content=ARXIV)})
    p = propose(entry(path="papers/1601.06748.pdf"), load_bib_empty(), Registry(t, arxiv_delay=0))
    assert (p.source, p.bibkey, p.certain, p.notes) == ("arxiv", "spiteri2016bola", True, [])
    assert p.title == "BOLA: Near-Optimal Bitrate Adaptation for Online Videos"
    assert p.cite_as == "Spiteri and Urgaonkar 2016"
    assert "eprint        = {1601.06748}" in p.new_bibtex and "archiveprefix = {arXiv}" in p.new_bibtex
