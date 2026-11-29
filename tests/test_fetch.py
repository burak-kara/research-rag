import httpx
import pytest

from conftest import put
from fixtures.make_pdf import make_pdf
from research_rag import cli
from research_rag.bib import load_bib
from research_rag.fetch import is_document, run_fetch, title_coverage
from research_rag.manifest import Manifest

BIB = b"""@inproceedings{huang2014bba,
    author = {Huang, Te-Yuan and Johari, Ramesh},
    doi    = {10.1145/2619239.2626296},
    title  = {A Buffer-Based Approach to Rate Adaptation},
    year   = {2014}
}
@article{closed2020,
    author = {Closed, Ann},
    doi    = {10.1109/closed.2020},
    title  = {A Paywalled Article About Caches},
    year   = {2020}
}
@misc{draft-cmsf,
    author       = {Law, Will},
    howpublished = {\\url{https://datatracker.ietf.org/doc/draft-ietf-moq-cmsf/01/}},
    title        = {CMSF},
    year         = 2026
}
@misc{rfc9438,
    author       = {L. Xu},
    howpublished = {RFC 9438},
    title        = {{CUBIC} for Fast and Long-Distance Networks},
    year         = 2023
}
@misc{moqtail,
    author       = {{MOQtail}},
    howpublished = {\\url{https://github.com/moqtail/moqtail}},
    title        = {MOQtail}
}
@book{osborne1994course,
    author = {Osborne, Martin J.},
    title  = {A Course in Game Theory},
    year   = {1994}
}
@article{wrongpdf2021,
    author = {Wrong, Pat},
    doi    = {10.1000/wrong},
    title  = {Energy Models for Video Delivery Networks},
    year   = {2021}
}
@article{paywall2022,
    author = {Wall, Pay},
    doi    = {10.1000/paywall},
    title  = {Something Behind a Login},
    year   = {2022}
}
"""

RFC = ("Internet Engineering Task Force (IETF)        L. Xu\nRequest for Comments: 9438        August 2023\n\n"
       "     CUBIC for Fast and Long-Distance Networks\n")
DRAFT = "Internet-Draft  CMSF  June 2026\n\n   CMSF\n\nAbstract\n   This draft defines CMSF.\n"


def pdf_bytes(tmp_path, title):
    p = tmp_path / f"{abs(hash(title))}.pdf"
    make_pdf(p, [title + ". Some body text about the paper."])
    return p.read_bytes()


@pytest.fixture
def lib(cfg):
    put(cfg, "references.bib", BIB)
    return cfg


def oa(pdf_url, is_oa=True):
    return httpx.Response(200, json={"best_oa_location": None,
                                     "locations": [{"is_oa": False, "pdf_url": "https://closed/x.pdf"},
                                                   {"is_oa": is_oa, "pdf_url": pdf_url}]})


def routes(tmp_path, good=None):
    good = good or pdf_bytes(tmp_path, "A Buffer-Based Approach to Rate Adaptation")
    other = pdf_bytes(tmp_path, "Completely different paper on quantum cats")
    table = {
        "https://api.openalex.org/works/doi:10.1145/2619239.2626296": oa("https://oa.example/bba.pdf"),
        "https://api.openalex.org/works/doi:10.1109/closed.2020": oa(None, is_oa=False),
        "https://api.openalex.org/works/doi:10.1000/wrong": oa("https://oa.example/wrong.pdf"),
        "https://api.openalex.org/works/doi:10.1000/paywall": oa("https://oa.example/login"),
        "https://oa.example/bba.pdf": httpx.Response(200, content=good),
        "https://oa.example/wrong.pdf": httpx.Response(200, content=other),
        "https://oa.example/login": httpx.Response(200, text="<html>Sign in</html>"),
        "https://www.ietf.org/archive/id/draft-ietf-moq-cmsf-01.txt": httpx.Response(200, text=DRAFT),
        "https://www.rfc-editor.org/rfc/rfc9438.txt": httpx.Response(200, text=RFC),
    }
    calls = []

    def handler(request):
        url = str(request.url).split("?")[0]
        calls.append(url)
        return table.get(url, httpx.Response(404))

    t = httpx.MockTransport(handler)
    t.calls = calls
    return t


def test_classification(lib):
    bib = load_bib(lib.library_dir)
    assert [k for k in bib.entries if is_document(bib.get(k))] == [
        "huang2014bba", "closed2020", "draft-cmsf", "rfc9438", "wrongpdf2021", "paywall2022"]


def test_dry_run_reports_without_downloading(lib, tmp_path):
    t = routes(tmp_path)
    r = run_fetch(lib, transport=t)
    status = {i.key: i.status for i in r.items}
    assert status == {"huang2014bba": "would-download", "closed2020": "manual", "draft-cmsf": "would-download",
                      "rfc9438": "would-download",
                      "moqtail": "not-a-document", "osborne1994course": "not-a-document",
                      "wrongpdf2021": "would-download", "paywall2022": "would-download"}
    assert not any(c.startswith("https://oa.example") for c in t.calls)
    assert Manifest.load(lib).entries == []


def test_download_checks_each_file_and_links_bibkey(lib, tmp_path):
    r = run_fetch(lib, transport=routes(tmp_path), download=True, delay=0)
    status = {i.key: (i.status, i.detail) for i in r.items}
    assert status["huang2014bba"][0] == "downloaded" and status["draft-cmsf"][0] == "downloaded"
    assert status["wrongpdf2021"][0] == "manual" and "does not carry the title" in status["wrongpdf2021"][1]
    assert status["paywall2022"][0] == "manual" and "not a PDF" in status["paywall2022"][1]
    m = Manifest.load(lib)
    paper = next(e for e in m.entries if e.bibkey == "huang2014bba")
    assert (paper.path, paper.type, paper.cite_as, paper.doi) == (
        "papers/huang2014bba.pdf", "paper", "Huang and Johari 2014", "10.1145/2619239.2626296")
    draft = next(e for e in m.entries if e.bibkey == "draft-cmsf")
    assert (draft.id, draft.path, draft.type, draft.cite_as, draft.edition) == (
        "draft-ietf-moq-cmsf-01", "ietf-drafts/draft-ietf-moq-cmsf-01.txt", "ietf-draft", "draft-ietf-moq-cmsf-01", "01")
    rfc = next(e for e in m.entries if e.bibkey == "rfc9438")
    assert (rfc.id, rfc.path, rfc.cite_as, rfc.edition) == ("rfc9438", "rfcs/rfc9438.txt", "RFC 9438 (August 2023)", None)
    assert len(m.entries) == 3  # rejected files are never registered
    again = run_fetch(lib, transport=routes(tmp_path), download=True, delay=0, keys=["huang2014bba"])
    assert [i.status for i in again.items] == ["exists"]


def test_same_file_already_in_library_is_linked_not_duplicated(lib, tmp_path):
    good = pdf_bytes(tmp_path, "A Buffer-Based Approach to Rate Adaptation")
    t = routes(tmp_path, good)
    put(lib, "papers/bba.pdf", good)
    from research_rag.manifest import scan
    scan(lib)
    r = run_fetch(lib, transport=t, download=True, delay=0, keys=["huang2014bba"])
    assert [i.status for i in r.items] == ["exists"]
    (e,) = Manifest.load(lib).entries
    assert (e.path, e.bibkey) == ("papers/bba.pdf", "huang2014bba")


def test_title_coverage():
    assert title_coverage("A Buffer-Based Approach", "a buffer based approach to rate") == 1.0
    assert title_coverage("A Buffer-Based Approach", "nothing here") == 0.0


def test_cli_fetch_unknown_key_exits_2(lib, capsys):
    assert cli.main(["fetch", "--key", "nope"]) == 2
    assert "unknown BibTeX key" in capsys.readouterr().err
