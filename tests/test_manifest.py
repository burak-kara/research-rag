import hashlib

import httpx
import pytest

from conftest import put
from research_rag import cli
from research_rag.manifest import Entry, Manifest, UnsupportedType, add, edition_warnings, scan, superseded_ids


def test_add_pdf_copies_and_registers(cfg, tmp_path):
    src = tmp_path / "Some Paper.pdf"; src.write_bytes(b"%PDF-1.4 fake")
    entry, new = add(cfg, str(src), type=None, title=None, edition=None, cite_as=None, origin=None)
    assert new and entry.type == "paper" and entry.id == "some-paper"
    assert entry.path == "papers/Some Paper.pdf"
    assert (cfg.library_dir / "papers" / "Some Paper.pdf").read_bytes() == b"%PDF-1.4 fake"
    assert Manifest.load(cfg).by_id("some-paper").sha256 == hashlib.sha256(b"%PDF-1.4 fake").hexdigest()


def test_add_duplicate_is_noop(cfg, tmp_path):
    a = tmp_path / "a.pdf"; a.write_bytes(b"%PDF same"); b = tmp_path / "b.pdf"; b.write_bytes(b"%PDF same")
    first, _ = add(cfg, str(a), type=None, title=None, edition=None, cite_as=None, origin=None)
    second, new = add(cfg, str(b), type=None, title=None, edition=None, cite_as=None, origin=None)
    assert not new and second.id == first.id and len(Manifest.load(cfg).entries) == 1


def test_add_rejects_unsupported_type(cfg, tmp_path):
    f = tmp_path / "notes.docx"; f.write_bytes(b"x")
    with pytest.raises(UnsupportedType): add(cfg, str(f), type=None, title=None, edition=None, cite_as=None, origin=None)


def test_cite_as_defaults_include_edition(cfg, tmp_path):
    f = tmp_path / "iso.pdf"; f.write_bytes(b"%PDF iso")
    e, _ = add(cfg, str(f), type="spec-pdf", title="ISO/IEC 14496-12", edition="2022", cite_as=None, origin="purchased, ISO store")
    assert e.cite_as == "ISO/IEC 14496-12 (2022)" and e.id == "iso-iec-14496-12-2022" and e.origin == "purchased, ISO store"


def test_cli_add_unsupported_exits_2(cfg, tmp_path, capsys):
    f = tmp_path / "x.docx"; f.write_bytes(b"x")
    assert cli.main(["add", str(f)]) == 2
    assert "unsupported" in capsys.readouterr().err.lower()


def test_add_url_uses_content_type(cfg):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"%PDF url", headers={"Content-Type": "application/pdf"})

    url = "https://example.org/download?id=7"
    e, new = add(cfg, url, type=None, title=None, edition=None, cite_as=None, origin=None,
                 transport=httpx.MockTransport(handler))
    assert new and e.type == "paper" and e.origin == url
    assert (cfg.library_dir / e.path).read_bytes() == b"%PDF url"


def test_add_name_collision_with_different_content(cfg, tmp_path):
    a = tmp_path / "x" / "p.pdf"; a.parent.mkdir(); a.write_bytes(b"%PDF 1")
    b = tmp_path / "y" / "p.pdf"; b.parent.mkdir(); b.write_bytes(b"%PDF 2")
    e1, _ = add(cfg, str(a), type=None, title=None, edition=None, cite_as=None, origin=None)
    e2, _ = add(cfg, str(b), type=None, title=None, edition=None, cite_as=None, origin=None)
    assert (e1.path, e2.path) == ("papers/p.pdf", "papers/p-2.pdf")
    assert (e1.id, e2.id) == ("p", "p-2")


def test_scan_registers_in_place_with_inferred_types(cfg):
    put(cfg, "specs/cmaf.pdf", b"%PDF a"); put(cfg, "papers/p.pdf", b"%PDF b")
    put(cfg, "ietf-drafts/draft-x-00.txt", b"Internet-Draft"); put(cfg, "specs/eme.html", b"<html>")
    r = scan(cfg)
    assert {(e.path, e.type) for e in r.added} == {("specs/cmaf.pdf", "spec-pdf"), ("papers/p.pdf", "paper"),
        ("ietf-drafts/draft-x-00.txt", "ietf-draft"), ("specs/eme.html", "spec-html")}
    assert (cfg.library_dir / "specs/cmaf.pdf").exists()            # not moved


def test_scan_respects_ragignore_with_negation(cfg):
    put(cfg, ".ragignore", b"thesis/**\n!thesis/Thesis.pdf\nown/cv.pdf\n")
    put(cfg, "thesis/main.tex", b"x"); put(cfg, "thesis/data/1.txt", b"1"); put(cfg, "thesis/Thesis.pdf", b"%PDF t")
    put(cfg, "own/cv.pdf", b"%PDF cv"); put(cfg, ".DS_Store", b"x")
    r = scan(cfg)
    assert [e.path for e in r.added] == ["thesis/Thesis.pdf"] and r.unsupported == []


def test_scan_is_idempotent_and_reports_missing(cfg):
    put(cfg, "papers/p.pdf", b"%PDF b"); scan(cfg)
    (cfg.library_dir / "papers/p.pdf").unlink()
    r = scan(cfg)
    assert r.added == [] and r.missing == ["papers/p.pdf"]


def test_scan_skips_a_byte_identical_copy_and_reports_it(cfg):
    put(cfg, "own-work/p.pdf", b"%PDF same"); first = scan(cfg).added[0]
    put(cfg, "papers/copy.pdf", b"%PDF same")
    r = scan(cfg)
    assert r.added == [] and r.duplicates == [("papers/copy.pdf", first.id)]
    assert [e.path for e in Manifest.load(cfg).entries] == ["own-work/p.pdf"]
    assert (cfg.library_dir / "papers/copy.pdf").exists()            # reported, never deleted


def test_scan_registers_only_the_first_of_two_new_identical_files(cfg):
    put(cfg, "papers/a.pdf", b"%PDF same"); put(cfg, "papers/b.pdf", b"%PDF same")
    r = scan(cfg)
    assert [e.path for e in r.added] == ["papers/a.pdf"] and r.duplicates == [("papers/b.pdf", r.added[0].id)]


def test_scan_copy_of_a_missing_file_is_not_a_duplicate(cfg):
    put(cfg, "papers/old.pdf", b"%PDF same"); scan(cfg)
    (cfg.library_dir / "papers/old.pdf").rename(cfg.library_dir / "papers/new.pdf")
    r = scan(cfg)
    assert [e.path for e in r.added] == ["papers/new.pdf"] and r.duplicates == [] and r.missing == ["papers/old.pdf"]


def test_cli_scan_prints_duplicates(cfg, capsys):
    put(cfg, "papers/a.pdf", b"%PDF same"); scan(cfg)
    put(cfg, "papers/b.pdf", b"%PDF same")
    assert cli.main(["scan"]) == 0
    out = capsys.readouterr().out
    assert "duplicate: 1" in out and "papers/b.pdf (same bytes as a)" in out


def test_scan_lists_unsupported(cfg):
    put(cfg, "papers/notes.docx", b"x")
    assert scan(cfg).unsupported == ["papers/notes.docx"]


def test_scan_dry_run_does_not_write(cfg):
    (cfg.library_dir / "manifest.json").unlink()
    put(cfg, "papers/p.pdf", b"%PDF b")
    assert len(scan(cfg, dry_run=True).added) == 1
    assert not (cfg.library_dir / "manifest.json").exists()
    assert len(scan(cfg).added) == 1
    assert len(Manifest.load(cfg).entries) == 1


def test_cli_add_missing_path_is_one_line_exit_1(cfg, tmp_path, capsys):
    assert cli.main(["add", str(tmp_path / "nope.pdf")]) == 1
    err = capsys.readouterr().err
    assert err == f"error: no such file: {tmp_path / 'nope.pdf'}\n"


def test_cli_add_http_error_is_one_line_exit_1(cfg, capsys, monkeypatch):
    import functools

    from research_rag import manifest

    transport = httpx.MockTransport(lambda request: httpx.Response(404))
    monkeypatch.setattr(cli, "add", functools.partial(manifest.add, transport=transport))
    assert cli.main(["add", "https://example.org/missing.pdf"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "404 Not Found" in err and err.count("\n") == 1
    assert Manifest.load(cfg).entries == []


@pytest.mark.parametrize("into", ["../outside", "papers/../../outside", "ABSOLUTE"])
def test_cli_add_into_outside_library_is_rejected(cfg, tmp_path, capsys, into):
    into = str(tmp_path / "outside") if into == "ABSOLUTE" else into
    src = tmp_path / "incoming" / "p.pdf"; src.parent.mkdir(); src.write_bytes(b"%PDF p")
    assert cli.main(["add", str(src), "--into", into]) == 2
    err = capsys.readouterr().err
    assert err == f"error: --into must stay inside {cfg.library_dir}: {into}\n"
    assert not (tmp_path / "outside").exists() and Manifest.load(cfg).entries == []


def test_add_into_is_normalised(cfg, tmp_path):
    src = tmp_path / "p.pdf"; src.write_bytes(b"%PDF p")
    entry, _ = add(cfg, str(src), into="papers/../specs")
    assert entry.path == "specs/p.pdf" and (cfg.library_dir / "specs" / "p.pdf").is_file()


def test_scan_skips_bib_files_silently(cfg):
    put(cfg, "references.bib", b"@misc{a, title={A}}"); put(cfg, "own/thesis/refs.BIB", b"")
    put(cfg, "papers/p.pdf", b"%PDF p")
    r = scan(cfg)
    assert [e.path for e in r.added] == ["papers/p.pdf"] and r.unsupported == []


def test_metadata_fields_are_optional_and_round_trip(cfg):
    import json
    put(cfg, "papers/p.pdf", b"%PDF p")
    scan(cfg)
    raw = json.loads((cfg.library_dir / "manifest.json").read_text())["entries"][0]
    assert not {"doi", "authors", "year", "bibkey"} & set(raw)  # old manifests stay unchanged
    m = Manifest.load(cfg)
    e = m.entries[0]
    e.doi, e.authors, e.year, e.bibkey = "10.1000/x", ["Kara, Burak"], "2024", "kara2024"
    m.save()
    again = Manifest.load(cfg).entries[0]
    assert (again.doi, again.authors, again.year, again.bibkey) == ("10.1000/x", ["Kara, Burak"], "2024", "kara2024")


def _e(id: str, superseded_by: str | None = None) -> Entry:
    return Entry(id=id, path=f"x/{id}.txt", sha256=id, title=id, cite_as=id, type="ietf-draft", edition=None,
                 origin=None, added="2026-12-03", superseded_by=superseded_by)


def test_superseded_by_round_trips(cfg):
    import json
    m = Manifest(cfg, [_e("draft-x-01", "draft-x-02"), _e("draft-x-02")])
    m.save()
    raw = json.loads((cfg.library_dir / "manifest.json").read_text())["entries"]
    assert raw[0]["superseded_by"] == "draft-x-02" and "superseded_by" not in raw[1]
    assert Manifest.load(cfg).entries == m.entries


def test_superseded_by_survives_scan(cfg):
    put(cfg, "papers/a.pdf", b"%PDF a")
    scan(cfg)
    m = Manifest.load(cfg)
    m.entries[0].superseded_by = "elsewhere"
    m.save()
    put(cfg, "papers/b.pdf", b"%PDF b")
    assert len(scan(cfg).added) == 1
    assert Manifest.load(cfg).by_id("a").superseded_by == "elsewhere"


def test_superseded_ids_requires_indexed_successor():
    entries = [_e("a", "b"), _e("b")]
    assert superseded_ids(entries, {"a", "b"}) == frozenset({"a"})
    assert superseded_ids(entries, {"a"}) == frozenset()


def test_edition_warnings_bad_links():
    lines = edition_warnings([_e("a", "nope"), _e("s", "s"), _e("c1", "c2"), _e("c2", "c1")], {"a", "s", "c1", "c2"})
    assert len(lines) == 4
    assert any("a" in ln and "nope" in ln for ln in lines)
    assert any(ln.startswith("s:") for ln in lines)
    assert sum("cycle" in ln for ln in lines) == 2


def test_edition_warnings_target_not_indexed():
    lines = edition_warnings([_e("a", "b"), _e("b")], {"a"})
    assert lines == ["a: superseded_by b, which is not indexed; a stays visible"]


def test_edition_warnings_unlinked_draft_family():
    lines = edition_warnings([_e("draft-x-01"), _e("draft-x-02"), _e("draft-y-01")], set())
    assert lines == ["draft-x: 2 current editions (draft-x-01, draft-x-02); set superseded_by on the older ones"]
    assert edition_warnings([_e("draft-x-01", "draft-x-02"), _e("draft-x-02")], {"draft-x-02"}) == []


def test_cli_scan_and_status_print_edition_warnings(cfg, capsys):
    Manifest(cfg, [_e("draft-x-01"), _e("draft-x-02")]).save()
    assert cli.main(["scan"]) == 0
    assert "draft-x: 2 current editions" in capsys.readouterr().out
    assert cli.main(["status"]) == 0
    assert "draft-x: 2 current editions" in capsys.readouterr().out


def test_superseded_ids_ignores_self_links_and_cycles():
    entries = [_e("s", "s"), _e("c1", "c2"), _e("c2", "c1"), _e("a", "b"), _e("b")]
    assert superseded_ids(entries, {"s", "c1", "c2", "a", "b"}) == frozenset({"a"})


def test_cli_scan_reads_index_without_opening_a_store(cfg, monkeypatch, capsys):
    from conftest import doc_rec
    from research_rag.store import Store
    s = Store(cfg.index_path)
    s.replace_document(doc_rec("draft-x-02"), [])
    s.close()
    Manifest(cfg, [_e("draft-x-01", "draft-x-02"), _e("draft-x-02"), _e("draft-y-01", "nope")]).save()
    monkeypatch.setattr(cli, "Store", lambda *a, **kw: pytest.fail("scan must not open a read-write Store"))
    assert cli.main(["scan", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "edition: draft-x" not in out and "edition: draft-y-01: superseded_by nope" in out
