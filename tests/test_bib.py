import os

import pytest

from conftest import put
from research_rag.bib import family_name, insert_entries, load_bib, norm_doi, norm_title, plain

PRIMARY = b"""% header comment
@inproceedings{kara2024dynamic,
    author    = {Kara, Burak and Simon, Gwendal},
    booktitle = {ACM MHV},
    doi       = {10.1145/3638036.3640252},
    title     = {Dynamic Content Steering Services},
    year      = {2024}
}

@misc{shreedhar2026momq,
    author       = {Shreedhar, Tanya and Kuipers, Fernando},
    howpublished = {[Online] Available: \\url{https://arxiv.org/abs/2608.10741}},
    title        = {Media-over-Multipath-{QUIC}},
    year         = {2026}
}

@article{maille2014,
    author = {Maill{\\'e}, Patrick and van der Berg, Jan and {DASH-IF}},
    title  = {Caf{\\'e} Economics},
    year   = 2014
}

@IEEEtranBSTCTL{BSTcontrol,
    CTLuse_forced_etal = "yes"
}
"""

THESIS = b"""@inproceedings{mao2017neural,
    author = {Mao, Hongzi},
    doi    = {10.1145/3638036.3640252},
    title  = {Something},
    year   = {2017}
}
@inproceedings{kara2024dynamic,
    author = {Kara, B.},
    title  = {Old copy},
    year   = {2024}
}
@misc{retitled,
    title = {dynamic content steering services},
    year  = {2024}
}
@book{only_here,
    author = {Osborne, Martin J.},
    title  = {A Course in Game Theory},
    year   = {1994}
}
"""


def test_primary_wins_and_secondary_only_adds_new_works(cfg):
    put(cfg, "references.bib", PRIMARY)
    put(cfg, "own/thesis/refs.bib", THESIS)
    bib = load_bib(cfg.library_dir)
    assert set(bib.entries) == {"kara2024dynamic", "shreedhar2026momq", "maille2014", "only_here"}
    assert bib.get("kara2024dynamic").title == "Dynamic Content Steering Services"
    reasons = {key: reason for _, key, reason in bib.skipped}
    assert reasons["mao2017neural"] == "same DOI as kara2024dynamic"
    assert reasons["kara2024dynamic"].startswith("key already defined in references.bib")
    assert reasons["retitled"] == "same title as kara2024dynamic"
    assert bib.get("only_here").source == "own/thesis/refs.bib"


def test_entry_text_is_verbatim_and_style_control_is_skipped(cfg):
    put(cfg, "references.bib", PRIMARY)
    bib = load_bib(cfg.library_dir)
    assert bib.get("maille2014").text.startswith("@article{maille2014,") and "Maill{\\'e}" in bib.get("maille2014").text
    assert "BSTcontrol" not in bib.entries


def test_lookups_by_doi_arxiv_title_and_search(cfg):
    put(cfg, "references.bib", PRIMARY)
    bib = load_bib(cfg.library_dir)
    assert bib.by_doi("https://doi.org/10.1145/3638036.3640252").key == "kara2024dynamic"
    assert bib.by_arxiv("2608.10741").key == "shreedhar2026momq"
    assert bib.by_title("Café economics").key == "maille2014"
    assert [e.key for e in bib.search("maille cafe")] == ["maille2014"]
    assert [e.key for e in bib.search("content steering")] == ["kara2024dynamic"]
    assert bib.search("") == []


def test_duplicate_key_in_one_file_is_reported(cfg):
    put(cfg, "references.bib", b"@misc{a, title={One}}\n@misc{a, title={Two}}\n")
    bib = load_bib(cfg.library_dir)
    assert bib.get("a").title == "One"
    assert ("references.bib", "a", "duplicate key in the same file") in bib.skipped


def test_edited_file_is_reparsed(cfg):
    put(cfg, "references.bib", b"@misc{a, title={One}}\n")
    assert load_bib(cfg.library_dir).get("a").title == "One"
    p = cfg.library_dir / "references.bib"
    p.write_bytes(b"@misc{a, title={Two words}}\n")
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert load_bib(cfg.library_dir).get("a").title == "Two words"


def test_no_bib_files_gives_empty_index(cfg):
    assert load_bib(cfg.library_dir).entries == {}


def test_names_and_normalisation():
    assert family_name("Maill{\\'e}, Patrick") == "Maillé"
    assert family_name("Jan van der Berg") == "van der Berg"
    assert family_name("{DASH-IF}") == "DASH-IF"
    assert family_name("Ayse B. Demir") == "Demir"
    assert plain("{ISO/IEC} 14496-12 --- {MPEG}") == "ISO/IEC 14496-12 — MPEG"
    assert norm_title("Caf{\\'e}") != norm_title("Café")  # norm_title expects plain text
    assert norm_title(plain("Caf{\\'e}")) == norm_title("Café") == "cafe"
    assert norm_doi("https://doi.org/10.1145/3593908.3593944.") == "10.1145/3593908.3593944"
    assert norm_doi("no doi here") is None


def test_secondary_edition_with_shared_title_is_kept(cfg):
    put(cfg, "references.bib", b"""@misc{draft-moqt,
    note  = {Internet-Draft draft-ietf-moq-transport-23},
    title = {Media over {QUIC} Transport}
}
@misc{conf-paper,
    title = {A Backpressure Algorithm for Track Switching}
}
""")
    put(cfg, "fetched.bib", b"""@techreport{ietf-moq-transport-22,
    number = {draft-ietf-moq-transport-22},
    title  = {{Media over QUIC Transport}}
}
@techreport{again-23,
    url   = {https://datatracker.ietf.org/doc/draft-ietf-moq-transport/23/},
    title = {Media over QUIC Transport}
}
@techreport{zengin-moq-ssts-backpressure-00,
    number = {draft-zengin-moq-ssts-backpressure-00},
    title  = {A Backpressure Algorithm for Track Switching}
}
""")
    bib = load_bib(cfg.library_dir)
    assert {"ietf-moq-transport-22", "zengin-moq-ssts-backpressure-00"} <= set(bib.entries)
    assert ("fetched.bib", "again-23", "same title as draft-moqt") in bib.skipped
    assert bib.get("ietf-moq-transport-22").edition_id == "draft-ietf-moq-transport-22"


# --- insert_entries ---------------------------------------------------------------------

SORTED = """% header line
% second header line

@misc{beta2020b,
    title = {B}
}

@ieeetranbstctl{BSTcontrol,
    CTLuse_forced_etal = "yes"
}

@misc{delta2020d,
    title = {D}
}
"""


def test_insert_entries_keeps_every_other_byte_and_sorts_by_casefolded_key(cfg):
    put(cfg, "references.bib", SORTED.encode())
    insert_entries(cfg.library_dir / "references.bib",
                   ["@misc{Charlie2020c,\n    title = {C}\n}", "@misc{alpha2020a,\n    title = {A}\n}",
                    "@misc{echo2020e,\n    title = {E}\n}"])
    text = (cfg.library_dir / "references.bib").read_text()
    assert text == SORTED.replace("@misc{beta", "@misc{alpha2020a,\n    title = {A}\n}\n\n@misc{beta").replace(
        "@misc{delta", "@misc{Charlie2020c,\n    title = {C}\n}\n\n@misc{delta") + "\n@misc{echo2020e,\n    title = {E}\n}\n"
    keys = [e.key for e in load_bib(cfg.library_dir).entries.values()]
    assert sorted(keys, key=str.casefold) == sorted(["alpha2020a", "beta2020b", "Charlie2020c", "delta2020d", "echo2020e"],
                                                    key=str.casefold)


def test_insert_entries_creates_a_missing_file(cfg):
    path = cfg.library_dir / "references.bib"
    insert_entries(path, ["@misc{b1,\n    title = {B}\n}", "@misc{a1,\n    title = {A}\n}"])
    assert path.read_text() == "@misc{a1,\n    title = {A}\n}\n\n@misc{b1,\n    title = {B}\n}\n"


def test_insert_entries_refuses_a_key_that_exists_in_another_case(cfg):
    put(cfg, "references.bib", SORTED.encode())
    with pytest.raises(ValueError, match="Beta2020B"):
        insert_entries(cfg.library_dir / "references.bib", ["@misc{Beta2020B,\n    title = {X}\n}"])
    assert (cfg.library_dir / "references.bib").read_text() == SORTED


@pytest.mark.parametrize("bad", [
    "@misc{x1,\n    title = {A}\n}\n@misc{beta2020b,\n    title = {Forged}\n}",  # a second block
    "@misc{x1,\n    title = {A}}\n@misc{beta2020b, title = {Forged}\n}",       # a block inside a field
    "@misc{x1,\n    title = {A\n}",                                              # unbalanced braces
    "@misc{x1,\n    title = {A}} @misc{beta2020b, title = {Forged}\n}",       # a block on the same line
    "not an entry",
])
def test_insert_entries_refuses_text_that_is_not_exactly_one_entry(cfg, bad):
    put(cfg, "references.bib", SORTED.encode())
    with pytest.raises(ValueError, match="not exactly one"):
        insert_entries(cfg.library_dir / "references.bib", [bad])
    assert (cfg.library_dir / "references.bib").read_text() == SORTED
