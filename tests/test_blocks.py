import pytest

from research_rag.blocks import classify_heading, is_furniture, parse_section_number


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
])
def test_parse_section_number(h, exp):
    assert parse_section_number(h) == exp


@pytest.mark.parametrize("t", ["© ISO/IEC 2022 – All rights reserved", "xiv", "  17 "])
def test_is_furniture(t):
    assert is_furniture(t)


def test_is_furniture_keeps_content():
    assert not is_furniture("The tfdt box carries baseMediaDecodeTime.")


@pytest.mark.parametrize("headings,levels", [
    (["Foreword", "Introduction"], [1, 1]),
    (["8.8.12 Box", "Syntax", "Semantics"], [3, 4, 4]),
    (["8.8.12 Box", "Syntax", "9 Next"], [3, 4, 1]),
])
def test_heading_levels_do_not_cascade(headings, levels):
    last, got = 0, []
    for h in headings:
        _, level, last = classify_heading(h, last)
        got.append(level)
    assert got == levels
