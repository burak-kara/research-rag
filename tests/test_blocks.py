import pytest

from research_rag.blocks import is_furniture, parse_section_number


@pytest.mark.parametrize("h,exp", [
    ("8.8.12 Track fragment decode time box", ("8.8.12", 3)),
    ("Annex B Media profiles", ("Annex B", 1)),
    ("Appendix A.  Change Log", ("Appendix A", 1)),
    ("5.2.  Delivery Timeouts", ("5.2", 2)),
    ("A.2.1 Brand semantics", ("A.2.1", 3)),
    ("3. Method", ("3", 1)),
    ("Introduction", (None, None)),
    ("2 seconds of video", (None, None)),
])
def test_parse_section_number(h, exp):
    assert parse_section_number(h) == exp


@pytest.mark.parametrize("t", ["© ISO/IEC 2022 – All rights reserved", "xiv", "  17 "])
def test_is_furniture(t):
    assert is_furniture(t)


def test_is_furniture_keeps_content():
    assert not is_furniture("The tfdt box carries baseMediaDecodeTime.")
