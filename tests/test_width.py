import pytest

from route_opt.width import osm_width


@pytest.mark.parametrize(("tag", "metres"), [
    ("6", 6),
    ("5.2 m", 5.2),
    ("330 cm", 3.3),
    ("18 ft", 5.4864),
    ("16′3″", 4.953),
    ('16\'3"', 4.953),
    ("96 in", 2.4384),
])
def test_osm_width_converts_explicit_units(tag, metres):
    width_m, source = osm_width({"width": tag})
    assert width_m == pytest.approx(metres)
    assert source == "osm:width"


@pytest.mark.parametrize("ambiguous_width", [None, "0", "-1", "nan", "inf", "6-8", "5;6", ["5", "6"]])
def test_unknown_width_stays_unknown(ambiguous_width):
    assert osm_width({"width": ambiguous_width, "lanes": "2"}) == (None, None)


def test_carriageway_width_precedence_and_estimate_provenance():
    tags = {"width:carriageway": "7", "width": "9", "est_width": "6"}
    assert osm_width(tags) == (7, "osm:width:carriageway")
    assert osm_width({"est_width": "6"}) == (6, "osm:est_width")


def test_osm_width_ignores_partial_data_from_merged_ways():
    assert osm_width({"osmid": [123, 456], "width": "7"}) == (None, None)
    assert osm_width({"osmid": [123], "width": ["7", "7.0 m"]}) == (7, "osm:width")
