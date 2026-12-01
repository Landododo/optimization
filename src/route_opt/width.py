"""Read explicitly mapped OpenStreetMap way widths in meters."""

import math
import re


OSM_WIDTH_TAGS = ("width:carriageway", "width", "est_width")

_NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
_UNIT_SCALE = {
    "m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0,
    "cm": 0.01, "mm": 0.001,
    "ft": 0.3048, "foot": 0.3048, "feet": 0.3048, "'": 0.3048,
    "in": 0.0254, "inch": 0.0254, "inches": 0.0254, '"': 0.0254,
}
_UNIT = "|".join(map(re.escape, _UNIT_SCALE))
_SCALAR = re.compile(rf"({_NUMBER})(?:\s*({_UNIT}))?")
_FEET_INCHES = re.compile(rf"({_NUMBER})\s*'\s*({_NUMBER})\s*\"")
_QUOTES = str.maketrans({"′": "'", "’": "'", "″": '"', "”": '"'})


def _parse_width(value):
    text = str(value).strip().lower().translate(_QUOTES)
    feet_inches = _FEET_INCHES.fullmatch(text)
    if feet_inches:
        feet, inches = map(float, feet_inches.groups())
        if inches >= 12:
            return None
        result = feet * _UNIT_SCALE["ft"] + inches * _UNIT_SCALE["in"]
    else:
        scalar = _SCALAR.fullmatch(text)
        if scalar is None:
            return None
        number, unit = scalar.groups()
        result = float(number) * _UNIT_SCALE[unit or "m"]
    return result if math.isfinite(result) and result > 0 else None


def osm_width(tags):
    """Return (width_m, width_source) or (None, None) when the width is unknown."""
    osm_ids = tags.get("osmid")
    # OSMnx can merge multiple ways and omit missing tags during aggregation.
    # A tagged width on one of those ways cannot be applied to the whole edge.
    if isinstance(osm_ids, (list, tuple)) and len(set(osm_ids)) > 1:
        return None, None

    for key in OSM_WIDTH_TAGS:
        raw = tags.get(key)
        if isinstance(raw, (list, tuple)):
            values = {_parse_width(value) for value in raw}
            if len(values) > 1:
                return None, None
            width_m = next(iter(values), None)
        else:
            width_m = _parse_width(raw)
        if width_m is not None:
            return width_m, f"osm:{key}"
    return None, None
