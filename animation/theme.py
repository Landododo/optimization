"""Shared design primitives for the marathon film."""

from manim import LEFT, UP, RoundedRectangle, Text, VGroup
from manimpango import list_fonts

BACKGROUND = "#EFEDE4"
PANEL = "#FBF9F2"
BORDER = "#C6C8BC"
INK = "#252C29"
MUTED = "#4F5952"
STREET = "#969C92"
TEAL = "#255848"
AMBER = "#85511F"
BLUE = "#3B5870"

_AVAILABLE_FONTS = set(list_fonts())
FONT = next((font for font in ("DejaVu Sans", "Avenir Next", "Arial") if font in _AVAILABLE_FONTS), "Sans")
MONO_FONT = next((font for font in ("DejaVu Sans Mono", "Menlo", "Courier New") if font in _AVAILABLE_FONTS), "Monospace")


def elevation_terms(data, climb, descent):
    if data is None:
        ascent_weight, descent_weight = 0.5, 0.0
    else:
        settings = data.get("metadata", {}).get("settings", {})
        settings = data.get("solver", {}).get("settings", settings)
        # Network exports made before settings were included used the original weights.
        ascent_weight = settings.get("alpha", 1.0)
        descent_weight = settings.get("beta", 0.5)
    return [
        f"{weight:g} × {name}"
        for weight, name in ((ascent_weight, climb), (descent_weight, descent))
        if weight
    ]


def label(value, size=28, color=INK, *, bold=False, mono=False):
    font = MONO_FONT if mono else FONT
    return Text(value, font=font, font_size=size, color=color, weight="BOLD" if bold else "NORMAL")


def put_top_left(mobject, x, y):
    mobject.move_to([x, y, 0], aligned_edge=UP + LEFT)
    return mobject


def stack(*items, spacing=0.15):
    return VGroup(*items).arrange(-UP, aligned_edge=LEFT, buff=spacing)


def panel(x, y, width, height, *, radius=0.10):
    return RoundedRectangle(
        width=width,
        height=height,
        corner_radius=radius,
        fill_color=PANEL,
        fill_opacity=1,
        stroke_color=BORDER,
        stroke_width=1.5,
    ).move_to([x, y, 0])


def heading(kicker, title):
    return put_top_left(
        stack(label(kicker, 17, TEAL, bold=True, mono=True), label(title, 44, bold=True), spacing=0.18),
        -6.38,
        3.52,
    )
