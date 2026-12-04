"""Street-tangent turn costs and their equivalent directed line graph."""

import math

import numpy as np
from manim import (
    AnimationGroup, Arc, Arrow, Create, Dot, FadeIn, FadeOut, GrowArrow, Indicate,
    LaggedStart, Line, MoveAlongPath, ReplacementTransform, RoundedRectangle,
    Scene, Triangle, VGroup, VMobject, linear,
)
from theme import AMBER, BACKGROUND, BLUE, BORDER, INK, MUTED, STREET, TEAL
from theme import elevation_terms, heading, label as theme_label, panel


def xy(x, y):
    return np.array([x, y, 0.0])


def local_street(points, color, width, opacity=1.0):
    stroke = VMobject()
    stroke.set_points_as_corners(points)
    stroke.set_stroke(color, width=width, opacity=opacity)
    return stroke


def label(text, x, y, size=24, color=INK, *, left=False, bold=False, width=None):
    obj = theme_label(text, size, color, bold=bold)
    if width is not None and obj.width > width:
        obj.scale_to_fit_width(width)
    if left:
        return obj.move_to(xy(x + obj.width / 2, y))
    return obj.move_to(xy(x, y))


def closeup_camera(junction, branches):
    """Orient the last incoming tangent to the right and fit all selected streets."""
    center = np.asarray(junction["center"], dtype=float)
    incoming = np.asarray(branches[0]["points"], dtype=float)
    tangent = incoming[-1] - incoming[-2]
    angle = math.atan2(tangent[1], tangent[0])
    cos, sin = math.cos(angle), math.sin(angle)
    rotation = np.array([[cos, -sin], [sin, cos]])

    def rotate(points):
        return (np.asarray(points, dtype=float) - center) @ rotation

    rotated = np.concatenate([rotate(branch["points"]) for branch in branches])
    minimum = rotated.min(axis=0)
    maximum = rotated.max(axis=0)
    midpoint = (minimum + maximum) / 2
    span = (maximum - minimum).clip(min=1)
    scale = min(5.15 / span[0], 2.55 / span[1])

    def project(points):
        plane = (rotate(points) - midpoint) * scale
        return np.column_stack((plane, np.zeros(len(plane)))) + xy(-3.37, -0.12)

    return project


def street_chevron(points, color):
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    target = lengths.sum() * 0.60
    accum = np.concatenate(([0], np.cumsum(lengths)))
    idx = min(np.searchsorted(accum, target, side="right") - 1, len(lengths) - 1)
    a, b = points[idx], points[idx + 1]
    angle = math.atan2(b[1] - a[1], b[0] - a[0])
    marker = a + (b - a) * (target - accum[idx]) / lengths[idx]
    return Triangle(
        fill_color=color, fill_opacity=1, stroke_width=0,
    ).scale(0.085).rotate(angle - np.pi / 2).move_to(marker)


def street_label(name, pos, origin, color):
    offset = pos - origin
    offset *= 0.29 / np.linalg.norm(offset)
    return VGroup(
        Dot(pos, radius=0.07, color=color),
        label(name, *(pos + offset)[:2], size=25, color=color, bold=True),
    )


def state(name, x, y, color):
    body = RoundedRectangle(
        corner_radius=0.16, width=1.64, height=0.68,
        stroke_width=2, stroke_color=color,
        fill_color=BACKGROUND, fill_opacity=1,
    ).move_to(xy(x, y))
    return VGroup(body, label(name, x, y, size=30, color=color, bold=True))


def background_network(streets, project):
    """Show only the segments that sit inside the close-up viewport."""
    xmin, ymin, xmax, ymax = -6.45, -1.70, -0.29, 1.46

    def clip(start, end):
        direction = end - start
        dx, dy = direction[:2]
        x, y = start[:2]
        first, last = 0.0, 1.0
        for step, margin in ((-dx, x - xmin), (dx, xmax - x), (-dy, y - ymin), (dy, ymax - y)):
            if abs(step) < 1e-9:
                if margin < 0:
                    return None
                continue
            if step < 0:
                first = max(first, margin / step)
            else:
                last = min(last, margin / step)
            if first >= last:
                return None
        return [start + first * direction, start + last * direction]

    pieces = VGroup()
    for coords in streets:
        points = project(coords)
        for start, end in zip(points, points[1:]):
            piece = clip(start, end)
            if piece is not None:
                pieces.add(local_street(piece, STREET, 1.7, opacity=0.60))
    return pieces


SCHEMATIC_JUNCTION = {
    "center": [0, 0],
    "incoming": {"points": [[-86, 0], [0, 0]]},
    "outgoing": [
        {"points": [[0, 0], [87, 0]], "angle_deg": 0.0, "turn_cost": 0.0},
        {"points": [[0, 0], [0, 62]], "angle_deg": 90.0, "turn_cost": 720.0},
    ],
    "near_streets": [
        [[-86, -20], [-86, 0], [-86, 62], [0, 62], [87, 62], [87, 0], [87, -20]],
        [[0, -25], [0, 0]],
    ],
}


def caption(title, detail):
    return VGroup(
        Line(xy(-6.58, -2.66), xy(6.58, -2.66), stroke_color=BORDER, stroke_width=1.5),
        label(title, -6.58, -2.99, 26, bold=True, left=True, width=13.16),
        label(detail, -6.58, -3.40, 23, color=MUTED, left=True, width=13.16),
    )


def play_graph_chapter(scene, data=None):
    """Build the local network, animate two turns, and form the line graph."""
    previous = {id(obj) for obj in scene.mobjects}
    actual = (data or {}).get("junction")
    junction = actual or SCHEMATIC_JUNCTION
    choices = sorted(junction["outgoing"], key=lambda street: street["angle_deg"])
    branches = junction["incoming"], choices[0], choices[-1]
    project = closeup_camera(junction, branches)
    a_b, b_c, b_d = [project(branch["points"]) for branch in branches]
    middle = a_b[-1]
    gentle, sharp = branches[1:]
    roads = background_network(junction.get("near_streets", []), project)

    header = heading("02  /  TURN COSTS", "The street you came from matters")
    left, right = [panel(x, -0.17, 6.57, 4.55, radius=0.20) for x in (-3.37, 3.37)]
    left_title = label(
        "BOSTON STREET GRAPH  /  ROTATED VIEW" if actual else "STREET GRAPH  /  SCHEMATIC",
        -6.37, 1.85, 19, MUTED, left=True, bold=True,
    )
    right_title = label("DIRECTED LINE GRAPH", 0.34, 1.85, 19, MUTED, left=True, bold=True)
    first_caption = caption(
        "At junction B, the next street can feel very different.",
        "Each directed street stores length, cumulative ascent, and cumulative descent.",
    )
    context = VGroup(
        local_street(a_b, STREET, 3.2), local_street(b_c, STREET, 3.2),
        local_street(b_d, STREET, 3.2), Dot(middle, radius=0.075, color=INK),
    )
    junction_label = label("B", middle[0] - 0.17, middle[1] - 0.24, 25, INK, bold=True)
    states = VGroup(
        state("(A, B)", 1.45, -0.15, BLUE),
        state("(B, C)", 5.14, 0.97, TEAL),
        state("(B, D)", 5.14, -1.19, AMBER),
    )
    street_inputs = VGroup(
        label("COST OF ONE STREET", 0.43, 1.10, 20, BLUE, left=True, bold=True),
        label("Distance", 0.43, 0.44, 31, INK, left=True, bold=True),
        *(
            label(f"+ {term}", 0.43, -0.08 - 0.52 * i, 31, INK, left=True, bold=True)
            for i, term in enumerate(elevation_terms(data, "cumulative climb", "cumulative descent"))
        ),
        label("Each distance term is measured in meters.", 0.43, -1.37, 21, MUTED, left=True),
    )
    guide = VGroup(
        label("A → B arrives here", 0.43, 0.87, 24, BLUE, left=True, bold=True),
        label("Measure deflection", 0.43, 0.36, 21, MUTED, left=True),
        label("from the incoming street tangent", 0.43, 0.03, 21, MUTED, left=True),
        label("to the next street tangent.", 0.43, -0.30, 21, MUTED, left=True),
        label("0.2 × max(0, θ − 30°)²", 0.43, -0.88, 31, INK, left=True, bold=True),
        label("turn cost in objective points", 0.43, -1.34, 21, MUTED, left=True),
    )

    scene.play(
        FadeIn(header), FadeIn(left), FadeIn(right), FadeIn(left_title), FadeIn(street_inputs),
        FadeIn(first_caption), run_time=0.90,
    )
    scene.play(FadeIn(roads), Create(context), FadeIn(junction_label), run_time=1.18)
    scene.wait(2.20)

    incoming = VGroup(local_street(a_b, BLUE, 5.5), street_chevron(a_b, BLUE))
    outgoing_gentle = VGroup(local_street(b_c, TEAL, 5.5), street_chevron(b_c, TEAL))
    outgoing_sharp = VGroup(local_street(b_d, AMBER, 5.5), street_chevron(b_d, AMBER))
    endpoints = VGroup(
        street_label("A", a_b[0], middle, BLUE),
        street_label("C", b_c[-1], middle, TEAL),
        street_label("D", b_d[-1], middle, AMBER),
    )
    next_caption = caption(
        "A turn uses two streets and three graph nodes.",
        "The same arrival A → B can be followed by a gentle B → C or a sharper B → D.",
    )
    scene.play(
        Create(incoming), FadeIn(endpoints[0]), FadeOut(street_inputs), FadeIn(guide),
        ReplacementTransform(first_caption, next_caption), run_time=0.95,
    )
    scene.wait(1.80)

    def show_movement(outgoing, points, endpoint, color):
        runner = Dot(a_b[0], radius=0.086, color=INK).set_stroke(BACKGROUND, width=2)
        runner.set_z_index(3)
        journey = local_street(np.concatenate((a_b, points[1:])), color, 0)
        scene.play(Create(outgoing), FadeIn(endpoint), run_time=0.65)
        scene.add(runner)
        scene.play(MoveAlongPath(runner, journey, rate_func=linear), run_time=1.35)
        scene.play(FadeOut(runner), run_time=0.22)

    show_movement(outgoing_gentle, b_c, endpoints[1], TEAL)
    gentle_note = label(
        f"{gentle['angle_deg']:.2f}°   +{gentle['turn_cost']:,.1f} pts",
        0.43, -1.77, 24, TEAL, left=True, bold=True,
    )
    scene.play(FadeIn(gentle_note), run_time=0.45)
    scene.wait(1.20)

    show_movement(outgoing_sharp, b_d, endpoints[2], AMBER)
    tangent_out = b_d[1] - b_d[0]
    turn_angle = math.atan2(tangent_out[1], tangent_out[0])
    deflection = Arc(
        radius=0.43, start_angle=0, angle=turn_angle, arc_center=middle,
        color=AMBER, stroke_width=3,
    )
    turn_midpoint = middle + 0.69 * xy(math.cos(turn_angle / 2), math.sin(turn_angle / 2))
    angle_text = label(f"{sharp['angle_deg']:.2f}°", *turn_midpoint[:2], 21, AMBER, bold=True)
    sharp_note = label(
        f"{sharp['angle_deg']:.2f}°   +{sharp['turn_cost']:,.1f} pts",
        3.37, -1.77, 24, AMBER, left=True, bold=True,
    )
    costs_caption = caption(
        "Gentle changes up to 30° are free.",
        "Beyond the threshold, the cost rises with the square of the extra deflection.",
    )
    scene.play(
        Create(deflection), FadeIn(angle_text), FadeIn(sharp_note),
        ReplacementTransform(next_caption, costs_caption), run_time=0.78,
    )
    scene.wait(3.35)

    transform_caption = caption(
        "Each directed street becomes one node in the line graph.",
        "The new state remembers the street the runner just used.",
    )
    scene.play(
        FadeOut(guide), FadeOut(gentle_note), FadeOut(sharp_note), FadeIn(right_title),
        ReplacementTransform(costs_caption, transform_caption), run_time=0.76,
    )
    street_copies = [street[0].copy() for street in (incoming, outgoing_gentle, outgoing_sharp)]
    tokens = [
        Dot(stroke.get_center(), radius=0.11, color=color).set_z_index(3)
        for stroke, color in zip(street_copies, (BLUE, TEAL, AMBER))
    ]
    scene.add(*street_copies)
    scene.play(
        LaggedStart(
            *[
                AnimationGroup(stroke.animate.scale(0.05).set_opacity(0), FadeIn(token, scale=0.5))
                for stroke, token in zip(street_copies, tokens)
            ],
            lag_ratio=0.22,
        ),
        run_time=0.78,
    )
    scene.remove(*street_copies)
    scene.play(
        LaggedStart(
            *[token.animate.move_to(card.get_center()) for token, card in zip(tokens, states)],
            lag_ratio=0.22,
        ),
        run_time=1.26,
    )
    scene.play(
        *[AnimationGroup(FadeOut(token), FadeIn(card, scale=0.72)) for token, card in zip(tokens, states)],
        run_time=0.48,
    )
    scene.wait(2.20)

    transitions = [
        Arrow(
            xy(2.32, -0.04), xy(4.30, 0.87), color=TEAL, buff=0.02,
            stroke_width=3, max_tip_length_to_length_ratio=0.13,
        ),
        Arrow(
            xy(2.32, -0.27), xy(4.30, -1.06), color=AMBER, buff=0.02,
            stroke_width=3, max_tip_length_to_length_ratio=0.13,
        ),
    ]
    transition_notes = [
        label(f"+{gentle['turn_cost']:,.1f} turn", 3.11, 0.81, 23, TEAL, bold=True),
        label(f"+{sharp['turn_cost']:,.1f} turn", 3.11, -1.15, 23, AMBER, bold=True),
    ]
    transition_key = label(
        "Arc weight = next street cost + turn cost", 3.36, -1.88, 23, MUTED,
    )
    arcs_caption = caption(
        "The arc is the ordered pair of streets.",
        "A legal continuation links A → B to B → C or B → D. Both remember the turn at B.",
    )
    scene.play(
        GrowArrow(transitions[0]), FadeIn(transition_notes[0]),
        ReplacementTransform(transform_caption, arcs_caption), run_time=0.82,
    )
    scene.play(
        GrowArrow(transitions[1]), FadeIn(transition_notes[1]), FadeIn(transition_key),
        run_time=0.82,
    )
    scene.wait(3.10)

    conclusion = caption(
        "The marathon MILP makes its decisions on the street graph.",
        "It chooses each directed street separately and charges a turn when both streets are used.",
    )
    scene.play(
        ReplacementTransform(arcs_caption, conclusion),
        Indicate(context[-1], color=BLUE, scale_factor=1.85), run_time=1.00,
    )
    scene.wait(3.55)
    scene.play(
        *[FadeOut(obj) for obj in scene.mobjects if id(obj) not in previous],
        run_time=0.58,
    )


class GraphChapterPreview(Scene):
    """Isolated chapter render using the exported junction when available."""

    def construct(self):
        import json
        from pathlib import Path

        self.camera.background_color = BACKGROUND
        path = Path(__file__).resolve().parent / "output" / "data" / "boston_network.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        play_graph_chapter(self, data)
