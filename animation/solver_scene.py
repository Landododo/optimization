"""Explain the production loop model with a small, explicitly labeled example."""

import numpy as np
from manim import (
    Arrow,
    Create,
    DashedVMobject,
    Dot,
    FadeIn,
    FadeOut,
    GrowArrow,
    Line,
    ReplacementTransform,
    RoundedRectangle,
    VGroup,
)

from theme import AMBER, BLUE, BORDER, INK, MUTED, PANEL, STREET, TEAL, heading, label, panel
from theme import elevation_terms

CORAL = "#8B4440"


def _p(x, y):
    return np.array([x, y, 0.0])


def _left(value, x, y, size=22, color=INK, bold=False):
    mob = label(value, size, color, bold=bold)
    return mob.move_to(_p(x + mob.width / 2, y))


def _rule_line(x1, x2, y):
    return Line(_p(x1, y), _p(x2, y), color=BORDER, stroke_width=1.5)


def _panel(x, width):
    return panel(x, -0.13, width, 4.65)


def _node(name, point, color=MUTED):
    dot = Dot(point, radius=0.18, color=PANEL, stroke_color=color, stroke_width=2)
    node_label = label(name, 16, color, bold=True).move_to(point)
    return VGroup(dot, node_label)


def _arrow(a, b, color=STREET, width=3.5, buff=0.21):
    return Arrow(
        a,
        b,
        color=color,
        buff=buff,
        stroke_width=width,
        max_tip_length_to_length_ratio=0.13,
        max_stroke_width_to_length_ratio=8,
    )


def _end_slide(scene):
    scene.play(*(FadeOut(mob) for mob in tuple(scene.mobjects)), run_time=0.36)


def _distance_leg(x1, x2, y, value, color):
    arrow = _arrow(_p(x1, y), _p(x2, y), color)
    distance_label = label(value, 21, color, bold=True).move_to(_p((x1 + x2) / 2, y - 0.4))
    return VGroup(arrow, distance_label)


def _prune(scene, target_m, solver):
    title = heading("BEFORE OPTIMIZATION", "Remove streets that cannot fit")
    cards = VGroup(_panel(-2.99, 6.72), _panel(3.53, 5.64))
    columns = (-5.61, -4.13, -2.62, -1.13)
    safe_y, long_y = 0.88, -0.96
    sample = _left("ILLUSTRATIVE 12 KM TARGET", -6.02, 1.78, 15, MUTED, True)
    divider = _rule_line(-6.03, 0.00, -0.27)

    upper = VGroup(*[
        _node(name, _p(x, safe_y), AMBER if name == "S" else MUTED)
        for name, x in zip(("S", "u", "v", "S"), columns)
    ])
    lower = VGroup(*[
        _node(name, _p(x, long_y), AMBER if name == "S" else MUTED)
        for name, x in zip(("S", "u", "w", "S"), columns)
    ])
    legs = [
        _distance_leg(columns[i], columns[i + 1], y, value, color)
        for y, values in ((safe_y, ("4.0", "2.0", "5.0")), (long_y, ("4.0", "3.0", "7.0")))
        for i, (value, color) in enumerate(zip(values, (BLUE, AMBER, TEAL)))
    ]
    units = _left("Distances in km", -6.01, -2.06, 15, MUTED)
    rule = VGroup(
        _left("DISTANCE LOWER BOUND", 1.02, 1.78, 15, MUTED, True),
        _left("Dijkstra from start to u", 1.02, 1.25, 22, BLUE, True),
        _left("+ length of the candidate street", 1.02, 0.77, 20, AMBER, True),
        _left("+ Dijkstra from S to v on reversed graph", 1.02, 0.29, 19, TEAL, True),
        _rule_line(1.02, 6.02, -0.03),
        _left("Pruning cap = 1.10 × target", 1.02, -0.45, 21, INK, True),
    )
    pass_label = _left("11.0 ≤ 13.2 km   KEEP", 1.02, -1.03, 23, TEAL, True)
    fail_label = _left("14.0 > 13.2 km   PRUNE", 1.02, -1.62, 23, CORAL, True)
    cap_km = 1.1 * target_m / 1000
    before, after = solver.get("before", {}), solver.get("after", {})
    footer_text = f"The Boston run uses a {cap_km:.3f} km pruning cap."
    if "edges" in before and "edges" in after:
        footer_text = (
            f"Boston kept {after['edges']:,} of {before['edges']:,} "
            f"directed streets with a {cap_km:.3f} km cap."
        )
    footer = _left(footer_text, -6.35, -3.04, 22, MUTED)
    scene.play(FadeIn(title), FadeIn(cards), FadeIn(sample), FadeIn(divider), run_time=0.75)
    scene.play(FadeIn(upper), FadeIn(lower), FadeIn(units), FadeIn(rule[0]), run_time=0.58)
    for i in range(3):
        scene.play(
            FadeIn(rule[i + 1]),
            GrowArrow(legs[i][0]), FadeIn(legs[i][1]),
            GrowArrow(legs[i + 3][0]), FadeIn(legs[i + 3][1]),
            run_time=0.65,
        )
    scene.play(FadeIn(rule[4]), FadeIn(rule[5]), run_time=0.65)
    scene.play(FadeIn(pass_label), run_time=0.5)
    scene.play(
        FadeIn(fail_label),
        *(mob.animate.set_opacity(0.3) for mob in (*lower, legs[3], legs[4], legs[5])),
        run_time=0.7,
    )
    scene.play(FadeIn(footer), run_time=0.4)
    scene.wait(3.15)
    _end_slide(scene)


def _model(scene, target_m, tolerance_m, data):
    title = heading("MIXED-INTEGER LINEAR PROGRAM", "Choose streets and charge their turns")
    cards = VGroup(_panel(-2.99, 6.72), _panel(3.53, 5.64))
    a, b, c = _p(-5.58, 0.36), _p(-3.44, 0.36), _p(-3.44, 1.37)
    ab, bc = _arrow(a, b, TEAL, 5), _arrow(b, c)
    ab_chosen = label("x_AB = 1", 22, TEAL, bold=True).move_to(_p(-4.5, -0.08))
    bc_open = _left("x_BC = 0", -3.00, 0.89, 23, MUTED, True)
    bc_chosen = _left("x_BC = 1", -3.00, 0.89, 23, TEAL, True)
    decision = VGroup(
        _left("BINARY STREET CHOICES", -6.00, 1.78, 15, MUTED, True),
        _node("A", a, TEAL), _node("B", b, TEAL), _node("C", c, MUTED),
        _rule_line(-6.00, 0.00, -0.47),
        _left("z ≥ x_AB + x_BC − 1", -6.00, -0.92, 25, AMBER, True),
        _left("0 ≤ z ≤ 1", -6.00, -1.43, 21, MUTED),
    )
    charge_zero = _left("z = 0    •    0 turn points", -6.00, -1.96, 23, MUTED, True)
    charge_one = _left("z = 1    •    +720 points at 90°", -6.00, -1.96, 23, AMBER, True)
    limits = VGroup(
        _left("ROUTE CONSTRAINTS", 1.02, 1.78, 15, MUTED, True),
        _left("Balanced arrivals and departures", 1.02, 1.30, 20, INK, True),
        _left("One arrival and departure at start", 1.02, 0.88, 20, INK, True),
        _left("At most one visit per model node", 1.02, 0.46, 20, INK, True),
        _left("At most one direction per node pair", 1.02, 0.04, 20, INK, True),
        _rule_line(1.02, 6.02, -0.34),
        _left("HARD DISTANCE WINDOW", 1.02, -0.79, 15, MUTED, True),
        _left(
            f"{(target_m - tolerance_m) / 1000:.3f} ≤ Σ length × x ≤ {(target_m + tolerance_m) / 1000:.3f}",
            1.02, -1.29, 23, TEAL, True,
        ),
        _left("Lengths in km", 1.02, -1.75, 15, MUTED),
    )
    terms = ["street distance", *elevation_terms(data, "climb", "descent"), "turn points"]
    objective = " + ".join(terms)
    footer = _left(f"Minimize {objective}.", -6.35, -3.04, 22, MUTED)
    scene.play(FadeIn(title), FadeIn(cards), run_time=0.68)
    scene.play(FadeIn(decision[:4]), FadeIn(limits[0]), GrowArrow(ab), FadeIn(bc), run_time=0.74)
    scene.play(FadeIn(ab_chosen), FadeIn(bc_open), FadeIn(limits[1:5]), run_time=0.76)
    scene.play(FadeIn(decision[4:]), FadeIn(charge_zero), run_time=0.76)
    scene.wait(0.65)
    scene.play(
        bc.animate.set_color(TEAL),
        decision[3][0].animate.set_stroke(TEAL),
        decision[3][1].animate.set_color(TEAL),
        ReplacementTransform(bc_open, bc_chosen),
        ReplacementTransform(charge_zero, charge_one),
        run_time=0.86,
    )
    scene.play(FadeIn(limits[5:]), FadeIn(footer), run_time=0.82)
    scene.wait(3.15)
    _end_slide(scene)


def _tree_card(title, detail, x, y, width, color):
    panel = RoundedRectangle(
        width=width, height=0.9, corner_radius=0.15, stroke_color=color,
        stroke_width=1.5, fill_color=PANEL, fill_opacity=1,
    ).move_to(_p(x, y))
    title_label = _left(title, x - width / 2 + 0.18, y + 0.17, 15, color, True)
    detail_label = _left(detail, x - width / 2 + 0.18, y - 0.16, 20, INK, True)
    return VGroup(panel, title_label, detail_label)


def _branch(scene):
    title = heading("HOW HiGHS SEARCHES", "Branch on fractional street choices")
    cards = VGroup(_panel(-2.99, 6.72), _panel(3.53, 5.64))
    top = _tree_card("LINEAR RELAXATION", "Example: x = 0.4", -2.99, 1.13, 3.28, BLUE)
    relax_rule = label("Allow 0 ≤ x ≤ 1 to compute a bound", 17, MUTED).move_to(_p(-2.99, 1.88))
    left = _tree_card("BRANCH A", "Fix x = 0", -4.63, -0.81, 2.52, CORAL)
    right = _tree_card("BRANCH B", "Fix x = 1", -1.34, -0.81, 2.52, TEAL)
    branch_a = _arrow(_p(-3.59, 0.65), _p(-4.49, -0.36), CORAL, buff=0)
    branch_b = _arrow(_p(-2.40, 0.65), _p(-1.47, -0.36), TEAL, buff=0)
    prune_note = label("Skip this branch", 17, CORAL).move_to(_p(-4.63, -1.62))
    keep_note = label("Keep searching", 17, TEAL).move_to(_p(-1.34, -1.62))
    bound_rule = VGroup(
        _left("ILLUSTRATIVE MINIMIZATION BOUNDS", 1.02, 1.78, 14, MUTED, True),
        _left("178    best integer score found", 1.02, 1.18, 20, INK, True),
        _rule_line(1.02, 6.02, 0.75),
        _left("183    branch A lower bound", 1.02, 0.23, 20, CORAL, True),
        _left("The score cannot beat 178.", 1.02, -0.18, 19, MUTED),
        _left("164    branch B lower bound", 1.02, -0.90, 20, TEAL, True),
        _left("A better score is still possible.", 1.02, -1.31, 19, MUTED),
    )
    footer = _left(
        "HiGHS also uses cutting planes and heuristics to tighten bounds and find selections.",
        -6.35, -3.04, 21, MUTED,
    )
    scene.play(
        FadeIn(title), FadeIn(cards), FadeIn(bound_rule[0]), FadeIn(top), FadeIn(relax_rule),
        run_time=0.73,
    )
    scene.play(GrowArrow(branch_a), GrowArrow(branch_b), FadeIn(left), FadeIn(right), run_time=0.85)
    scene.play(FadeIn(bound_rule[1:3]), run_time=0.56)
    scene.play(FadeIn(bound_rule[3:5]), FadeIn(prune_note), run_time=0.65)
    scene.play(FadeIn(bound_rule[5:]), FadeIn(keep_note), run_time=0.65)
    scene.play(FadeIn(footer), run_time=0.46)
    scene.wait(2.65)
    _end_slide(scene)


def _return_street(start, end, color, drop):
    start_bottom, end_bottom = start - _p(0, drop), end - _p(0, drop)
    # The elbow represents a single street. The arrowhead identifies its direction.
    return VGroup(
        Line(start - _p(0, 0.19), start_bottom, color=color, stroke_width=3.5),
        Line(start_bottom, end_bottom, color=color, stroke_width=3.5),
        _arrow(end_bottom, end - _p(0, 0.19), color, 3.5, buff=0),
    )


def _cut(scene):
    title = heading("CONNECTIVITY CUTS", "Turn disconnected cycles into one course")
    cards = VGroup(_panel(-2.70, 7.30), _panel(3.81, 5.08))
    s, b, c = _p(-5.65, 0.31), _p(-4.84, 1.30), _p(-4.02, 0.31)
    d, e, f = _p(-2.25, 0.31), _p(-1.39, 1.30), _p(-0.52, 0.31)
    # Both selections have six 2 km edges and satisfy a 12 km toy distance target.
    nodes = VGroup(
        _node("S", s, AMBER), _node("B", b, TEAL), _node("C", c, TEAL),
        _node("D", d, BLUE), _node("E", e, BLUE), _node("F", f, BLUE),
    )
    outer = VGroup(_arrow(s, b, TEAL), _arrow(b, c, TEAL), _arrow(d, e, BLUE), _arrow(e, f, BLUE))
    left_close = _return_street(c, s, TEAL, 0.64)
    right_close = _return_street(f, d, BLUE, 0.64)
    connection = _arrow(c, d, STREET)
    exit_street = _return_street(f, s, STREET, 1.59)
    boundary = DashedVMobject(
        RoundedRectangle(
            width=2.53, height=2.11, corner_radius=0.16, color=AMBER, stroke_width=2,
        ).move_to(_p(-1.37, 0.59)),
        num_dashes=25, dashed_ratio=0.48,
    )
    group_label = label("Q", 20, AMBER, bold=True).move_to(_p(-0.55, 1.46))
    top_label = _left("TOY STREET GRAPH   •   2 KM PER EDGE", -6.02, 1.87, 14, MUTED, True)
    key = VGroup(
        Line(_p(-6.01, -1.92), _p(-5.79, -1.92), color=TEAL, stroke_width=3),
        Line(_p(-5.73, -1.92), _p(-5.51, -1.92), color=BLUE, stroke_width=3),
        _left("Chosen cycles", -5.37, -1.92, 15, MUTED),
        Line(_p(-3.53, -1.92), _p(-3.15, -1.92), color=STREET, stroke_width=3),
        _left("Available", -3.03, -1.92, 15, MUTED),
    )
    round_one = VGroup(
        _left("ROUND 1", 1.54, 1.78, 15, MUTED, True),
        _left("12 km, two cycles", 1.54, 1.23, 27, CORAL, True),
        _left("The cycle Q does not contain S.", 1.54, 0.69, 19, MUTED),
    )
    cut_note = VGroup(
        _rule_line(1.54, 6.01, 0.28),
        _left("If D is used, one selected", 1.54, -0.14, 20, INK, True),
        _left("street must leave Q.", 1.54, -0.54, 20, INK, True),
        _left("Σ exit x ≥ incoming x at D", 1.54, -1.09, 21, AMBER, True),
        _left("Dropping D also satisfies the cut.", 1.54, -1.60, 17, MUTED),
    )
    first_footer = _left(
        "Length and balanced arrivals and departures can hold for two disjoint cycles.",
        -6.35, -3.04, 21, MUTED,
    )
    second_footer = _left(
        "S → B → C → D → E → F → S",
        -6.35, -3.04, 23, TEAL, True,
    )
    round_two = VGroup(
        _left("ROUND 2", 1.54, 1.78, 15, MUTED, True),
        _left("12 km, one cycle", 1.54, 1.23, 27, TEAL, True),
        _left("Every chosen street connects to S.", 1.54, 0.69, 19, MUTED),
        _rule_line(1.54, 6.01, 0.28),
        _left("The solver can order the", 1.54, -0.14, 20, INK, True),
        _left("selected streets into a loop.", 1.54, -0.54, 20, INK, True),
    )
    scene.play(FadeIn(title), FadeIn(cards), FadeIn(top_label), run_time=0.73)
    scene.play(FadeIn(nodes), FadeIn(connection), FadeIn(exit_street), FadeIn(key), run_time=0.63)
    scene.play(
        *(GrowArrow(arrow) for arrow in outer),
        Create(left_close), Create(right_close), FadeIn(round_one[:2]), FadeIn(first_footer),
        run_time=0.97,
    )
    scene.wait(1.10)
    scene.play(Create(boundary), FadeIn(group_label), FadeIn(round_one[2]), run_time=0.76)
    scene.play(FadeIn(cut_note), exit_street.animate.set_color(AMBER), run_time=0.86)
    scene.wait(2.45)
    scene.play(
        FadeOut(left_close), FadeOut(right_close), FadeOut(boundary), FadeOut(group_label),
        FadeOut(round_one), FadeOut(cut_note), FadeOut(first_footer), FadeOut(key), run_time=0.53,
    )
    scene.play(
        connection.animate.set_color(TEAL), exit_street.animate.set_color(TEAL),
        outer[2:].animate.set_color(TEAL),
        *(node[0].animate.set_stroke(TEAL) for node in nodes[3:]),
        *(node[1].animate.set_color(TEAL) for node in nodes[3:]),
        FadeIn(round_two), FadeIn(second_footer),
        run_time=1.0,
    )
    # Walk the output route in order so the joined cycle can be followed visually.
    marker = Dot(s, radius=0.065, color=INK).set_z_index(5)
    scene.play(FadeIn(marker), run_time=0.25)
    for stop in (b, c, d, e, f, f - _p(0, 1.59), s - _p(0, 1.59), s):
        scene.play(marker.animate.move_to(stop), run_time=0.24)
    scene.play(FadeOut(marker), run_time=0.3)
    scene.wait(2.25)
    _end_slide(scene)


def play_solver_chapter(scene, data=None):
    """Animate the pruning, model, search, and connection constraints."""
    solver = (data or {}).get("solver", {})
    target_m = float(solver.get("target_m", 42195.0))
    tolerance_m = float(solver.get("tolerance_m", 200.0))
    _prune(scene, target_m, solver)
    _model(scene, target_m, tolerance_m, data)
    _branch(scene)
    _cut(scene)
