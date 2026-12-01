"""Geographic chapters rendered from projected Boston graph and solver data."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from manim import (
    DOWN,
    UP,
    Circle,
    Dot,
    FadeIn,
    FadeOut,
    ImageMobject,
    Line,
    Polygon,
    Transform,
    VGroup,
    VMobject,
    ValueTracker,
    linear,
)
from PIL import Image, ImageColor, ImageDraw

from theme import AMBER, BLUE, BORDER, INK, MUTED, PANEL, STREET, TEAL, heading, label, panel, put_top_left, stack


@dataclass(frozen=True)
class MapView:
    bounds: tuple[float, float, float, float]
    center: tuple[float, float]
    width: float
    height: float

    @property
    def scale(self):
        west, south, east, north = self.bounds
        return min(self.width / (east - west), self.height / (north - south))

    def project(self, coordinates):
        xy = np.asarray(coordinates, dtype=float)[..., :2]
        midpoint = (np.asarray(self.bounds[:2]) + self.bounds[2:]) / 2
        canvas = (xy - midpoint) * self.scale + self.center
        return np.concatenate((canvas, np.zeros((*canvas.shape[:-1], 1))), axis=-1)


def _paths_layer(paths, view, color, width, opacity=1.0):
    """Pack all straight polyline legs into one Manim object for Cairo."""
    curves = []
    for path in paths:
        coords = view.project(path)
        if len(coords) < 2:
            continue
        starts, ends = coords[:-1], coords[1:]
        shifts = (ends - starts) / 3.0
        curves.append(np.stack((starts, starts + shifts, ends - shifts, ends), axis=1).reshape(-1, 3))
    layer = VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity)
    if curves:
        layer.set_points(np.vstack(curves))
    return layer


def _graticule(view, spacing):
    west, south, east, north = view.bounds
    vertical = [[(x, south), (x, north)] for x in np.arange(np.ceil(west / spacing) * spacing, east, spacing)]
    horizontal = [[(west, y), (east, y)] for y in np.arange(np.ceil(south / spacing) * spacing, north, spacing)]
    return _paths_layer(vertical + horizontal, view, BORDER, 1, opacity=0.66)


def _node_layer(nodes, view, radius, color=BLUE, opacity=0.35):
    if not nodes:
        return VMobject()
    template = Circle(radius=radius).get_points()
    centers = view.project(nodes)
    dots = VMobject(fill_color=color, fill_opacity=opacity, stroke_width=0)
    dots.set_points((template[None, :, :] + centers[:, None, :]).reshape(-1, 3))
    return dots


def _city_layer(coordinates, view, color, opacity, *, node_radius=None):
    """Rasterize the dense city layer at print resolution for smooth playback."""
    density = 260
    width, height = round(view.width * density), round(view.height * density)
    image = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(image)
    ink = (*ImageColor.getrgb(color), round(opacity * 255))
    center = np.asarray(view.center)
    origin = np.array([width / 2, height / 2])
    pixels = np.array([density, -density])
    if node_radius is None:
        for path in coordinates:
            xy = (view.project(path)[:, :2] - center) * pixels + origin
            draw.line([tuple(point) for point in xy], fill=ink, width=2)
    else:
        radius = node_radius * density
        xy = (view.project(coordinates)[:, :2] - center) * pixels + origin
        for x, y in xy:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=ink)
    return ImageMobject(np.array(image)).scale_to_fit_width(view.width).move_to([*view.center, 0])


def _scale_bar(view, x, y, length_m, caption):
    length = length_m * view.scale
    rail = Line([x, y, 0], [x + length, y, 0], color=MUTED, stroke_width=1.6)
    caps = VGroup(*(Line([v, y - 0.042, 0], [v, y + 0.042, 0], color=MUTED, stroke_width=1.6)
                    for v in (x, x + length)))
    text = label(caption, 14, MUTED, mono=True).next_to(rail, UP, buff=0.095)
    return VGroup(rail, caps, text)


def _north_marker(x, y):
    arrow = Polygon([x, y + 0.15, 0], [x - 0.073, y - 0.055, 0], [x + 0.073, y - 0.055, 0],
                    stroke_width=0, fill_color=BLUE, fill_opacity=1)
    return VGroup(arrow, label("N", 13, BLUE, bold=True, mono=True).next_to(arrow, DOWN, buff=0.065))


def _map_credit(data):
    return data.get("credit", "© OpenStreetMap contributors  ·  Elevation: USGS 3DEP")


def _junction(data):
    if data.get("junction"):
        return np.array(data["junction"]["center"])
    start = np.asarray(data["start"])
    counts = Counter(tuple(round(v, 2) for v in point[:2])
                     for street in data["streets"] for point in (street[0], street[-1]))
    junctions = np.array([xy for xy, count in counts.items() if count >= 3])
    if not len(junctions):
        return start
    return junctions[np.argmin(np.linalg.norm(junctions - start, axis=1))]


def _local_streets(paths, bounds):
    west, south, east, north = bounds
    # For the neighborhood insert, emit only legs wholly inside its frame.
    for path in paths:
        coords = np.asarray(path)
        keep = ((west <= coords[:, 0]) & (coords[:, 0] <= east)
                & (south <= coords[:, 1]) & (coords[:, 1] <= north))
        for first in np.flatnonzero(keep[:-1] & keep[1:]):
            yield coords[first:first + 2]


def _node_marker(xy, *, color=TEAL):
    return Dot(xy, radius=0.095, color=color).set_stroke(PANEL, width=1.8)


def play_boston_network(scene, data):
    """Introduce the whole graph, then bring a real junction into view."""
    extent = tuple(data["bounds"])
    view = MapView(extent, (2.40, -0.08), 8.05, 5.48)
    map_panel = panel(2.4, -0.05, 8.52, 6.90)
    grid = _graticule(view, 2000.0)
    streets = _city_layer(data["streets"], view, STREET, 0.91)
    nodes = _city_layer(data["nodes"], view, BLUE, 0.38, node_radius=0.009)
    title = put_top_left(stack(
        label("BOSTON  /  ROUTE OPTIMIZATION", 17, TEAL, bold=True, mono=True),
        label("A smoother", 54, bold=True),
        label("marathon", 54, bold=True),
        label("Designing a 42.195 km loop\nfrom streets, hills, and turns", 23, MUTED),
        spacing=0.22,
    ), -6.35, 2.96)
    meta = put_top_left(stack(
        label(f"{len(data['nodes']):,}  graph nodes", 25, INK, mono=True),
        label(f"{data['metadata']['directed_edge_count']:,} directed street segments", 19, MUTED),
    ), -6.33, -2.25)
    map_caption = put_top_left(label("BOSTON STREET NETWORK", 17, BLUE, bold=True, mono=True), -1.54, 3.18)
    map_key = put_top_left(label("Line  /  street     Dot  /  graph node", 15, MUTED, mono=True), -1.54, -3.07)
    scale = _scale_bar(view, 5.02, -3.19, 1000, "1 km")
    north = _north_marker(6.15, 2.96)
    credit = put_top_left(label("© OpenStreetMap contributors", 14, MUTED), -6.33, -3.3)
    scene.play(FadeIn(map_panel), FadeIn(grid), FadeIn(map_caption), FadeIn(north), FadeIn(scale), run_time=0.7)
    scene.play(FadeIn(streets), FadeIn(title, shift=UP * 0.12), run_time=1.8)
    scene.play(FadeIn(nodes), FadeIn(meta), FadeIn(map_key), FadeIn(credit), run_time=1.3)
    scene.wait(2.3)

    focus = _junction(data)
    focus_on_map = _node_marker(view.project(focus))
    local_bounds = (focus[0] - 225, focus[1] - 165, focus[0] + 225, focus[1] + 165)
    inset_view = MapView(local_bounds, (2.4, -0.10), 7.8, 5.35)
    local_grid = _graticule(inset_view, 100)
    local_streets = _paths_layer(_local_streets(data["streets"], local_bounds), inset_view, BLUE, 2.4, 0.75)
    west, south, east, north_bound = local_bounds
    local_nodes = [[x, y] for x, y in data["nodes"] if west <= x <= east and south <= y <= north_bound]
    inside_nodes = _node_layer(local_nodes, inset_view, 0.052, opacity=0.95)
    close_focus = _node_marker(inset_view.project(focus))
    local_caption = put_top_left(label("JUNCTION NEAR BOYLSTON STREET", 17, BLUE, bold=True, mono=True), -1.54, 3.18)
    local_scale = _scale_bar(inset_view, 4.16, -3.19, 100, "100 m")
    local_note = put_top_left(stack(
        label("Zoom to a junction", 33, bold=True),
        label("Each street has a direction.\nThe turn depends on two streets.", 21, MUTED),
        spacing=0.24,
    ), -6.33, 1.12)
    scene.play(FadeIn(focus_on_map, scale=0.5), run_time=0.65)
    scene.wait(0.65)
    scene.play(
        FadeOut(grid), FadeOut(streets), FadeOut(nodes), FadeOut(title), FadeOut(meta), FadeOut(scale),
        FadeIn(local_grid), FadeIn(local_streets), FadeIn(inside_nodes), FadeIn(local_note), FadeIn(local_scale),
        Transform(focus_on_map, close_focus), Transform(map_caption, local_caption),
        run_time=1.5,
    )
    scene.wait(2.9)
    scene.play(*(FadeOut(mob) for mob in scene.mobjects), run_time=0.7)


def _key_swatch(color, text):
    dash = Line([-0.2, 0, 0], [0.2, 0, 0], color=color, stroke_width=5)
    caption = label(text, 19, MUTED).next_to(dash, direction=np.array([1, 0, 0]), buff=0.14)
    return VGroup(dash, caption)


def _take_rounds(rounds):
    if len(rounds) <= 8:
        return list(enumerate(rounds, start=1))
    indices = sorted({0, 1, len(rounds) // 2, len(rounds) - 2, len(rounds) - 1})
    return [(i + 1, rounds[i]) for i in indices]


def play_boston_rounds(scene, data):
    """Replay the recorded incumbents in geographic space."""
    solver = data["solver"]
    rounds = solver["rounds"]
    selected_points = np.array([
        point for entry in rounds for part in entry["components"]
        for path in part["paths"] for point in path
    ])
    bounds = tuple(np.r_[selected_points.min(axis=0) - 240, selected_points.max(axis=0) + 240])
    view = MapView(bounds, (-2.34, -0.30), 7.58, 4.87)
    backdrop = panel(-2.34, -0.28, 8.15, 5.36)
    target_km = solver["target_m"] / 1000
    header = heading(f"BOSTON  /  {target_km:g} KM EXAMPLE", "From candidate cycles to one loop")
    streets = _city_layer(_local_streets(data["streets"], bounds), view, STREET, 0.66)
    grid = _graticule(view, 500)
    start = _node_marker(view.project(data["start"]))
    details = panel(4.22, -0.27, 4.5, 5.36)
    legends = put_top_left(stack(_key_swatch(TEAL, "Start-connected component"),
                                 _key_swatch(AMBER, "Disconnected cycles"), spacing=0.23), 2.3, -1.32)
    before, after = solver["before"]["edges"], solver["after"]["edges"]
    pruning = put_top_left(
        label(f"Distance pruning retained\n{after:,} of {before:,} directed streets.", 17, MUTED),
        2.3, -2.16,
    )
    tolerance_m = solver["tolerance_m"]
    footer = put_top_left(
        label(f"Recorded HiGHS cut rounds  ·  Hard window ±{tolerance_m:g} m", 17, MUTED),
        -6.34, -3.28,
    )
    scene.play(FadeIn(header), FadeIn(backdrop), FadeIn(grid), FadeIn(streets), FadeIn(details),
               FadeIn(legends), FadeIn(pruning), FadeIn(footer), FadeIn(start), run_time=1)

    previous = None
    previous_count = 0
    for index, entry in _take_rounds(rounds):
        connected = [path for part in entry["components"] if part["contains_start"] for path in part["paths"]]
        separate = [part for part in entry["components"] if not part["contains_start"]]
        detached = [path for part in separate for path in part["paths"]]
        trail = _paths_layer(connected, view, TEAL, 4.15)
        extra = _paths_layer(detached, view, AMBER, 3.6)
        trail.set_z_index(1)
        extra.set_z_index(1)
        start.set_z_index(2)
        if separate:
            number = len(separate)
            summary = "cycle outside the start" if number == 1 else "cycles outside the start"
            status = (
                "New cycles can appear after cuts."
                if previous_count and number > previous_count
                else "Add exit cuts and re-solve."
            )
        else:
            number = 1
            summary = "connected loop"
            status = f"Return the {data['route']['stats']['length_m'] / 1000:.3f} km loop."
        content = put_top_left(stack(
            label(f"CUT ROUND  {index:02d} / {len(rounds):02d}", 19, BLUE, bold=True, mono=True),
            label(str(number), 62, AMBER if separate else TEAL, bold=True),
            label(summary, 21, bold=True),
            label(status, 18, MUTED),
            spacing=0.21,
        ), 2.3, 1.8)
        current = VGroup(trail, extra, content)
        transition = [FadeOut(previous)] if previous is not None else []
        scene.play(*transition, FadeIn(current), run_time=0.75)
        scene.wait(2.2 if index != len(rounds) else 3.0)
        previous = current
        previous_count = len(separate)
    scene.play(*(FadeOut(mob) for mob in scene.mobjects), run_time=0.7)


def _route_samples(points, step_m=24.0):
    points = np.asarray(points, dtype=float)
    distance = points[:, 3]
    n = max(2, int(np.ceil(distance[-1] / step_m)) + 1)
    samples = np.linspace(0.0, distance[-1], n)
    return samples, np.column_stack([np.interp(samples, distance, points[:, i]) for i in range(3)])


def _position_at_fraction(points, fraction):
    position = fraction * (len(points) - 1)
    index = min(int(position), len(points) - 2)
    return points[index] + (position - index) * (points[index + 1] - points[index])


def _profile(route_samples, sample_distances, tracker):
    x0, x1, y0, y1 = 2.71, 6.30, -2.43, -1.4
    elevation = route_samples[:, 2]
    zlo = 10 * np.floor(elevation.min() / 10)
    zhi = max(zlo + 10, 10 * np.ceil(elevation.max() / 10))
    coords = np.column_stack((
        x0 + (x1 - x0) * sample_distances / sample_distances[-1],
        y0 + (y1 - y0) * (elevation - zlo) / (zhi - zlo),
        np.zeros_like(elevation),
    ))
    profile = VMobject(stroke_color=TEAL, stroke_width=2.5).set_points_as_corners(coords)
    edges = VGroup(
        Line([x0, y0, 0], [x1, y0, 0], color=BORDER),
        Line([x0, y1, 0], [x1, y1, 0], color=BORDER),
    )
    context = VGroup(
        put_top_left(label("TERRAIN ELEVATION", 15, BLUE, bold=True, mono=True), 2.50, -0.92),
        label(f"{zhi:.0f} m", 13, MUTED, mono=True).move_to([x0 - 0.01, y1 + 0.10, 0]),
        label(f"{zlo:.0f} m", 13, MUTED, mono=True).move_to([x0 - 0.01, y0 - 0.14, 0]),
        label(f"{sample_distances[-1] / 1000:.1f} km", 13, MUTED, mono=True).move_to([x1 - 0.42, y0 - 0.14, 0]),
    )
    runner = Dot(coords[0], color=INK, radius=0.048)
    line = profile.copy()
    line.add_updater(lambda mob: mob.pointwise_become_partial(profile, 0, tracker.get_value()))
    runner.add_updater(lambda mob: mob.move_to(_position_at_fraction(coords, tracker.get_value())))
    return VGroup(edges, context), line, runner


def _route_badges(route, total_km):
    stats = route["stats"]
    column = stack(
        label(f"{total_km:.3f} km", 44, TEAL, bold=True),
        label("Start and finish on Boylston St.", 19, MUTED),
        label(f"{stats['ascent_m']:.0f} m climb    {stats['descent_m']:.0f} m descent", 19, INK),
        label(f"{len(route['turns'])} priced turns", 19, INK),
        spacing=0.17,
    )
    return put_top_left(column, 2.50, 1.89)


def _landmark_labels(data, view):
    markers = VGroup()
    for name, offset in (
        ("Harvard Square", (-0.28, -0.19)),
        ("Fenway Park", (-0.22, 0.12)),
        ("Downtown", (0.08, 0.15)),
        ("Brookline", (0.42, -0.23)),
    ):
        if name in data.get("landmarks", {}):
            near = view.project(data["landmarks"][name]) + np.array([*offset, 0])
            markers.add(label(name, 15, MUTED, bold=True).move_to(near))
    return markers


def play_boston_course(scene, data):
    """Draw the selected course in route order alongside its elevation profile."""
    route = data["route"]
    view = MapView(tuple(data["bounds"]), (-2.18, -0.24), 7.75, 5.20)
    backdrop = panel(-2.18, -0.24, 8.38, 5.64)
    header = heading("THE MARATHON RUN", "A marathon loop through Boston")
    details = panel(4.37, -0.24, 4.07, 5.64)
    streets = _city_layer(data["streets"], view, STREET, 0.72)
    grid = _graticule(view, 2000)
    neighborhoods = _landmark_labels(data, view)
    north = _north_marker(1.66, 2.18)
    scale = _scale_bar(view, 0.49, -2.75, 1000, "1 km")
    distances, samples = _route_samples(route["points"])
    total = float(distances[-1])
    positions = view.project(samples)
    tracker = ValueTracker(0)
    path = VMobject(stroke_color=TEAL, stroke_width=4.2).set_points_as_corners(positions)
    path_reveal = path.copy()
    path_reveal.add_updater(lambda mob: mob.pointwise_become_partial(path, 0, tracker.get_value()))
    runner = Dot(positions[0], radius=0.081, color=INK)
    runner.add_updater(lambda mob: mob.move_to(_position_at_fraction(positions, tracker.get_value())))
    start = _node_marker(positions[0])
    start.set_z_index(2)
    runner.set_z_index(3)
    stats = _route_badges(route, total / 1000)
    profile_context, profile_reveal, profile_runner = _profile(samples, distances, tracker)
    foot = put_top_left(label(_map_credit(data), 16, MUTED), -6.35, -3.29)
    source = put_top_left(label("Turn-aware warm start → HiGHS", 16, MUTED), 2.50, -3.29)
    scene.play(
        FadeIn(header), FadeIn(backdrop), FadeIn(grid), FadeIn(streets), FadeIn(details), FadeIn(scale),
        FadeIn(north), FadeIn(foot), FadeIn(source), FadeIn(neighborhoods), run_time=1.1,
    )
    scene.play(FadeIn(profile_context), FadeIn(start), FadeIn(stats), run_time=1.0)
    scene.add(path_reveal, profile_reveal, runner, profile_runner)
    scene.play(tracker.animate.set_value(1), rate_func=linear, run_time=12)
    for mob in (path_reveal, profile_reveal, runner, profile_runner):
        mob.clear_updaters()
    largest_turns = sorted(route["turns"], key=lambda turn: -turn["cost"])[:5]
    hotspots = VGroup(*(Dot(view.project([turn["x"], turn["y"]]), radius=0.062, color=AMBER)
                       for turn in largest_turns))
    turn_key = VGroup(
        Dot([-5.82, -2.76, 0], radius=0.053, color=AMBER),
        put_top_left(label("Largest turn charges", 15, MUTED), -5.65, -2.68),
    )

    solver = data["solver"]
    final_round = solver["rounds"][-1]
    gap = final_round.get("gap_rel")
    if gap is None:
        status = "Feasible closed loop"
    elif gap <= 1e-9:
        status = "Objective gap 0% · model optimum"
    else:
        status = f"Feasible · {100 * gap:.1f}% objective gap"
    target_km = solver["target_m"] / 1000
    tolerance_m = solver["tolerance_m"]
    caption = put_top_left(stack(
        label(status, 16, AMBER, bold=True),
        label(f"Target {target_km:.3f} km  ·  tolerance ±{tolerance_m:g} m", 15, MUTED),
        spacing=0.15,
    ), 2.50, -0.19)
    scene.play(FadeOut(runner), FadeOut(profile_runner), FadeIn(hotspots), FadeIn(turn_key), FadeIn(caption), run_time=1)
    scene.wait(6)
