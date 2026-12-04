"""Export the Boston network, actual HiGHS rounds, and the chosen route for Manim."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import logging
import math
from pathlib import Path
import sys

import networkx as nx
import numpy as np
from pyproj import Transformer
import shapely

ANIMATION_ROOT = Path(__file__).resolve().parent
ANIMATION_DATA = ANIMATION_ROOT / "output" / "data"
ROOT = ANIMATION_ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from route_opt.boston import MARATHON, _sample_dem, insert_exact_node, load_graph
from route_opt.config import RouteConfig
from route_opt.costs import turn_angle_deg
from route_opt.evaluate import route_stats
from route_opt.solve_milp import prune_ellipse, solve_loop

METRIC_CRS = "EPSG:32619"
START_LONLAT = (-71.07847, 42.34962)
LANDMARKS = {
    "Boston Common": (-71.0657, 42.3551),
    "Copley Square": (-71.0766, 42.3504),
    "Fenway Park": (-71.0972, 42.3467),
    "MIT": (-71.0934, 42.3590),
    "Downtown": (-71.0570, 42.3578),
    "Brookline": (-71.1209, 42.3329),
    "Harvard Square": (-71.1190, 42.3734),
}


def write_json(path, data):
    """Publish complete JSON files even while an incremental solve is running."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    temp.replace(path)


class MetricGeometry:
    def __init__(self, graph, start):
        self.graph = graph
        self.origin = [graph.nodes[start][key] for key in ("x", "y")]

    def point(self, x, y):
        return [round(x - self.origin[0], 2), round(y - self.origin[1], 2)]

    def node(self, node):
        data = self.graph.nodes[node]
        return self.point(data["x"], data["y"])

    def street(self, u, v, simplify=0):
        line = self.graph.edges[u, v]["geometry"]
        if simplify:
            line = line.simplify(simplify)
        return [self.point(x, y) for x, y in line.coords]


def street_paths(geometry, graph):
    """Render shared pavement once while keeping the directed graph in the solver."""
    paths = {}
    for u, v in graph.edges:
        points = geometry.street(u, v, simplify=1)
        key = tuple(map(tuple, points))
        paths.setdefault(min(key, key[::-1]), points)
    return list(paths.values())


def export_junction(geometry, graph, config):
    # Prefer a compact junction near Copley with one straight and one right-angle exit.
    best = None
    for center, node in graph.nodes(data=True):
        if not node.get("is_intersection", True):
            continue
        x, y = geometry.node(center)
        if math.hypot(x, y) > 2000:
            continue
        neighbors = set(graph.predecessors(center)) | set(graph.successors(center))
        if len(neighbors) not in (3, 4):
            continue
        for u in graph.predecessors(center):
            arrive = graph.edges[u, center]
            if arrive["length"] < 15:
                continue
            exits = []
            for v in graph.successors(center):
                if v == u or graph.edges[center, v]["length"] < 15:
                    continue
                heading = graph.edges[center, v]["in_bearing"]
                exits.append((turn_angle_deg(arrive["out_bearing"], heading), str(v), v))
            if len(exits) < 2:
                continue
            straight = min(exits)
            sharp = min(exits, key=lambda exit_: abs(exit_[0] - 90))
            if straight == sharp or straight[0] > 30 or sharp[0] < 55:
                continue
            score = straight[0] + abs(sharp[0] - 90) + math.hypot(x, y) / 100
            if best is None or score < best[0]:
                best = score, u, center, [straight, sharp]
    if best is None:
        return None

    def edge_data(u, v):
        return {
            "points": geometry.street(u, v),
            "length_m": graph.edges[u, v]["length"],
            "street_cost": config.street_cost(graph, u, v),
        }

    _, incoming, center, exits = best
    x, y = geometry.node(center)
    nearby = graph.subgraph([
        node for node in graph
        if math.dist((x, y), geometry.node(node)) < 270
    ])
    return {
        "center": [x, y],
        "incoming": edge_data(incoming, center),
        "outgoing": [
            edge_data(center, v) | {
                "angle_deg": angle,
                "turn_cost": config.turn_cost(graph, incoming, center, v),
            }
            for angle, _, v in exits
        ],
        "near_streets": street_paths(geometry, nearby),
    }


def export_network(graph, geometry, start, config):
    nodes = [geometry.node(node) for node in graph]
    x, y = zip(*nodes)
    project = Transformer.from_crs("EPSG:4326", METRIC_CRS, always_xy=True)
    return {
        "crs": METRIC_CRS,
        "origin": geometry.origin,
        "bounds": [min(x), min(y), max(x), max(y)],
        "start": geometry.node(start),
        "start_lonlat": [graph.nodes[start][key] for key in ("lon", "lat")],
        "nodes": nodes,
        "streets": street_paths(geometry, graph),
        "landmarks": {
            name: geometry.point(*project.transform(*lonlat))
            for name, lonlat in LANDMARKS.items()
        },
        "junction": export_junction(geometry, graph, config),
        "metadata": {
            "settings": asdict(config),
            "street_source": "© OpenStreetMap contributors, ODbL, OSMnx bike network",
            "street_source_url": "https://www.openstreetmap.org/copyright",
            "dem_source": "USGS 3DEP bare-earth DEM, requested at 10 m",
            "dem_source_url": "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer",
            "region_bbox_lonlat": MARATHON.bbox,
            "node_count": graph.number_of_nodes(),
            "directed_edge_count": graph.number_of_edges(),
        },
    }


def finite_or_none(value):
    return float(value) if value is not None and math.isfinite(value) else None


def export_round(geometry, graph, start, round_number, chosen, stats):
    selected = nx.DiGraph(chosen)
    components = []
    for component in nx.weakly_connected_components(selected):
        subgraph = selected.subgraph(component)
        components.append({
            "contains_start": start in component,
            "length_m": sum(graph.edges[edge]["length"] for edge in subgraph.edges),
            "paths": [geometry.street(*edge) for edge in subgraph.edges],
        })
    components.sort(key=lambda component: (-component["contains_start"], -component["length_m"]))
    return {
        "round": round_number,
        "components": components,
        "cuts_added": len(components) - 1,
        "objective": finite_or_none(stats.objective),
        "best_bound": finite_or_none(stats.best_bound),
        "gap_rel": finite_or_none(stats.gap_rel),
        "status": stats.status_str,
        "selected_edge_count": len(chosen),
    }


def export_route(graph, geometry, route, start, config, result, dem):
    edge_pairs = list(zip(route, route[1:]))
    if route[0] != start or route[-1] != start or len(set(route[:-1])) != len(edge_pairs):
        raise ValueError("The selected route does not form a simple cycle at the start")
    if len(set(map(frozenset, edge_pairs))) != len(edge_pairs):
        raise ValueError("The selected route repeats a street")
    stats = route_stats(graph, route, config)
    if abs(stats.length_m - config.target_length_m) > config.length_tol_m + 1e-5:
        raise ValueError("The selected route falls outside the hard distance band")

    turns, edge_paths, metric_points = [], [], []
    cumulative_m = 0
    for i, (u, v) in enumerate(edge_pairs):
        edge = graph.edges[u, v]
        line = shapely.segmentize(edge["geometry"], 25)
        coords = list(line.coords)
        edge_offset = 0
        for previous, current in zip(coords, coords[1:]):
            metric_points.append((*previous, cumulative_m + edge_offset))
            edge_offset += math.dist(previous, current)
        cumulative_m += edge["length"]
        edge_paths.append(geometry.street(u, v))
        next_edge = edge_pairs[(i + 1) % len(edge_pairs)]
        angle = turn_angle_deg(edge["out_bearing"], graph.edges[next_edge]["in_bearing"])
        if angle > config.turn_threshold_deg:
            x, y = geometry.node(v)
            turns.append({
                "x": x, "y": y, "angle_deg": angle,
                "cost": config.turn_cost(graph, u, v, next_edge[1]),
                "distance_m": cumulative_m,
            })
    metric_points.append((*coords[-1], cumulative_m))
    xy = np.array([(x, y) for x, y, _ in metric_points])
    elevations = _sample_dem(dem, xy, METRIC_CRS)
    points = [
        [*geometry.point(x, y), round(float(elev), 2), round(distance, 2)]
        for (x, y, distance), elev in zip(metric_points, elevations)
    ]
    total_turn_cost = sum(turn["cost"] for turn in turns)
    if not math.isclose(stats.street_cost + total_turn_cost, result.objective, rel_tol=1e-7):
        raise ValueError("The selected route's recomputed score does not match the MILP objective")
    if points[0][:2] != points[-1][:2]:
        raise ValueError("The selected route does not close in map geometry")
    return {
        "node_ids": route,
        "points": points,
        "paths": edge_paths,
        "turns": turns,
        "stats": asdict(stats) | {
            "solver_objective": result.objective,
            "turn_cost_with_finish": total_turn_cost,
            "distance_error_m": stats.length_m - config.target_length_m,
            "directed_edges": len(edge_pairs),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=ROOT / "data/marathon_bike.pkl")
    parser.add_argument("--dem", type=Path, default=ROOT / "data/marathon_dem.tif")
    parser.add_argument("--output", type=Path, default=ANIMATION_DATA)
    parser.add_argument("--network-only", action="store_true")
    parser.add_argument("--target-km", type=float, default=42.195)
    parser.add_argument("--gap", type=float, default=0.99)
    parser.add_argument("--time-limit", type=int, default=120)
    parser.add_argument("--max-rounds", type=int, default=200)
    parser.add_argument("--seed-route", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    graph = load_graph(args.graph)
    start = insert_exact_node(graph, *START_LONLAT)
    config = RouteConfig(target_length_m=args.target_km * 1000, turn_k=0.2)
    geometry = MetricGeometry(graph, start)
    network = export_network(graph, geometry, start, config)
    write_json(args.output / "boston_network.json", network)
    if args.network_only:
        return

    pruned = prune_ellipse(graph, start, config.target_length_m * 1.1)
    kept = set(pruned.edges)
    excluded = graph.edge_subgraph(edge for edge in graph.edges if edge not in kept)
    trace = {
        "target_m": config.target_length_m,
        "tolerance_m": config.length_tol_m,
        "settings": asdict(config),
        "configured_gap_rel": args.gap,
        "solver": "PuLP / HiGHS",
        "warm_started": args.seed_route is not None,
        "time_limit_per_round_s": args.time_limit,
        "before": {"nodes": len(graph), "edges": graph.number_of_edges()},
        "after": {"nodes": len(pruned), "edges": pruned.number_of_edges()},
        "pruned_streets": street_paths(geometry, excluded),
        "rounds": [],
    }

    def trace_round(round_number, selected, stats):
        trace["rounds"].append(export_round(geometry, graph, start, round_number, selected, stats))
        write_json(args.output / "boston_trace.json", trace)

    seed = json.loads(args.seed_route.read_text()) if args.seed_route else None
    result = solve_loop(
        pruned, start, config, time_limit=args.time_limit, gap_rel=args.gap,
        prune=False, max_cut_rounds=args.max_rounds, length_penalty=None,
        initial_route=seed, round_callback=trace_round,
    )
    route = export_route(graph, geometry, result.route, start, config, result, args.dem)
    write_json(args.output / "boston.json", network | {"route": route, "solver": trace})


if __name__ == "__main__":
    main()
