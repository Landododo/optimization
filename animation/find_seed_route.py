"""Search real street paths for a feasible simple loop to warm-start HiGHS."""

import argparse
import heapq
import itertools
import json
import math
from pathlib import Path
import random

import networkx as nx
from scipy.spatial import cKDTree

from build_animation_data import ANIMATION_DATA, ROOT, START_LONLAT, write_json
from route_opt.boston import insert_exact_node, load_graph
from route_opt.config import RouteConfig
from route_opt.line_graph import build_line_graph


def turn_aware_leg(graph, line_graph, source, target, blocked, used_streets, incoming):
    goal = (graph.nodes[target]["x"], graph.nodes[target]["y"])
    counter = itertools.count()
    parent, cost, queue = {}, {}, []

    def enqueue(edge, price, previous):
        u, v = edge
        if u in blocked or v in blocked or frozenset(edge) in used_streets:
            return
        if price < cost.get(edge, math.inf):
            cost[edge] = price
            parent[edge] = previous
            remaining = math.dist((graph.nodes[v]["x"], graph.nodes[v]["y"]), goal)
            heapq.heappush(queue, (price + remaining, next(counter), price, edge))

    if incoming is None:
        for edge in graph.out_edges(source):
            enqueue(edge, line_graph.nodes[edge]["cost"], None)
    else:
        for edge, data in line_graph[incoming].items():
            enqueue(edge, data["weight"], None)

    while queue:
        _, _, price, edge = heapq.heappop(queue)
        if price > cost[edge]:
            continue
        if edge[1] == target:
            path = []
            while edge is not None:
                path.append(edge[1])
                edge = parent[edge]
            path.append(source)
            return path[::-1]
        for next_edge, data in line_graph[edge].items():
            enqueue(next_edge, price + data["weight"], edge)
    raise nx.NetworkXNoPath


def connect_waypoints(graph, waypoints):
    route = [waypoints[0]]
    used = set(route)
    used_streets = set()
    for i, (source, target) in enumerate(zip(waypoints, waypoints[1:])):
        blocked = (used | set(waypoints[i + 2:])) - {source, target}

        def weight(u, v, data):
            if u in blocked or v in blocked or frozenset((u, v)) in used_streets:
                return None
            return data["length"] + data["ascent"] + 0.5 * data["descent"]

        try:
            _, path = nx.bidirectional_dijkstra(graph, source, target, weight=weight)
        except nx.NetworkXNoPath:
            return None
        if len(set(path)) != len(path):
            return None
        used.update(path[1:])
        used_streets.update(frozenset(edge) for edge in zip(path, path[1:]))
        route.extend(path[1:])
    return route


def route_length(graph, route):
    return sum(graph.edges[edge]["length"] for edge in zip(route, route[1:]))


def route_cost(graph, route, config):
    street = sum(config.street_cost(graph, *edge) for edge in zip(route, route[1:]))
    cycle = route[:-1]
    turns = sum(config.turn_cost(graph, u, v, w) for u, v, w in zip(
        cycle, cycle[1:] + cycle[:1], cycle[2:] + cycle[:2],
    ))
    return street + turns


def improve_distance(graph, route, target, tolerance, rng):
    original_length = route_length(graph, route)
    if abs(original_length - target) <= tolerance:
        return route
    indices = list(range(1, len(route) - 4))
    rng.shuffle(indices)
    best, error = route, abs(original_length - target)
    for left in indices[:150]:
        right = left + rng.randint(1, 3)
        u, v = route[left], route[right]
        replacing = route[left:right + 1]
        old_length = route_length(graph, replacing)
        blocked = set(route[:left]) | set(route[right + 1:])
        stale_edge = frozenset(replacing[:2])

        def weight(a, b, data):
            if a in blocked or b in blocked or frozenset((a, b)) == stale_edge:
                return None
            return data["length"]

        try:
            new_length, candidate = nx.bidirectional_dijkstra(graph, u, v, weight=weight)
        except nx.NetworkXNoPath:
            continue
        new_error = abs(original_length + new_length - old_length - target)
        if new_error < error:
            best, error = route[:left] + candidate + route[right + 1:], new_error
            if new_error <= tolerance:
                break
    return best


def search(graph, start, target, tolerance, report, attempts, random_seed):
    rng = random.Random(random_seed)
    nodes = [node for node, data in graph.nodes(data=True) if data["is_intersection"]]
    tree = cKDTree([(graph.nodes[node]["x"], graph.nodes[node]["y"]) for node in nodes])
    x0, y0 = (graph.nodes[start][axis] for axis in ("x", "y"))
    cfg = RouteConfig(turn_k=0.2)
    # The first anchor is north of the start. The remainder goes around the
    # marathon preset, ending in the South End before returning to Copley.
    offsets = [
        (300, 3200), (-4500, 4000), (-6150, 3100), (-6100, -1700),
        (-5700, -3900), (-2400, -4100), (1300, -3900),
        (2800, -2700), (3400, -400), (1300, -500),
    ]
    best_delta = best_cost = math.inf
    for index in range(attempts):
        scale = rng.uniform(0.78, 1.1)
        anchors = [
            (x0 + x * scale + rng.uniform(-1100, 1100),
             y0 + y * scale + rng.uniform(-900, 900))
            for x, y in offsets
        ]
        selected = [nodes[i] for i in tree.query(anchors)[1]]
        if start in selected or len(set(selected)) != len(selected):
            continue
        waypoints = [start, *selected, start]
        if index % 2:
            waypoints.reverse()
        route = connect_waypoints(graph, waypoints)
        if route is None:
            continue
        length = route_length(graph, route)
        delta = abs(length - target)
        if tolerance < delta < 1000:
            route = improve_distance(graph, route, target, tolerance, random.Random(index))
            length = route_length(graph, route)
            delta = abs(length - target)
        if delta < best_delta:
            best_delta = delta
            print(f"attempt {index}: {length:,.1f} m, {delta:,.1f} m from target", flush=True)
        if delta > tolerance:
            continue
        cost = route_cost(graph, route, cfg)
        if cost < best_cost:
            best_cost = cost
            report(route, length, cost)


def refine(graph, route, target, tolerance, report, attempts, random_seed):
    """Replace stretches with turn-aware paths while the whole route stays feasible."""
    rng = random.Random(random_seed)
    config = RouteConfig(turn_k=0.2)
    line = build_line_graph(graph, config)
    best_cost = route_cost(graph, route, config)
    for _ in range(attempts):
        left = rng.randrange(1, len(route) - 4)
        right = min(left + rng.randrange(2, 20), len(route) - 2)
        u, v = route[left], route[right]
        blocked = set(route[:left]) | set(route[right + 1:])
        incoming = (route[left - 1], u)
        used_streets = {
            frozenset(edge) for edge in zip(route[:left], route[1:left + 1])
        } | {
            frozenset(edge) for edge in zip(route[right:], route[right + 1:])
        }
        # The immediately preceding road is needed to score the entry turn.
        try:
            replacement = turn_aware_leg(graph, line, u, v, blocked, used_streets, incoming)
        except nx.NetworkXNoPath:
            continue
        if len(set(replacement)) != len(replacement):
            continue
        candidate = route[:left] + replacement + route[right + 1:]
        length = route_length(graph, candidate)
        if abs(length - target) > tolerance:
            continue
        score = route_cost(graph, candidate, config)
        if score < best_cost - 1e-5:
            route, best_cost = candidate, score
            report(route, length, score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=ROOT / "data/marathon_bike.pkl")
    parser.add_argument("--output", type=Path, default=ANIMATION_DATA / "marathon_seed.json")
    parser.add_argument("--attempts", type=int, default=500)
    parser.add_argument("--random-seed", type=int, default=611)
    parser.add_argument("--refine-route", type=Path)
    args = parser.parse_args()

    graph = load_graph(args.graph)
    start = insert_exact_node(graph, *START_LONLAT)

    def report(route, length, cost):
        write_json(args.output, route)
        print(f"feasible route: {length:,.1f} m, objective {cost:,.1f}", flush=True)

    if args.refine_route:
        route = json.loads(args.refine_route.read_text())
        refine(graph, route, 42195, 200, report, args.attempts, args.random_seed)
    else:
        search(graph, start, 42195, 200, report, args.attempts, args.random_seed)


if __name__ == "__main__":
    main()
