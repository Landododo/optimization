# Marathon Route Optimization

This project utilizes mixed-integer linear programming (MILP) and graph-search for generating closed-loop running and marathon routes from any starting coordinate. Using OpenStreetMap (OSM) street networks and USGS 3DEP Digital Elevation Models (DEM), the solver finds simple loops of a target distance (e.g., $42.195\text{ km}$ for a marathon) and scores them by distance, cumulative climb, and sharp turns by default.

---

## Problem Formulation & Features

* **Line-Graph & Turn Modeling:** Directed street segments are modeled with exact road-tangent entry and exit bearings. Curving streets with sharp interior bends ($> 30^\circ$) are automatically split into sub-segments so mid-street hairpins are penalized alongside intersection turns.
* **Elevation Profiling.** Street geometries are densified every $25\text{ m}$ and sampled against high-resolution DEM rasters with moving-average smoothing to measure cumulative climb and descent within each segment. The default objective adds 0.5 points per meter of climb and zero points per meter of descent.
* **Degree-Based Turn Penalties:** Turns below a configurable angle threshold (default $30^\circ$) incur zero penalty; sharper turns incur either a convex power penalty $k(\theta - \theta_0)^2$ or a step penalty (based on turn_convex value).
* **Exact Route Constraints:**
  * Closed loop starting and ending at the same chosen coordinate.
  * Target distance enforcement via either a hard window (`--length-penalty 0`) or a soft deviation penalty.
  * Simple path enforcement: each physical intersection and undirected street segment is traversed at most once.
  * Lazy subtour elimination cuts to guarantee a single connected loop.

---

## Repository Structure

```text
├── scripts/
│   ├── build_boston_graph.py   # Download OSM + DEM data, split sharp bends, cache graph (.pkl)
│   ├── solve_boston_loop.py    # Run the MILP solver and export route map + elevation profile
│   ├── demo_loop.py            # Fast MILP demo on a synthetic 6x6 Gaussian hill grid
│   └── quick_walk.py           # Fast midpoint shortest-path heuristic baseline (no MILP)
├── src/route_opt/
│   ├── boston.py               # OSMnx downloader (with retry/cache), bend splitter, DEM sampler
│   ├── config.py               # Tunable weights (alpha, beta, gamma, turn threshold/convexity)
│   ├── costs.py                # Compass bearings, turn angles, elevation & turn cost functions
│   ├── line_graph.py           # Directed line-graph builder and point-to-point baseline
│   ├── solve_milp.py           # PuLP + HiGHS MILP formulation with lazy subtour elimination
│   ├── evaluate.py             # Independent route verification & statistics
│   ├── toy.py                  # Synthetic grid generators for unit tests
│   └── viz.py                  # Matplotlib map + elevation profile plotter
├── tests/                      # Pytest suite
├── animation/                  # Manim source, render instructions, and local animation output
├── data/                       # Cached DEMs (.tif), raw OSM (.graphml), and solver graphs (.pkl)
└── output/                     # Generated route PNG visualizations
```

---

## Setup & Installation

1. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies and the package in editable mode:**
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

3. **Verify your installation with the test suite and synthetic grid demo:**
   ```bash
   pytest
   python scripts/demo_loop.py
   ```
   This solves a $2\text{ km}$ loop around a synthetic hill and saves `output/loop_route.png`.

---

## Step 1: Build & Cache the Street + Elevation Graph

Before solving a route, build the processed graph for your target region. `build_boston_graph.py` downloads the street network from OpenStreetMap, fetches a $10\text{ m}$ USGS 3DEP DEM (or reads a local GeoTIFF), splits sharp mid-street bends, computes segment climbs/descents, and caches the result in `data/`.

### Available Region Presets
* `small`: Compact Back Bay / Esplanade test box
* `esplanade`: Charles River Esplanade & surrounding neighborhoods (good for $3\text{–}10\text{ km}$ runs)
* `wide`: Central Boston
* `marathon`: Greater Boston bounding box ($\approx 12\text{ km} \times 9\text{ km}$, sized for full $42.195\text{ km}$ non-repeating loops)

### Build Commands

**Recommended for full marathons (`bike` network includes roads + paved paths like the Esplanade while keeping graph size tractable):**
```bash
python scripts/build_boston_graph.py --region marathon --network bike
```

**For smaller neighborhood runs (`walk` network includes footpaths and crosswalks):**
```bash
python scripts/build_boston_graph.py --region esplanade --network walk
```

**Using a manually downloaded DEM GeoTIFF:**
If you download an elevation raster directly from the [USGS National Map Downloader](https://apps.nationalmap.gov/downloader/#/elevation), pass `--dem`:
```bash
python scripts/build_boston_graph.py --region marathon --network bike --dem data/boston_dem.tif
```

> **Note on Caching & Overpass Rate Limits:** The builder automatically retries transient `502 Bad Gateway` / `504` Overpass API errors with exponential backoff and saves the raw OSM download to `data/raw_<region>_<network>.graphml`. Re-running the script with different `--segment-m` settings will reuse the local `.graphml` without hitting Overpass again.

### Street width metadata

Processed directed edges store `width_m` and `width_source`. The builder prefers an explicit carriageway width, then the mapped way width, then an OSM mapper's tagged estimate. Missing, conflicting, and ambiguous merged-way widths stay unknown. Read either attribute with `.get()` to support older pickles. Widths describe mapped roads or paths. The solver continues to rank routes using length, elevation, and turn costs. [OSM carriageway width](https://wiki.openstreetmap.org/wiki/Key:width:carriageway) · [OSM way width](https://wiki.openstreetmap.org/wiki/Key:width) · [OSM estimated width](https://wiki.openstreetmap.org/wiki/Key:est_width)

With a local DEM, build an alternate graph and keep your existing caches available. A new raw-cache path imports all three OSM width tags, using the local Overpass response cache when available. An existing GraphML supplies the tags it already contains.

```bash
python scripts/build_boston_graph.py --region marathon --network bike \
  --dem data/marathon_dem.tif --raw-cache data/raw_marathon_bike_width.graphml \
  --output data/marathon_bike_width.pkl
```

```python
from route_opt.boston import load_graph

graph = load_graph("data/marathon_bike_width.pkl")
known = [edge for _, _, edge in graph.edges(data=True) if edge.get("width_m") is not None]
print(f"{len(known):,} of {graph.number_of_edges():,} directed segments have a mapped width")
if known:
    print(known[0]["width_m"], known[0]["width_source"])
```

### Optional minimum street width

Set `--min-width-m` when building a graph to remove directed street segments with a mapped width below that threshold. The default keeps streets whose width is unknown. Add `--drop-unknown-width` to require a mapped width. You can use that flag with or without a minimum. After width filtering, the builder keeps the largest strongly connected component so the solver snaps the start to the remaining network. Sparse width tags can leave the strict graph with too few connected streets for a loop.

The following example uses 8 m to illustrate the filter. Use a separate `--output` path so the existing cache stays available.

```bash
python scripts/build_boston_graph.py --region marathon --network bike \
  --dem data/marathon_dem.tif --raw-cache data/raw_marathon_bike_width.graphml \
  --min-width-m 8 --output data/marathon_bike_min_width_8m.pkl

python -u scripts/solve_boston_loop.py \
  --graph data/marathon_bike_min_width_8m.pkl --km 5
```

For a strict comparison, add `--drop-unknown-width` to the build command and use a different filename. If you omit `--output`, the builder adds a suffix for each active filter, such as `_min_width_8m` or `_known_only`. The solver takes the selected cache as input. Its length, elevation, and turn objective applies to the streets still available in that graph.

---

## Step 2: Solve for an Optimal Route & Generate Visuals

Run `solve_boston_loop.py` with Python's unbuffered flag (`-u`) so you get real-time timestamped logs, live HiGHS branch-and-bound output, and 15-second heartbeat updates during lazy subtour-cut rounds.

### 1. Quick Smoke Test ($5\text{ km}$ Loop)
```bash
python -u scripts/solve_boston_loop.py \
  --region marathon \
  --network bike \
  --km 5 \
  --length-penalty 0 \
  --time-limit 0
```

### 2. Full Marathon ($42.195\text{ km}$ Loop)
```bash
python -u scripts/solve_boston_loop.py \
  --region marathon \
  --network bike \
  --km 42.195 \
  --start-lon -71.0775 \
  --start-lat 42.3536 \
  --length-penalty 0 \
  --time-limit 0
```

### CLI Options for `solve_boston_loop.py`

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--region` | `marathon` | Region used to find `data/<region>_<network>.pkl` when no graph path is passed |
| `--network` | `walk` | Network used to find `data/<region>_<network>.pkl` when no graph path is passed |
| `--graph` | Region/network cache | Processed graph pickle to load. Relative paths are evaluated from the working directory. |
| `--km` | `42.195` | Target loop distance in kilometers |
| `--start-lon` | `-71.07847` | Starting longitude projected onto the nearest street |
| `--start-lat` | `42.34962` | Starting latitude projected onto the nearest street |
| `--length-penalty` | `0.0` | A positive value sets the cost per meter off target. Zero enforces a hard distance window. |
| `--time-limit` | `7200` | Solver time limit per cut round in seconds. Zero removes the time limit. |
| `--quiet` | `False` | Suppress live HiGHS solver table output (keeps timestamped stage logs) |

---

## Step 3: Fast Heuristic Baseline (Optional)

If you want an instant route preview without running the MILP solver, `quick_walk.py` samples candidate midpoints at roughly half the target distance and stitches together two edge-disjoint shortest paths:

```bash
python scripts/quick_walk.py --region esplanade --network walk --km 5.0
```

---

## Generated Outputs

Each run prints summary metrics to the terminal and saves a two-panel figure in `output/`:

* **`output/<region>_loop.png`** (from `solve_boston_loop.py` with the region/network cache)
* **`output/by_graph/<graph-stem>_loop.png`** (from `solve_boston_loop.py --graph PATH`)
* **`output/<region>_quick_<km>km.png`** (from `quick_walk.py`)
* **`output/loop_route.png`** (from `demo_loop.py`)

**What is shown in the generated PNG:**
1. **Left Panel (Route Map):** The background street network in light gray overlaid with the optimal closed loop colored by elevation (`viridis`), directional arrows showing travel direction along every segment, and a red star marking the start/finish line.
2. **Right Panel (Elevation Profile):** Cumulative distance ($\text{km}$) plotted against elevation ($\text{m}$) along the entire route.

The Manim film covers the Boston street graph, turn costs, the optimization model, and the resulting course. See the [animation guide](animation/README.md) for render commands and output locations.

---

## Tuning Cost Weights (`src/route_opt/config.py`)

Edit `RouteConfig` in `src/route_opt/config.py` (or inside `scripts/solve_boston_loop.py`) to experiment with different runner trade-offs:

* `alpha` defaults to `0.5` points per meter of uphill climb.
* `beta` defaults to `0.0` points per meter of downhill descent.
* `gamma` (default `1.0`): Base cost per meter of distance traveled.
* `turn_threshold_deg` (default `30.0`): Minimum deflection angle (in degrees) before a turn is penalized.
* `turn_k` (default `0.2`): Multiplier controlling how aggressively sharp turns are avoided relative to hill climbs.
* `turn_convex` (default `True`): `True` applies $k(\theta - \theta_0)^2$; `False` applies a flat step penalty $k$.

# optimization
steps:
download file from https://apps.nationalmap.gov/downloader/#/elevation
    curl the file directly to download once you get download link (like curl -L -o data/boston_dem.tif "LINK")

python scripts/build_boston_graph.py --dem PATH_TO_ELEVATION.tif
python scripts/solve_boston_loop.py --km 3

# future improvements
In the future, we could improve upon these heuristic penalties, including some sort of convex penalty for elevation as well,
with different penalties for 'alpha' and 'beta' (uphill vs downhill). Also, further fine-tuning on what the turn penalties should be a route of further improvements. Finally, we also want better visualization to visualize amount of turns and how our model optimized.
