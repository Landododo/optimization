# A smoother marathon

The film starts with the Boston street network and a real junction near Boylston Street. It animates directed streets becoming line-graph states and shows where the marathon MILP uses those turn costs. The second half explains Dijkstra pruning, branch-and-bound, and subtour cuts, replays a recorded 5 km Boston solve, and draws the full-distance course in running order against its terrain profile.

## Render the film

Use [Manim Community](https://docs.manim.community/en/stable/installation/conda.html) with Cairo and FFmpeg in a separate environment. The film was rendered with Manim 0.22.1 and uses system fonts, so LaTeX is optional.

Run from the repository root with the animation JSON exports in `animation/output/data/`.

```bash
manim render -qh --fps 30 --save_sections --progress_bar none \
  --media_dir animation/output/render \
  -o "$PWD/animation/output/marathon-optimization.mp4" \
  animation/marathon.py MarathonExplained
```

Use `-qm` and a different output path for drafts. To render one part independently, choose `BostonNetwork`, `TurnEncoding`, `MarathonModel`, or `BostonCourse` in place of `MarathonExplained`. `BostonCourse` includes both the 5 km replay and the marathon reveal. Source files live in `animation/`. The final MP4, course still, drafts, data exports, and Manim caches live in the Git-ignored `animation/output/`.

## Rebuild the inputs

Use the project's Python environment with PuLP 4, HiGHS, and the geography dependencies. These commands download the street network and raster, find a valid warm start, and feed the same solver used by the Boston CLI. OpenStreetMap and DEM service requests require network access.

```bash
python scripts/build_boston_graph.py --region marathon --network bike
python animation/find_seed_route.py --attempts 400
python animation/find_seed_route.py --attempts 1800 \
  --refine-route animation/output/data/marathon_seed.json \
  --output animation/output/data/marathon_seed_refined.json
python animation/find_seed_route.py --attempts 4000 --random-seed 8140 \
  --refine-route animation/output/data/marathon_seed_refined.json \
  --output animation/output/data/marathon_seed_final.json
python animation/build_animation_data.py \
  --time-limit 60 --max-rounds 20 --gap 0.60 \
  --seed-route animation/output/data/marathon_seed_final.json
python animation/build_animation_data.py \
  --target-km 5 --time-limit 10 --max-rounds 30 --gap 0.99 \
  --output animation/output/data/demo
```

Turn-aware searches on the directed line graph refine the warm start that is supplied to HiGHS. The marathon MILP then uses variables on the original street graph. The recorded run finished with a feasible 42.275 km course and a 48.9% relative gap between its objective and the solver's lower bound. Different street snapshots, warm starts, solver versions, or time limits can change the resulting routes and cut records. The 5 km replay uses its own run and geographic crop. The elevation plot samples the terrain raster along the route, while the ascent and descent totals come from the smoothed street costs used by the model.

Street data comes from the OpenStreetMap bike network via OSMnx. Elevation comes from the USGS 3DEP bare-earth DEM at a requested 10 m resolution. [OpenStreetMap attribution](https://www.openstreetmap.org/copyright) · [USGS 3DEP elevation service](https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer)
