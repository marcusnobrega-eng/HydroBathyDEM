# HydroBathyDEM 0.4.0

River networks for HydroPol2D's 2D-1D river model, a D4 surface fill for coarse DEMs,
and correct upstream areas for rivers that enter a domain. Includes everything in
0.4.0-rc1 and 0.4.0-rc2 (editable meshes, faster hydraulic tables).

## New

- **D8 river network** (`--auto-rivers-d8`). River detection on a D8 network: each
  cell drains to the steepest of its eight neighbours (a cardinal neighbour wins a
  tie). Channel-bed and channel-surface conditioning use each link's real length for
  the minimum drop. Outputs are `D8_*` rasters in a `d8` folder;
  `D8_flow_direction.tif` uses ESRI codes. `hydrobathydem-export-geometry
  --connectivity d8` exports the D8 width and depth. External river networks stay D4.
- **Upstream areas for entering rivers** (`--entry-upstream-areas`, CSV with x, y,
  upstream_area_km2). The basin area outside the DEM is added at the entry cell and
  carried downstream before width and depth are computed, in D4 and D8.
- **D4 surface fill** (`hydrobathydem-export-geometry --fill-d4-surface`). Raises every
  closed D4 depression to its spill level, so each cell has a four-face path to an
  outlet. It only fills, never lowers. Outlets are the domain edge and, with
  `--fill-outlets rivers` or `--fill-outlets river-sinks`, the D8 river links or the
  river sinks. Writes `<DEM name>_D4_filled.tif`, `D4_surface_fill_raise_m.tif` and
  `reports/D4_surface_fill_summary.json`; the unfilled export stays.

## Fixed

- An entry downstream of another entry of the same river, or a river that leaves the
  domain and comes back, counted its upstream area twice. Each entry now adds only the
  area the DEM does not already route to it (India 1 km: the Gandak below its re-entry
  went from 73,300 km² to about 36,600 km²). The used-entries table records
  `arriving_km2` and `added_km2`.
- Mesh tests repair Voronoi cells before cutting them to the domain, so they pass with
  shapely 2.2 (GEOS 3.14).

## Unchanged

- D4 results: on a synthetic 1 km valley all 25 rasters and the river summaries match
  0.4.0-rc2 bit for bit.

## Validation

- All 180 tests pass locally.
- Ruff passes on `src/`.
- HydroPol2D Case Builder 0.2.0 passes its tests against this version.

## Not in this release

- D8 river hydraulic tables for the 1D river model (`feature/d8-river-tables-2026-11`),
  still in development.
