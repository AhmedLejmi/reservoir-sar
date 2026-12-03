# reservoir-sar
An end-to-end pipeline for monitoring reservoir surface area and estimating storage from Sentinel-1 radar imagery, validated against gauge data and presented on an interactive map.

> **Status:** Shasta exploratory Otsu baseline is implemented; masks and storage estimates are not yet validated.

## Development setup

Create the project Conda environment in `.conda-env`, then activate it and install
the project in editable mode:

```powershell
conda env create --prefix .\.conda-env --file environment.yml
conda activate .\.conda-env
python -m pip install -e ".[dev]"
```

For Python-only lint and test checks on Windows without Conda (does not install the geospatial stack):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Run the local checks:

```powershell
ruff check .
ruff format --check src scripts tests test.py
python -m pytest
```

## Shasta pilot area

The Shasta station and boundary source are recorded in `config/reservoirs.yaml`.
Generate the buffered area-of-interest GeoJSON with the project environment active:

```powershell
python scripts/create_shasta_aoi.py
```

The script downloads named waterbody polygons from the United States Geological
Survey National Hydrography Dataset, dissolves them in Universal Transverse
Mercator zone 10 North, buffers the outline by 1,500 metres, and writes
`config/aoi/shasta.geojson`. Inspect the generated boundary on a map before using
it for measurements; it is an initial processing boundary, not a surveyed
maximum-water shoreline.

## Shasta data-access smoke test

After generating the boundary and activating the project environment, run:

```powershell
python test.py
```

The script searches the Microsoft Planetary Computer for Sentinel-1 radar scenes
intersecting the Shasta boundary from 2019 to the current date. It prints scene
counts by month and orbit direction (including relative orbit), saves scene
details to `data/processed/shasta_scene_inventory.csv`, and plots a downsampled
preview of the latest scene. It retrieves and plots the Shasta gauge storage
observations, then selects scenes closest to the low, median, and high gauge
storage quantiles. For those three scenes it reads VH in bounded windows,
computes an Otsu water threshold, clips the binary mask to the AOI, and retains
the union of 8-connected components containing the Shasta arm seeds in
`config/reservoirs.yaml` (individual dry seeds are ignored for that scene). It
measures area from the raster pixel transform and records pre-filter and retained
pixel counts, active seeds, valid-data fraction, and orbit metadata. These are
exploratory baseline masks, not a trained classifier or
validated storage estimates; visually inspect their QA previews before relying
on the areas. The first run may take a while because it queries the full scene
history and reads three full-resolution raster windows. It saves the latest
radar preview and gauge chart to
`data/processed/shasta_radar_preview.png` and
`data/processed/shasta_gauge_storage.png`, the metrics to
`data/processed/shasta_otsu_baseline.csv`, georeferenced masks under
`data/processed/shasta_otsu_masks/`, per-component retained/removed diagnostics
to `data/processed/shasta_otsu_components.csv`, and manual-review composites
alongside those masks. The QA composites highlight raw candidates discarded by
seed connectivity in yellow when the component is at least 500 pixels (0.05
km2 at 10 m resolution) and comes within 100 m of retained water. The CSV keeps
disconnected components down to 100 pixels as review candidates, including
those outside the highlight distance. The highlighting filters do not change
the mask. Local data outputs are ignored by Git.

## Branch-seed robustness experiment

Run the optional six-scene check from the project root with the Conda environment
active:

```powershell
python scripts/validate_branch_seed.py
```

It samples ascending relative-orbit 137 scenes across six gauge-storage
quantiles and compares the seed-connected mask with a counterfactual mask that
omits the candidate branch seed. The candidate coordinate is appended in
memory by the experiment script; it is not part of the production seed list in
`config/reservoirs.yaml`. Results and QA masks are written under
`data/processed/`. The current sample found false activations at low and
mid-low storage, so this candidate is not suitable as a static production seed.

Rebuild the branch-specific reference table and evaluate the exploratory local
spatial-support rule with:

```powershell
python scripts/build_branch_benchmark.py
```

The benchmark records Sentinel-2 support labels, candidate-component area, and
distance to water retained by the original seven seeds. Its 40 m rule is
exploratory: six dates are a small sample, and MNDWI/SCL are supporting evidence,
not ground truth. The script uses local robustness masks and does not change
production configuration.

Run the independent branch and shadow-control holdout with:

```powershell
python scripts/run_branch_holdout.py
```

It writes per-site results to
`docs/evidence/component-review/branch-holdout-benchmark.csv`. The frozen 40 m
rule rejected 3 of 4 decisive dry branch cases but missed all 3 separately
selected water-supported cases. It rejected all 12 decisive dry shadow-control
cases. The positive-enrichment cases are reported separately because they were
selected using optical support; the distance-only rule is not suitable for
production. The original seven production seeds are unchanged.

## Prepare labeling chips

Build the Shasta development chip set with:

```powershell
python scripts/prepare_labeling_chips.py
```

This prepares 54 co-registered 256 x 256 chips from 18 scenes, centered on the
candidate branch, shadow control, and a known-water seed. The manifest and
rasters are written under Git-ignored `data/labeling/`. Manual labels start at
255 (unreviewed); Sentinel-2 weak-label suggestions and existing seeded masks
are provided for review, not as ground truth. Follow
[`docs/labeling_guideline.md`](docs/labeling_guideline.md) and keep all chips
from a scene in the same dataset split.

## Weak-label classifier experiment

Run the exploratory scene-grouped Random Forest baseline with:

```powershell
python scripts/train_weak_label_baseline.py
```

The model uses VV/VH dB and their difference, trains on 12 scene groups, and
reserves six whole scene groups for development validation. Its target is the
unreviewed Sentinel-2 weak-label suggestion, not manual truth. The model and
metrics are written under Git-ignored `data/models/` and `data/processed/`.
Current weak-label IoU is 0.445 at the branch and 0.558 at the shadow control;
this does not establish water accuracy and is not a production model.

## Preliminary gauge validation

Run the monthly Otsu-area experiment and chronological storage evaluation with:

```powershell
python scripts/run_shasta_temporal_validation.py
```

The runner selects one gauge-matched scene per month on ascending relative orbit
137, resumes completed masks, and fits an isotonic area-to-storage curve on the
first 60% of dates. The remaining dates are compared with a monthly seasonal
climatology. Outputs are written under Git-ignored `data/processed/`.

The current 2019-2026 run contains 95 monthly scenes. On the later 38-date test
period, observed area and gauge storage have Spearman rho 0.928; isotonic storage
MAE is about 317,488 acre-feet versus 801,362 acre-feet for the seasonal baseline
(skill 0.604). Correlation of monthly area and storage changes is 0.634. Treat
these as preliminary Shasta results: the Otsu masks are not manually validated,
10.5% of test areas fall outside the training area range, and this is not
segmentation accuracy or multi-reservoir validation.

Downloaded data, local credentials, and model weight files are excluded from Git.
