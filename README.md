# reservoir-sar
An end-to-end pipeline for monitoring reservoir surface area and estimating storage from Sentinel-1 radar imagery, validated against gauge data and presented on an interactive map.

> **Status:** Initial project setup. The processing pipeline is not implemented yet.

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

Downloaded data, local credentials, and model weight files are excluded from Git.
