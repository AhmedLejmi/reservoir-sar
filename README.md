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
counts by month and orbit direction, saves scene details to
`data/processed/shasta_scene_inventory.csv`, and plots a downsampled preview of
the latest scene in both vertical-transmit/vertical-receive and
vertical-transmit/horizontal-receive polarization. The boundary is overlaid in
cyan; the rectangular image preview may also include surrounding land. It then
retrieves and plots the Shasta gauge storage observations. The first run may
take a while because it queries the full scene history and loads one radar
scene. It also saves the radar preview and gauge chart to
`data/processed/shasta_radar_preview.png` and
`data/processed/shasta_gauge_storage.png`; these files are local outputs and
are ignored by Git.

Downloaded data, local credentials, and model weight files are excluded from Git.
