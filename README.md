# Reservoir SAR

### Satellite radar reservoir monitoring, validated against public gauge data

[![CI](https://github.com/AhmedLejmi/reservoir-sar/actions/workflows/ci.yml/badge.svg)](https://github.com/AhmedLejmi/reservoir-sar/actions/workflows/ci.yml)
[![Publish dashboard](https://github.com/AhmedLejmi/reservoir-sar/actions/workflows/pages.yml/badge.svg)](https://github.com/AhmedLejmi/reservoir-sar/actions/workflows/pages.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)

> **Headline result:** Across 95 monthly Shasta Lake observations, Sentinel-1-derived
> water area reached an out-of-time Spearman correlation of **0.928** with gauge
> storage. The isotonic storage estimate achieved **317,488 acre-feet MAE**,
> compared with **801,362 acre-feet** for seasonal climatology.

<p align="center">
  <img src="docs/portfolio/shasta_demo.gif" alt="Animated preview of the Shasta Lake radar monitoring dashboard" width="900">
</p>

**Reservoir SAR** is an end-to-end geospatial data project combining Sentinel-1
Synthetic Aperture Radar (SAR), raster processing, time-series analysis, and
hydrological validation. It discovers scenes through STAC, estimates reservoir
water area, relates that area to California DWR gauge storage, and presents the
results in an interactive dashboard and browser-based talk deck.

**Study:** Shasta Lake, California · monthly data, January 2019–November 2026 ·
ascending relative orbit 137.

## Explore

| What | Where |
| --- | --- |
| Live interactive dashboard | [ahmedlejmi.github.io/reservoir-sar](https://ahmedlejmi.github.io/reservoir-sar/) |
| Live browser talk deck | [Presentation](https://ahmedlejmi.github.io/reservoir-sar/presentation.html) |
| Dashboard source | [`web/index.html`](web/index.html) |
| Talk deck source | [`web/presentation.html`](web/presentation.html) |
| Narrated demo (87 seconds) | [MP4](docs/portfolio/reservoir-sar-demo.mp4) |
| Results and confidence intervals | [RESULTS.md](RESULTS.md) |
| Demo narration | [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) |
| Resume-ready bullets | [docs/CV_PROJECT_BULLETS.md](docs/CV_PROJECT_BULLETS.md) |
| Method and failure analysis | [docs/DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md) |

### Run the dashboard locally

The repository includes a compact results snapshot and radar QA previews, so the
dashboard can be viewed without downloading the full satellite archive.

From PowerShell in the repository folder:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_dashboard.ps1
```

Open **http://127.0.0.1:8000**. Move the month slider to inspect each observation,
training/test partition, scene identifier, radar QA preview, water area, gauge
storage, and (for test dates) estimated storage. Press **Ctrl+C** in the terminal
to stop the server.

The project presentation is at **http://127.0.0.1:8000/presentation.html**.
Navigate with the arrow keys or on-screen controls; use **Print / PDF** to export
a slide deck.

### GitHub Pages

The dashboard and talk deck are live at
[https://ahmedlejmi.github.io/reservoir-sar/](https://ahmedlejmi.github.io/reservoir-sar/).
The **Publish dashboard** GitHub Actions workflow deploys updates from `main`.

## Validation results

The area-to-storage curve is fitted using the first **57** dates and evaluated
on the later **38** dates (October 2023–November 2026). The held-out test period
is chronological, not a random split.

| Test metric | Result |
| --- | ---: |
| Area vs. gauge storage, Spearman ρ | **0.928** (95% interval 0.797–0.959) |
| Isotonic storage MAE | **317,488 acre-feet** (95% interval 215,362–410,081) |
| Seasonal climatology MAE | 801,362 acre-feet (95% interval 655,156–940,969) |
| Skill vs. seasonal climatology | **0.604** (95% interval 0.411–0.760) |
| Monthly area/storage change correlation | 0.634 across 37 month-to-month pairs |

The static plots below are generated from the same validation artifacts.

<p align="center">
  <img src="docs/portfolio/shasta_dashboard_preview.png" alt="Responsive Shasta Lake dashboard preview" width="900">
</p>

<p align="center">
  <img src="docs/portfolio/shasta_time_series.png" alt="Radar water-area and gauge-storage time series with test-period shading" width="900">
</p>

<p align="center">
  <img src="docs/portfolio/shasta_area_storage.png" alt="Chronological training and test observations for area versus gauge storage" width="700">
</p>

## How it works

1. Search Microsoft Planetary Computer's STAC catalog for Sentinel-1 RTC scenes.
2. Read a bounded VH raster window and convert positive linear backscatter to dB.
3. Select candidate water with scene-level Otsu thresholding.
4. Retain connected water components seeded in Shasta Lake's verified arms.
5. Measure area on the projected radar grid and match scenes to CDEC storage.
6. Fit an isotonic (non-decreasing) area-to-storage curve on earlier dates.
7. Test on later observations and compare with a seasonal climatology baseline.
8. Serve the processed series through FastAPI and the static dashboard.

### From radar to water mask

<p align="center">
  <img src="docs/portfolio/shasta_mask_workflow.jpg" alt="Four stages of Shasta Lake water-mask processing: radar backscatter, Otsu candidates, seed-connected water, and the final mask overlay" width="1000">
</p>

<p align="center"><em>Example high-storage scene from 28 April 2019. The panels show VH backscatter, raw Otsu candidates, the multi-seed connected mask, and the retained-water overlay.</em></p>

**Technology:** Python 3.12, NumPy, pandas, Rasterio, SciPy, scikit-learn,
PySTAC, Planetary Computer, FastAPI, SVG/HTML/CSS, pytest, Ruff, GitHub Actions.

## Reproduce the analysis

### View the packaged dashboard

No geospatial packages or Conda activation are needed to view the bundled
snapshot; Python 3 is sufficient:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_dashboard.ps1
```

### Run the geospatial processing workflow

Use the **Miniforge Prompt** (or a terminal where `conda` is initialized):

```powershell
conda env create --prefix .\.conda-env --file environment.yml
conda activate .\.conda-env
python -m pip install -e ".[dev,pipeline]"
python scripts/create_shasta_aoi.py
python test.py
python scripts/run_shasta_temporal_validation.py
```

The scene search and raster processing require internet access. The temporal
runner checkpoints processed scenes and resumes completed work. Downloaded
rasters, masks, and intermediate tables are kept under the Git-ignored `data/`
directory.

After a new validation run, regenerate the dashboard snapshot and visual
presentation assets:

```powershell
python scripts/build_dashboard.py
python scripts/generate_portfolio_assets.py
python scripts/build_pages_assets.py
```

### Run the API

With the Conda environment installed:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_api.ps1
```

Open **http://127.0.0.1:8080/docs**. Endpoints include `/health`, `/reservoirs`,
`/reservoirs/shasta/timeseries`, and `/reservoirs/shasta/validation`.
The health and reservoir-catalog routes are immediately available; time-series
and validation routes require the processed outputs created by the geospatial
workflow above.

### Tests and quality

```powershell
.\.conda-env\python.exe -m pytest -q
.\.conda-env\python.exe -m ruff check src scripts tests test.py
.\.conda-env\python.exe -m ruff format --check src scripts tests test.py
```

GitHub Actions runs CI on Python 3.12 for pushes and pull requests.

## Scope and scientific interpretation

This is a research monitoring prototype and a complete Shasta-focused case
study—not a public operational forecasting service. It currently covers one
reservoir and one completed relative orbit. Radar shadow, wind, snow/ice,
threshold variation, and platform changes can affect the mapped area. Sentinel-1C
test skill is weaker than Sentinel-1A in this sample, though platform, date, and
season are confounded. About 10.5% of test area measurements lie outside the
curve-fit range, where isotonic predictions clip.

The results support a measurable relationship for Shasta and demonstrate the
full processing and evaluation path. More reservoirs, orbit geometries, and
reviewed in-domain labels are the next steps toward broader generalization.

## Data sources and attribution

- Sentinel-1 RTC: [Microsoft Planetary Computer dataset](https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc)
- Scene catalog: [Planetary Computer STAC API](https://planetarycomputer.microsoft.com/api/stac/v1)
- Gauge observations: [California DWR CDEC](https://cdec.water.ca.gov/)
- Processing boundary source: [USGS National Hydrography Dataset](https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer)
- Exploratory segmentation research: [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11)

Review the providers' current terms and attribution requirements before
redistributing derived datasets.

## Documentation

- [Full results](RESULTS.md)
- [Model card](docs/MODEL_CARD.md)
- [Data card](docs/DATA_CARD.md)
- [Labeling guideline](docs/labeling_guideline.md)
- [Development log and failure analysis](docs/DEVELOPMENT_LOG.md)
- [90-second demo script](docs/DEMO_SCRIPT.md)
- [CV/ATS project bullets](docs/CV_PROJECT_BULLETS.md)

## ATS / skills index

Remote sensing · geospatial data engineering · Synthetic Aperture Radar (SAR) ·
Sentinel-1 · STAC API · raster processing · Rasterio · time-series analysis ·
hydrology · water-area estimation · isotonic regression · out-of-time validation ·
moving-block bootstrap · FastAPI · REST API · responsive dashboard · automated
testing · CI/CD · GitHub Actions.
