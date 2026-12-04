# Resume-ready project bullets

Use only the bullets that fit the target role. Keep the project name and links
consistent with the public repository.

## Geospatial / remote sensing

- Built a Python geospatial pipeline that queried Sentinel-1 RTC scenes through
  STAC, generated monthly reservoir water-area estimates, and joined them with
  California CDEC gauge storage for Shasta Lake.
- Evaluated 95 monthly observations with a chronological 57/38 fit/test split;
  the later-period area–storage Spearman correlation was 0.928, with 317,488
  acre-feet storage MAE versus 801,362 acre-feet for seasonal climatology.
- Implemented raster-window processing, radar backscatter conversion, Otsu
  thresholding, connected-component filtering, projected-area measurement, and
  moving-block bootstrap uncertainty analysis.

## Data engineering / software

- Packaged a reproducible data workflow with resumable scene processing,
  checkpointed outputs, explicit error logs, a FastAPI service, and a responsive
  static dashboard.
- Added automated Python tests, Ruff lint/format checks, GitHub Actions CI,
  model/data documentation, and an interactive browser-based project deck.

## ATS keywords

Python · geospatial data · remote sensing · Synthetic Aperture Radar (SAR) ·
Sentinel-1 · STAC · raster processing · Rasterio · NumPy · pandas · time-series
analysis · hydrology · isotonic regression · validation · bootstrap confidence
intervals · FastAPI · REST API · GitHub Actions · CI

Replace this local file path with the public repository and deployed dashboard
URLs once GitHub Pages has been enabled and the site is live.
