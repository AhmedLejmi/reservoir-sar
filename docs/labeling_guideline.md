# Shasta Chip Labeling Guideline

## Purpose and status

The chip exporter prepares 54 development chips from 18 Sentinel-1 dates, centered on the candidate branch, the shadow-like control, and a known-water seed. The chips are annotation-ready, not labeled data. Every manual label currently contains only 255 (`unreviewed`).

Use the Sentinel-2 reference chip as corroborating visual evidence. It may be up to two days from the radar date and contains 10 m/20 m source bands resampled onto the Sentinel-1 grid. MNDWI, SCL, the weak-label suggestion, and the current Otsu/seed mask are not ground truth. Never copy their class pixels into the manual label without visual review.

## Label values

- `1`: high-confidence open reservoir water.
- `0`: high-confidence land.
- `255`: uncertain, mixed shoreline, cloud/shadow contamination, missing data, or not yet reviewed.

The manual label raster is one-band `uint8`, 256 x 256 pixels, on the same transform and CRS as the radar chip. Label file names end in `__label.tif`. Preserve 255 wherever the evidence does not support a confident decision.

## Review procedure

1. Open a chip's preview to locate the scene and compare VV dB, VH dB, Sentinel-2 RGB, MNDWI, and the weak suggestion.
2. Open the radar and optical GeoTIFFs together in QGIS, using their embedded CRS/transforms. The radar and optical-reference chips are aligned to the same 10 m grid.
3. Label only pixels whose class is supported by the optical image and surrounding spatial context. Zoom out enough to distinguish reservoir shoreline from river channels, irrigation, ponds, and terrain.
4. Leave mixed shoreline pixels as 255 rather than forcing a class. A nominal pixel-center choice is not a substitute for clear evidence.
5. Label dark radar land as land when the optical context supports land; darkness by itself is not water. Likewise, vegetation over water, wet soil, and shadowed terrain should remain uncertain if the surface class cannot be resolved.
6. Mark optical cloud, cloud shadow, invalid reflectance, SAR nodata, and obscured or ambiguous pixels as 255.
7. Save the reviewed raster in place and change that manifest row's `label_status` from `unreviewed` to `reviewed`. Do not edit the weak-label suggestion or seeded-mask review layers as manual truth.

## Dataset splitting

All 18 source scenes in `data/labeling/chip_manifest.csv` are development data. Keep every chip from a Sentinel-1 scene in the same partition; never randomly split overlapping chips from one scene across train and validation. Because all chips come from Shasta and some locations repeat across dates, these chips do not constitute an independent reservoir or final test set. Acquire separate dates for a frozen temporal evaluation, and do not tune against that final set.

## Rebuild

From the repository root with the Conda environment active:

```powershell
python scripts/prepare_labeling_chips.py
```

The exporter resumes complete chip bundles and checkpoints the manifest after each chip. The raw chips and manifest live under Git-ignored `data/labeling/`; this guide and the workflow are tracked in the repository.
