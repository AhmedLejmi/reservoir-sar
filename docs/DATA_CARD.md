# Data card

## Sources

- Microsoft Planetary Computer Sentinel-1 RTC scenes.
- California Department of Water Resources CDEC station SHA.
- USGS National Hydrography Dataset Shasta Lake geometry.
- Sentinel-2-derived weak-label suggestions prepared locally for chip review.

## Local data policy

Downloaded radar rasters, gauge exports, labels, masks, models, and credentials
remain untracked under `data/` and must not be committed.

## Units and identifiers

- Storage: acre-feet.
- Area: square kilometres.
- Scene time: UTC.
- Reservoir identifier: `shasta`.
- Satellite orbit: ascending relative orbit 137 for the complete series.

## Quality caveats

Scene inventory counts are not complete-area QC counts. Gauge duplicates are
averaged by date. Mask `qc_flag=pass` currently means at least 95% valid data
inside the AOI, not correct water classification.
