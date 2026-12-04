# Model card: Shasta exploratory water-area baseline

## Intended use

Preliminary research on whether monthly Sentinel-1 radar area estimates correlate
with Shasta Lake gauge storage. This is not an operational water-classifier.

## Method

Scene-wide VH Otsu thresholding, clipping to the configured AOI, and retaining
eight-connected components containing the seven production arm seeds.

## Data

- Sentinel-1 RTC imagery from Microsoft Planetary Computer.
- CDEC station SHA daily reservoir storage.
- Ascending relative orbit 137.
- 2019–2026 monthly scenes.

## Current evaluation

Out-of-time chronological storage validation: Spearman rho 0.928 and isotonic
storage MAE 317,488 acre-feet, with seasonal-climatology skill 0.604.

## Known failures

Wind, shadow, snow/ice, threshold drift, orbit/platform changes, disconnected
shorelines, false positives, and extrapolation outside the fitted area range.

## Excluded methods

The candidate branch seed and the 40 m local-distance rule were not promoted
after independent holdout showed false acceptance and missed optical-supported
water cases.
