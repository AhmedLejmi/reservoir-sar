# Shasta Lake results

This file records the current, measured Shasta Lake MVP results.

## Validation status

The monthly Sentinel-1 baseline is not a pixel-level validated water classifier.
These results are preliminary.

| Metric | Result |
| --- | ---: |
| Monthly observations | 95 |
| Training / test observations | 57 / 38 |
| Out-of-time Spearman rho | 0.928 |
| Isotonic storage MAE | 317,488 acre-feet |
| Seasonal-climatology MAE | 801,362 acre-feet |
| Seasonal-climatology skill | 0.604 |
| Monthly change Spearman rho | 0.634 |

The test period is 2023-10-16 through 2026-11-18. The existing metrics artifact has
the exact bootstrap confidence intervals.

## Limitations

- Otsu masks have not been compared with manual pixel labels.
- Label templates remain unreviewed.
- Only Shasta Lake and ascending relative orbit 137 are complete.
- 10.5% of test area observations fall outside the training area range.
- Sentinel-1C stratification shows weaker skill, but platform, date, and season are confounded.
- The static dashboard is not an operational flood or storage warning system.
