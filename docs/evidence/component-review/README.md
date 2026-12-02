# Disconnected Candidate Review

These high- and mid-storage QA composites compare the original disconnected-candidate overlay with the proximity-filtered overlay. Yellow marks Otsu components discarded by seed connectivity; the mask itself is unchanged.

The final diagnostic highlights components of at least 500 pixels (0.05 km2 at 10 m resolution) if any part lies within 100 m of retained water. Larger disconnected components remain available in `data/processed/shasta_otsu_components.csv`, including their eligible-overlap counts, so the visual filter does not erase review candidates.

## High Storage, 2019-04-28

Before proximity filtering:

![High-storage disconnected candidates before proximity filtering](high_before_proximity_filter.png)

After proximity filtering:

![High-storage disconnected candidates after proximity filtering](high_after_proximity_filter.png)

## Mid Storage, 2023-03-14

Before proximity filtering:

![Mid-storage disconnected candidates before proximity filtering](mid_before_proximity_filter.png)

After proximity filtering:

![Mid-storage disconnected candidates after proximity filtering](mid_after_proximity_filter.png)

## Candidate Assessment

The focused crops below show the pre-seed state, comparing VH backscatter, raw Otsu candidates, disconnected candidates, and the then-current overlay at recurring component locations.

![Recurring high-, mid-, and low-storage candidate components](candidate-detail-crops.png)

| Feature | High scene | Mid scene | Low scene | Assessment |
| --- | --- | --- | --- | --- |
| Large branching channel | Component 1694, 2.597 km2 | Component 2838, 1.800 km2 | Component 1393, 2.777 km2 | Sentinel-2 MNDWI is non-positive and SCL does not classify it as water; likely dark land or radar shadow, not a branch to connect. |
| Smaller recurring branch | Component 13051, 0.2457 km2 | Component 12992, 0.1704 km2 | Component 14476, 0.2121 km2 | Optical water pixels recur in the high/mid scenes, but a fixed seed at this branch is not reliable across the broader sample. It is not in the production seed list. |

The optical cross-check uses Sentinel-2 on 2019-04-28 (0.7% scene cloud) and 2023-03-15 (6.6% scene cloud). The high/mid SAR scenes share relative orbit 137. A candidate seed was moved about 45 m into the common optical-water pixels and tested separately; it was not promoted to production.

## Six-Scene Robustness

Six additional Sentinel-1 scenes were sampled on ascending relative orbit 137, spanning the 10th to 90th storage percentiles. The candidate seed was appended in memory for this experiment only. `comparison_seed_added_area_km2` is the area difference between masks with and without that seed.

| Storage quantile | SAR date | Seed status | Added area | Nearby Sentinel-2 check |
| --- | --- | --- | --- | --- |
| q10 | 2022-09-15 | Active | 0.2093 km2 | 2022-09-16: MNDWI positive 0%; SCL water 0% |
| q25 | 2020-10-01 | Dry | 0.0000 km2 | 2020-10-01: MNDWI positive 0%; SCL water 0% |
| q40 | 2020-08-02 | Active | 0.1434 km2 | 2020-08-02: MNDWI positive 0%; SCL water 0% |
| q60 | 2026-01-03 | Active | 0.1924 km2 | 2025-12-29: MNDWI positive 10.2%; SCL water 29.3% |
| q75 | 2024-07-18 | Active | 0.2508 km2 | 2024-07-17: MNDWI positive 63.1%; SCL water 67.6% |
| q90 | 2025-06-01 | Active | 0.2469 km2 | 2025-06-02: MNDWI positive 86.2%; SCL water 0% |

The seed is a **false activation** in the clear q10 and q40 optical checks: it adds a sizable SAR component where nearby Sentinel-2 indicates no water. q25 correctly remains dry; q75 has strong optical agreement; q60 and q90 are mixed. Thus this static seed does not hold up as a production rule, even though it recovers a plausible branch in the original high/mid dates.

The candidate-centered six-scene SAR comparison is below. The magenta cross marks the tested point.

![Candidate seed across six SAR scenes](branch-seed-candidate-six-scene-atlas.png)

Keep the original seven seeds in `config/reservoirs.yaml`. The candidate remains in `scripts/validate_branch_seed.py` as an experiment-only point; it is appended in memory and never changes production outputs. Detailed result tables are preserved in `branch-seed-robustness-summary.csv` and `branch-seed-optical-summary.csv`. MNDWI/SCL are corroborating products, not survey-grade shoreline truth.

## Exploratory Local-Support Benchmark

Rebuild `branch-specific-benchmark.csv` and its printed assessment using the
saved local masks and optical summary:

```powershell
python scripts/build_branch_benchmark.py
```

Reference labels require a clear Sentinel-2 check (at least 90% clear pixels in
the 150 m window) no more than two days from the radar date. Both optical
indicators at or below 1% label a sample `dry_supported`; both at or above 50%
label it `water_supported`; the rest are `ambiguous`. These are support labels,
not ground truth. This yields four decisive samples: q10/q25/q40 dry-supported,
q75 water-supported, and q60/q90 ambiguous.

The spatial-support feature is the shortest pixel-center distance from the
candidate's connected component to water retained by the original seven seeds.
A 40 m cutoff rejects an active candidate unless that component is within 40 m.
Distances were 841.7 m (q10), inactive (q25), 50.0 m (q40), 67.1 m (q60),
36.1 m (q75), and 67.1 m (q90). On the four decisive rows, the static seed
scored 0.50 accuracy, 0.33 precision and 1.00 recall; the 40 m rule scored
1.00 for all three (TP 1, FP 0, TN 3, FN 0). This is an exploratory fit to six
dates, including just one positive case, and is not evidence of generalization
or a production-ready threshold.

The large branching channel remains an optical negative control: the existing
high/mid Sentinel-2 checks show no water support. It is not included in the
six-date distance score because matching per-date component geometries and
labels have not been assembled for that feature.

## Independent Holdout

Run `python scripts/run_branch_holdout.py` to process 15 new storage-stratified
Sentinel-1 dates and three separately sampled positive-enrichment dates. The
script uses the original seven seeds plus the branch and fixed shadow-control
points in memory only. It writes one row per date and site to
`branch-holdout-benchmark.csv`, checkpoints after each date, and resumes completed
cases on rerun.

The 15 storage-stratified dates were selected without inspecting local site
labels. Four branch checks were decisive and all were dry-supported: the 40 m
rule had one false activation and three true negatives (specificity 0.75); the
other 11 branch checks were ambiguous. The three positive-enrichment dates were
selected separately from clear Sentinel-2 checks and all were water-supported.
The 40 m rule missed all three (sensitivity 0.00), while the static seed was
active on all three. Do not combine these groups into an unweighted accuracy
score because the positive cases were deliberately enriched.

For the shadow control, nine of the storage-stratified checks and all three
positive-enrichment checks were decisively dry-supported. The 40 m rule rejected
all 12; the static seed activated on six. The control point is the median
projected centroid of the previously reviewed large branching components.

The distance-only rule cannot satisfy both branch criteria: the clear-dry q10
component was 31.6 m from existing seed-connected water, while the three wet
components were 44.7–58.3 m away. Any distance cutoff that admits those wet
components also admits the closer dry false activation. Keep this rule
exploratory and keep the original seven seeds in production. Sentinel-2 labels
remain corroborating evidence, not survey-grade truth.