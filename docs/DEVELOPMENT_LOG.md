# Development Problem Log

**Project:** Reservoir monitoring from Sentinel-1 radar, starting with Shasta Lake
**Updated:** 2026-12-03
**Purpose:** Record observed problems, their causes, fixes, verification, and issues to watch next. Generated data remain under ignored `data/`; selected diagnostic images are copied into `docs/evidence/` so the explanations remain reviewable in Git.

## Observed Issues and Resolutions

### 1. Commands run from the wrong directory

- **Symptom:** Conda could not find `environment.yml`, and scripts/config paths were missing.
- **Cause:** Commands were run from the parent projects folder rather than the `reservoir-sar` repository root.
- **Resolution:** Change directory to the repository root before running project commands.
- **Verification:** `environment.yml`, `config/`, and `scripts/` were found and the Shasta AOI-generation script completed.

### 2. `.venv` and `.conda-env` were confused

- **Symptom:** Running the scene-preparation script raised `ModuleNotFoundError: matplotlib` even though Matplotlib was declared for the project environment.
- **Cause:** The active VS Code terminal was using `.venv`, while the geospatial dependencies were installed in the Miniforge-created `.conda-env`.
- **Resolution:** Run geospatial scripts with `& .\\.conda-env\\python.exe ...`; install the project editable in that environment with `python -m pip install -e .`. Use `.venv` for lightweight development tools only when its dependencies are installed.
- **Verification:** The explicit Conda interpreter completed the STAC scene search and CDEC gauge query.

### 3. Shasta AOI contains land and apparent holes

- **Symptom:** The generated outline included a broad land buffer and a small unfilled island-like area.
- **Cause:** The AOI is a 1,500 m buffer around dissolved USGS waterbody geometry. Buffering expands the outside boundary but does not guarantee that interior holes are filled.
- **Resolution:** Treat this GeoJSON as a scene-search and processing AOI, not as the exact reservoir shoreline. Inspect its coverage before area analysis.
- **Status:** Expected geometry, not an AOI-generation failure. The buffer also means scene-wide thresholding sees surrounding land.

### 4. Matplotlib windows were blank and PNGs were missing

- **Symptom:** Matplotlib selected `QtAgg` and opened a blank window; the script returned without useful plots.
- **Diagnosis:** A minimal Agg probe exited with code 1 during `figure.canvas.draw()` without a Python traceback. Downgrading Matplotlib from 3.11.2 to 3.10.9 did not fix it; ordinary file writes and Pillow PNG saves worked.
- **Resolution:** Replace Matplotlib rendering in `scripts/test.py` with Pillow-generated PNGs and declare Pillow in `environment.yml`. Restore Matplotlib to its original version.
- **Verification:** `scripts/test.py` printed save confirmations and produced visible radar and gauge images in `data/processed/`.

### 5. GDAL data warning

- **Symptom:** Raster commands print `Cannot find gdalvrt.xsd (GDAL_DATA is not defined)`.
- **Cause:** GDAL's auxiliary data path is not defined in the local environment.
- **Resolution/status:** Non-fatal for the tested STAC, raster-read, mask-write, and PNG workflows. Revisit if a GDAL operation that depends on support data fails.

### 6. Rasterio window calculation and slow remote block reads

- **Symptom:** `source.window(...)` terminated while calculating the AOI window; an initial 512-pixel loop then made no visible progress because it triggered many remote COG range reads.
- **Resolution:** Compute the pixel window with the inverse affine transform, matching the already-working preview code. Read the measured 4,152 x 2,836 AOI window in one request (about 45 MiB of raw float32 VH data) instead of issuing repeated block requests.
- **Verification:** The full-window VH read completed, and all three baseline scenes subsequently produced masks and QA composites.

### 7. Otsu helper rejected NumPy histograms

- **Symptom:** The first raster run failed at `if not histogram` with `ValueError: The truth value of an array with more than one element is ambiguous`.
- **Cause:** `numpy.histogram` returns an array, whose truth value is undefined for multiple elements.
- **Resolution:** Check `len(histogram) == 0` instead and add a NumPy-array regression test.
- **Verification:** The Otsu tests and end-to-end three-scene run passed.

### 8. Raw Otsu masks included false positives

- **Symptom:** Raw areas were 159.7 km² (low storage), 125.0 km² (mid), and 135.6 km² (high), with obvious classified patches outside the lake. The values were non-monotonic.
- **Cause:** Otsu chooses a scene-wide two-class brightness threshold, not a water-specific decision. The 1,500 m AOI buffer includes land; radar shadow and other dark land can resemble calm water. Full AOI data coverage does not measure classification accuracy.
- **Resolution:** Add a connectivity post-process anchored within Shasta; retain raw-candidate count and removed-pixel count in the CSV; compare raw and filtered QA panels.
- **Verification:** The first post-process reduced areas to 45.4, 48.8, and 53.4 km², but it revealed the next issue below.

### 9. A single connected-water seed cut off real reservoir arms

- **Symptom:** The seed-connected panel retained the southwest component and removed other visible Shasta arms.
- **Cause:** One point selects only one 8-connected component. Otsu can break a real arm at a narrow/noisy neck, making it a separate component even though it belongs to the reservoir.
- **Resolution:** Replace the single point with seven verified arm seeds. Retain the union of each seed's 8-connected component; ignore individual seeds that are dry on a scene and fail only if every seed is dry. Save active seed counts and seed coordinates in the baseline CSV.
- **Verification:** All seven seeds were classified as water in the low, middle, and high pilot scenes. The retained areas became 95.7, 97.2, and 108.3 km², respectively, versus 45.4, 48.8, and 53.4 km² with one seed. QA review shows the previously cut-off arms restored. This is improved coverage, not a validated water classification; connected false positives remain possible.
- **Evidence:** Original single-seed failures are preserved in [`evidence/single-seed/`](evidence/single-seed/), with corrected results in [`evidence/multi-seed/`](evidence/multi-seed/).

### 10. CI dependency declaration was incomplete

- **Symptom:** The Python-only `.venv` could not collect baseline tests because NumPy was not installed; SciPy is now also used for connected components.
- **Cause:** NumPy/SciPy were present in the Conda geospatial environment but absent from the package runtime dependencies installed by CI.
- **Resolution:** Declare NumPy and SciPy in `pyproject.toml`; keep SciPy in `environment.yml` as well.
- **Verification:** Editable install in `.venv` installed the declared dependencies and all six tests passed.

### 11. Disconnected Otsu candidate diagnostics

- **Symptom:** Some radar-visible candidate branches do not appear in the final seed-connected mask.
- **Diagnosis:** The scene-wide Otsu candidates can form many disconnected components. A disconnected candidate is not automatically reservoir water; dark land and radar shadow can also pass the threshold.
- **Resolution:** Export per-component size, area, bounds, center coordinates, seed-connectivity status, and proximity eligibility to `data/processed/shasta_otsu_components.csv`. Highlight disconnected components in yellow only when they are at least 500 pixels (0.05 km2 at 10 m resolution) and within 100 m of retained water. Keep components down to 100 pixels in the CSV. These diagnostic rules do not change the water mask.
- **Verification:** The three-scene run completed and preserved the original areas (low 95.73 km2, mid 97.24 km2, high 108.32 km2). The final yellow overlay shows 17, 5, and 6 candidate components for low, mid, and high storage, respectively. Before/after high- and mid-storage composites are preserved in [`evidence/component-review/`](evidence/component-review/).
- **Candidate review (2026-12-01):** Sentinel-2 water pixels overlap the smaller recurring branch in the original high/mid checks and a q75 check. A six-scene sample on ascending relative orbit 137 found the candidate seed active in q10, q40, q60, q75, and q90, and dry in q25. It added 0.2093, 0.1434, 0.1924, 0.2508, and 0.2469 km2 respectively when active.
- **Robustness finding:** Clear same-day/nearby Sentinel-2 checks for q10 and q40 show 0% positive MNDWI and 0% SCL water within 150 m, despite the candidate seed adding substantial SAR components. q25 is dry in both. q75 has strong optical agreement; q60 has partial support and q90 has MNDWI/SCL disagreement. This candidate therefore causes false activations and does not hold up as a static production seed.
- **Resolution:** Keep the production configuration at the original seven seeds. Add `scripts/validate_branch_seed.py` as an experiment-only runner that appends the candidate in memory, compares masks with/without it, and writes six-scene CSV/QA outputs. The candidate-centered atlas and SAR/optical tables are preserved in [`evidence/component-review/`](evidence/component-review/).
- **Remaining limitation:** The six-date sample is a robustness check, not a full accuracy assessment. Sentinel-2 classification and MNDWI are useful corroboration but not survey-grade labels; q60/q90 remain mixed. Do not promote the candidate without a method that rejects its dry-scene false activations.
- **Follow-up benchmark (2026-12-02):** Added `scripts/build_branch_benchmark.py` and [`evidence/component-review/branch-specific-benchmark.csv`](evidence/component-review/branch-specific-benchmark.csv). Clear Sentinel-2 checks within two days label q10/q25/q40 dry-supported, q75 water-supported, and q60/q90 ambiguous; labels require MNDWI and SCL agreement and are not ground truth.
- **Local-support experiment:** Measured the candidate component's minimum distance to water retained by the original seven seeds. A 40 m cutoff scored 1.00 accuracy/precision/recall on the four decisive rows (TP 1, FP 0, TN 3, FN 0), versus 0.50 accuracy and 0.33 precision for the static seed. The candidate seed remains excluded from production.
- **Verification and limitation:** All 14 tests passed; Ruff lint, formatting, and `git diff --check` passed. The apparent perfect score is exploratory only: it uses four decisive dates and one positive case, and the 40 m cutoff has not been tested on an independent sample. The large shadow-like channel remains an optical negative control and was not part of this distance score.
- **Independent holdout (2026-12-02):** Added `scripts/run_branch_holdout.py` and [`evidence/component-review/branch-holdout-benchmark.csv`](evidence/component-review/branch-holdout-benchmark.csv). It processes 15 new storage-stratified dates plus three separately sampled Sentinel-2-positive dates, scoring both the candidate branch and a fixed shadow control. The runner checkpoints each date and resumes completed rows.
- **Result:** On four decisive storage-stratified branch checks, the 40 m rule rejected three dry cases and falsely accepted q10 (specificity 0.75). It missed all three separately selected water-supported cases (sensitivity 0.00). The shadow control was correctly rejected in all 12 decisive dry cases. The positive-enrichment set is reported separately, not pooled into accuracy.
- **Resolution/limitation:** A distance-only cutoff cannot reject the closer 31.6 m dry q10 component while accepting the 44.7–58.3 m wet components. Do not promote this rule or change the original seven production seeds; a richer local classifier or independent labeled evidence is needed. Sentinel-2 support remains a proxy, not ground truth.
- **Verification:** The 18-scene runner completed with full valid-data coverage for each AOI. Ruff lint/format and Python compilation passed for the runner; full unit tests are rerun after final documentation updates.

### 12. Preparing Shasta labeling chips

- **Need:** The local-distance heuristic failed the independent branch holdout, and there is no manually labeled in-domain dataset for training a real classifier.
- **Resolution:** Add `scripts/prepare_labeling_chips.py` and [`labeling_guideline.md`](labeling_guideline.md). The exporter creates 54 co-registered 256 x 256 chip bundles from 18 SAR dates at the candidate branch, shadow control, and known-water seed. Each bundle contains VV/VH dB, Sentinel-2 reference bands/MNDWI/SCL, an S2 weak-label suggestion, a review-only seeded mask, a blank manual-label template, and a contact preview. Exporting is resumable and checkpoints the manifest.
- **Verification:** All 54 manifest rows have six existing outputs; all five GeoTIFF layers per chip are 256 x 256 with matching CRS/transforms. Every manual label remains 255 and every row is marked `unreviewed`. A preview was visually checked. Data and manifest remain Git-ignored under `data/labeling/`.
- **Next gate:** Manually review the 54 chips using the guide, mark uncertain/mixed pixels as 255, and update `label_status`. Keep all chips from a scene together in splits. These Shasta dates are development data; collect separate scenes for the final temporal evaluation before training or tuning.

### 13. Exploratory weak-label classifier

- **Resolution:** Add `scripts/train_weak_label_baseline.py` and `src/reservoir_sar/weak_label_model.py`. A Random Forest uses VV dB, VH dB, and VV-minus-VH. It samples up to 2,000 pixels per class per chip, trains on 12 complete scene groups, and reserves six complete groups (including the three positive-enrichment dates) for development validation. Model and metric artifacts remain under ignored `data/`.
- **Result:** Against unreviewed S2 heuristic labels, overall validation IoU is 0.841, but site IoU is 0.944 for known water, 0.445 for the candidate branch, and 0.558 for the shadow control. Predicted water fractions exceed weak-label fractions at both problem sites (branch 6.5% vs 3.2%; shadow 11.8% vs 7.1%). Pixel accuracy is inflated by large land backgrounds.
- **Interpretation:** This is a pipeline/baseline exercise, not model accuracy against truth. Its weak labels are S2/MNDWI/SCL heuristics, and the poor branch/shadow agreement shows those references and/or SAR features need manual review. Do not treat this RF artifact as a deployable classifier or use its weak-label metrics as validation.
- **Status at the time:** The 54-chip set was left machine-suggested and unreviewed. At the project owner's direction, no automated suggestions were promoted to manual truth; work moved to gauge validation of the existing Otsu area pipeline.

### 14. Automated monthly area-to-storage validation

- **Need:** The original Otsu CSV had only three scenes, which could not support chronological validation. The scene inventory contained 1,080 scenes, including 365 ascending relative-orbit 137 scenes over 95 months.
- **Resolution:** Add `src/reservoir_sar/hydrology.py` and `scripts/run_shasta_temporal_validation.py`. The runner selects one scene nearest the middle of each month, matches CDEC storage within one day, processes it with the unchanged seven production seeds, checkpoints results, retries remote raster-read failures with refreshed signed URLs, and logs unresolved failures. Orbit direction/number are configurable with isolated output paths. It uses 57 dates for training and 38 later dates for testing.
- **Gauge cleanup:** The CDEC response contained 23 duplicated observation dates. Average duplicate values by normalized observation date before matching, yielding 2,867 unique daily records and avoiding row-order-dependent gauge matches.
- **Result:** All 95 monthly R137 scenes passed the existing valid-data QC. In the later test period (2023-10-16 through 2026-11-18), area/storage Spearman rho was 0.928 (95% three-month moving-block interval 0.797-0.959). Isotonic storage MAE was 317,488 acre-feet (interval 215,362-410,081) versus 801,362 acre-feet for the training-period monthly climatology, for skill 0.604 (interval 0.411-0.760). Monthly area/storage change rho was 0.634 across 37 month-to-month pairs.
- **Residual finding:** R137 test skill was 0.725 on S1A (n=28) but -0.051 on S1C (n=7); S1D had only three test observations. Autumn MAE was 513,593 acre-feet with a -433,137 acre-foot bias, while spring MAE was 150,652 acre-feet (n=9 each). Platform drift is confounded with date and season, so these small strata are warnings for follow-up, not independently established causes.
- **Second-orbit experiment:** The inventory has ascending R35 coverage in 95 months, but the first five months produced only one completed scene and four repeated remote COG read failures despite signed-URL refresh. The partial R35 run was stopped; no R35 metrics are reported. The failure log and one output row remain local for debugging.
- **Interpretation and limitations:** These results support a preliminary Shasta signal but do not validate pixel-level segmentation. Otsu masks remain unreviewed, only one reservoir and one orbit produced a usable full series, and 10.5% of test areas are outside the training area range where isotonic predictions clip. The 54 S2-derived label suggestions remain suggestions, and their manual templates remain blank/unreviewed.
- **Verification:** 24 tests pass; Ruff lint, format, and whitespace checks pass. The 95-row area series, 57/38 prediction split, interval metrics, gauge CSV, and masks are local under ignored `data/processed/` and `data/labeling/`.
- **Next:** Investigate the R35 remote COG read failures, then rerun the independent orbit and inspect platform/season errors with adequate samples. Inspect representative QA masks, evaluate at least one other reservoir, and continue toward service, dashboard, scheduling, deployment, and final presentation. Keep the candidate branch seed excluded from production.

## Preserved Single-Seed Evidence

These are the original QA composites that show the single seed removing other lake arms. Each image has four panels: VH backscatter, raw Otsu candidates, the seed-connected mask, and its overlay.

### High-storage scene, 2019-04-28

![Single-seed high-storage mask](evidence/single-seed/high_20190428_S1A_IW_GRDH_1SDV_20190428T020010_20190428T020035_026984_03099C_rtc_qa.png)

### Low-storage scene, 2022-09-13

![Single-seed low-storage mask](evidence/single-seed/low_20220913_S1A_IW_GRDH_1SDV_20220913T141541_20220913T141606_044987_055FE7_rtc_qa.png)

### Mid-storage scene, 2023-03-14

![Single-seed mid-storage mask](evidence/single-seed/mid_20230314_S1A_IW_GRDH_1SDV_20230314T020029_20230314T020054_047634_05B88D_rtc_qa.png)

## Corrected Multi-Seed Evidence

Each corrected composite uses the same scene and threshold as its single-seed counterpart, making the restored arms visible in the seed-connected and overlay panels.

### High-storage scene, 2019-04-28

![Multi-seed high-storage mask](evidence/multi-seed/high_20190428_S1A_IW_GRDH_1SDV_20190428T020010_20190428T020035_026984_03099C_rtc_qa.png)

### Low-storage scene, 2022-09-13

![Multi-seed low-storage mask](evidence/multi-seed/low_20220913_S1A_IW_GRDH_1SDV_20220913T141541_20220913T141606_044987_055FE7_rtc_qa.png)

### Mid-storage scene, 2023-03-14

![Multi-seed mid-storage mask](evidence/multi-seed/mid_20230314_S1A_IW_GRDH_1SDV_20230314T020029_20230314T020054_047634_05B88D_rtc_qa.png)

## Issues to Watch

- A seed may be dry at a future reservoir level or fall outside a future scene footprint. Record active seed counts; fail clearly if every seed is dry.
- Multi-seed connectivity can still retain a false positive if it touches a seeded water component through Otsu speckle. Inspect each QA overlay; connectivity is not a semantic water classifier.
- Radar thresholds and shoreline appearance vary with orbit direction, relative orbit, season, wind, vegetation, shadow, and water level. Keep orbit metadata and do not compare areas blindly across geometries.
- `qc_flag=pass` currently means only that the AOI has at least 95% valid radar data. It does not mean the water mask is accurate.
- The three-scene pilot is not a storage validation experiment. Do not fit or report a storage curve until mask errors and scene selection are reviewed.
- A seed list is a project assumption. Recheck it against manually reviewed imagery before expanding to other reservoirs or substantially different water levels.

## Future Log Entry Template

For each new issue, add a dated entry with: **symptom**, **impact**, **cause**, **resolution or experiment**, **verification**, and **remaining limitation**. Preserve a small representative output under `docs/evidence/` when an image, table, or log is necessary to explain the issue; keep bulky raw data in ignored `data/`.
