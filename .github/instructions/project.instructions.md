---
applyTo: "**"
---

# Project #2 Development Plan: Reservoir Monitoring from Satellite Radar, Validated Against Gauge Data

*A step-by-step build guide: Sentinel-1 radar → deep-learning water masks → surface area → storage estimates → web dashboard. Prepared November 2026.*

## 1. Project overview

### 1.1 Goal

Build an automated pipeline that finds Sentinel-1 radar scenes over a small set of reservoirs, converts each scene into a water / not-water map with a deep-learning segmentation model, turns the maps into a surface-area time series, estimates storage from area, and checks those estimates against gauge-reported storage the model never saw. A web map with a time slider and a small API expose the results.

The question the finished project answers: **how well does cloud-independent satellite radar track reservoir storage, and where does it fail?** An honest answer, failures included, is the deliverable.

### 1.2 Scope

**In scope**

- 5–8 reservoirs. Default: California, because the state’s CDEC service publishes daily storage and elevation records you can validate against.
- Sentinel-1 RTC imagery from the Microsoft Planetary Computer, 2019 to present.
- A U-Net water-segmentation model trained on Sen1Floods11, then fine-tuned and tested on chips you label from your own reservoirs.
- Area time series, a monotonic area-to-storage curve per reservoir, and out-of-time validation against gauges.
- Weekly scheduled processing, a tile server and API, a MapLibre dashboard, tests, CI, documentation and a short talk.

**Out of scope (extensions):** bathymetry or volume from DEMs, sub-daily operation, global coverage, forecasting, flood mapping, optical-sensor fusion.

### 1.3 Success criteria

Write these down in Phase 2, before training anything, and don’t move them afterwards. Treat the numeric targets as hypotheses to adjust once you have seen the baseline (Phase 4B). Steep-walled reservoirs may show weak area-to-storage sensitivity, and reporting that is part of the result.

| Area | Metric | Target to commit to |
| --- | --- | --- |
| Segmentation | Water IoU on the Bolivia hold-out event | Otsu baseline + 0.05 or better |
| Segmentation | Water IoU and per-chip area error on your own reservoir chips (leave-one-reservoir-out) | Baseline + 0.05 or better; median absolute area error ≤ 5% |
| Hydrology | Spearman ρ of area vs. gauge storage, out-of-time period | ≥ 0.9 on at least half the reservoirs; report all |
| Hydrology | Storage MAE as % of capacity; skill vs. seasonal climatology | MAE ≤ 5% on the better half; skill > 0 |
| Engineering | One-command reproduction; CI green; weekly job ran unattended 3+ weeks | Pass / fail |
| Communication | README, 90-second demo video, live or static map | Pass / fail |

### 1.4 Ambiguities to clarify (and the defaults this plan assumes)

You asked to be told what is unclear. Nothing below blocks you; each item has a default so you can start today. Tell me which to change and the timeline and tasks can be re-cut.

| # | Open question | Why it matters | Default assumed |
| --- | --- | --- | --- |
| 1 | Which region and reservoirs? | Validation needs public gauge data; California’s CDEC is the easiest | California, 6 reservoirs (for example Shasta, Oroville, Folsom, New Melones, Don Pedro). Confirm each has continuous daily storage for your window |
| 2 | Time budget and deadline? | Sets scope | 6 weeks at about 13 h/week (about 80 h), plus an optional buffer week |
| 3 | Compute? | Training needs a GPU; everything else runs on a laptop | Laptop with 16 GB RAM plus free Colab or Kaggle GPU sessions |
| 4 | Audience? | Changes the tone of the write-up | Hiring managers and technical interviewers; adapt to a rubric if graded |
| 5 | Willing to hand-label about 40 chips (3–5 h)? | In-domain labels are the strongest credibility signal | Yes |
| 6 | Is storage required, or is area enough? | Storage adds a curve-fitting and validation step | Area is the primary output; storage is the validated secondary output |
| 7 | Cloud budget? | Hosting choices | $0–10 per month on free tiers, with a static fallback |
| 8 | Foundation-model comparison in scope? | Extra compute and complexity | No (listed as an extension) |

### 1.5 How this document is organized

Your outline asks for tasks, technical explanations, pitfalls and testing as separate parts. Here they are woven into each phase so you read the what, the why, what can go wrong and how to check it together. Every phase in Section 3 has **Tasks** (numbered, each with a *done when*), **Technical decisions explained**, **Common pitfalls** and a **Verification gate** (a checklist to pass before moving on). Section 4 covers the final presentation, Section 5 the wrap-up, and the appendix holds a plain-language glossary.

## 2. Phases and timeline

| Phase | What happens | When | Hours | Exit milestone |
| --- | --- | --- | --- | --- |
| 1. Research and access | Accounts, primers, access checks, choose reservoirs | Week 1 | 6–8 | Can read one radar scene and one gauge series |
| 2. Planning | Repo, environment, experiment plan, risks | Week 1 | 4–5 | `make test` passes on a fresh clone |
| 3. Design | Architecture, data contracts, frozen evaluation protocol | Weeks 1–2 | 5–6 | Design docs committed |
| 4. Implementation | 4A data pipeline · 4B labels and baselines · 4C model · 4D area, storage, validation · 4E orchestration and serving | Weeks 2–5 | 45–55 | Weekly pipeline and local dashboard working |
| 5. Testing and QA | Test suite, CI, leakage tests (continuous) | Weeks 2–6 | 5 | CI green; frozen-metrics test passing |
| 6. Deployment | Containers, hosting, scheduler, monitoring | Week 6 | 5–6 | Public URL works from a phone |
| 7. Documentation | README, figures, model card, demo video | Week 6 plus buffer | 6–8 | A stranger reproduces the headline result in 30 minutes |

**Total:** roughly 76–93 hours.

**Milestones:** M0 end of week 1 (access working, design frozen) · M1 end of week 2 (analysis-ready data for one reservoir) · M2 mid-week 3 (baselines, labeled chips and metrics harness) · M3 end of week 3 or 4 (U-Net beats baseline) · M4 end of week 5 (area, storage and validation for all reservoirs) · M5 week 5 (weekly job and local map) · M6 week 6 (deployed and documented).

**Critical path and parallel work.** Account approval is outside your control, so request access on day 1. Labeling chips (4B) can happen while the data pipeline is being finished. Start GPU training in a background session while you write the area and validation code.

**If you only have 4 weeks (MVP cut):** 3 reservoirs, no orchestrator (a Makefile and a GitHub Actions cron job are enough), a static dashboard with precomputed files, ablations limited to input channels, and keep the 30-chip in-domain test because it is non-negotiable.

## 3. Phase-by-phase plan

### Phase 1: Research and access (week 1, about 6–8 h)

**Goal:** remove the risk that you cannot get data, and learn enough radar physics to debug results later.

**Tasks**

1. **Request accounts today.** (a) A Planetary Computer account and subscription key: the Sentinel-1 RTC collection requires an account to obtain access tokens. (b) A Copernicus Data Space account as a fallback source. (c) A GitHub repository. (d) Google Cloud SDK, or plain HTTPS access, for the public Sen1Floods11 bucket. *Done when:* the Planetary Computer key sits in an environment variable (never in the repo) and a test query works.
2. **Read three primers (time-box 2 h):** an introduction to SAR backscatter, polarization, speckle, shadow and layover; the Planetary Computer Sentinel-1 RTC dataset page; the Sen1Floods11 README and paper. *Done when:* you can explain in five sentences why calm water is dark in radar and name three ways that goes wrong.
3. **Run an access smoke test** (snippet below): search, load a small window, convert to dB, plot. *Done when:* a lake is visibly dark in your plot.
4. **Pull one gauge series from CDEC and plot it.** *Done when:* you have a clean daily storage plot in acre-feet for one reservoir.
5. **Choose reservoirs.** Criteria: continuous daily storage for your window; at least about 5 km² at full pool so 10 m pixels are not dominated by shoreline noise; large seasonal swings so the signal is visible; mixed terrain, including at least one steep-sided reservoir you expect to be hard (it will enrich your failure analysis). *Done when:* `config/reservoirs.yaml` lists 6–8 candidates with station IDs and capacities.
6. **Audit scene availability.** Count RTC scenes per month per reservoir per orbit direction. *Done when:* you know the revisit frequency you can actually expect and whether coverage is stable over time (the constellation changed during your window, so do not assume).
7. **Write the one-page problem statement** with hypotheses and the success table from section 1.3. *Done when:* it is committed as `docs/00_problem_statement.md`.

**Snippets**

```python
import planetary_computer as pc, pystac_client, numpy as np, pandas as pd
from odc.stac import load

catalog = pystac_client.Client.open(
    'https://planetarycomputer.microsoft.com/api/stac/v1',
    modifier=pc.sign_inplace)                 # adds short-lived access tokens to asset URLs

bbox = [-122.45, 40.60, -122.20, 40.85]       # illustrative box (lon_min, lat_min, lon_max, lat_max): use your AOI
items = list(catalog.search(collections=['sentinel-1-rtc'], bbox=bbox,
                            datetime='2024-06-01/2024-07-01').items())
print(len(items), 'scenes')

ds = load(items[:1], bands=['vv', 'vh'], bbox=bbox, resolution=10)   # eager load: fine for a small window
vh_db = 10 * np.log10(ds.vh.where(ds.vh > 0))                       # data are linear power; convert to dB
vh_db.isel(time=0).plot.imshow(vmin=-30, vmax=-5, cmap='gray')       # water should look dark

# scene audit: counts per month and orbit direction
df = pd.DataFrame({'when': [i.datetime for i in items],
                   'orbit': [i.properties.get('sat:orbit_state') for i in items]})
df['month'] = pd.to_datetime(df['when']).dt.tz_convert(None).dt.to_period('M')
print(df.groupby(['month', 'orbit']).size().unstack(fill_value=0))
```

```python
def cdec_daily(station, sensor=15, start='2019-01-01', end='2026-11-01'):
    # sensor 15 = reservoir storage (acre-feet); sensor 6 = reservoir elevation (feet)
    url = ('https://cdec.water.ca.gov/dynamicapp/req/CSVDataServlet'
           f'?Stations={station}&SensorNums={sensor}&dur_code=D&Start={start}&End={end}')
    df = pd.read_csv(url, na_values=['---'])
    df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
    print(df.head())                                      # check the real column names once
    date_col = next(c for c in df.columns if 'obs' in c)
    out = pd.DataFrame({'date': pd.to_datetime(df[date_col]).dt.normalize(),
                        'storage_af': pd.to_numeric(df['value'], errors='coerce')})
    return out.dropna()
```

**Technical decisions explained**

- **Radar (SAR) instead of optical imagery.** *What:* Synthetic Aperture Radar is an active sensor; the satellite sends microwave pulses and records the echo (backscatter). *Why:* it works through clouds and at night, and calm water reflects the pulse away from the sensor, so it looks dark. *Alternatives:* optical water indices such as NDWI or MNDWI (ratios of green and infrared bands that highlight water) are often more accurate on clear days but leave gaps under cloud; Landsat’s 30 m pixels and longer revisit hurt small reservoirs. Radar’s costs are speckle noise, terrain-geometry effects and sensitivity to wind and snow.
- **The RTC product.** *What:* Radiometric Terrain Correction adjusts brightness for hill-slope effects. The Planetary Computer version is derived from the standard GRD product and delivered as terrain-corrected gamma-naught in linear units, in UTM projection at 10 m. *Why:* shoreline hillsides otherwise brighten or darken by geometry alone, and you will combine scenes from different tracks. *Alternatives:* raw GRD from the Copernicus Data Space plus your own processing (SNAP or on-demand RTC services): more control, much more work.
- **STAC.** *What:* the SpatioTemporal Asset Catalog standard, a uniform JSON API for searching scenes by place and time and getting links to cloud-optimized files. *Why:* one search code path works across providers. *Alternatives:* provider-specific APIs, or Google Earth Engine (convenient, but a closed platform that hurts reproducibility).
- **Both VV and VH.** The two polarizations respond differently to surface roughness, and the Sen1Floods11 weak labels were made by thresholding VH. Feeding both lets the model learn which to trust.

**Common pitfalls**

- Waiting to request accounts until you need them. Do it first.
- Choosing reservoirs with sparse gauge data, tiny surface area, or records that end before your window.
- Mixing units (acre-feet vs. million m³, feet vs. meters) and datums; put units in column names.
- Treating the first plausible plot as validated. One dark lake in one scene says nothing about wind, snow or shadow cases.
- Caching signed URLs: access tokens expire, so sign items at the moment you read them.

**Verification gate**

- [ ] Smoke-test notebook runs end to end in a fresh environment
- [ ] A lake is visibly dark in the dB plot, and the histogram has a separable low mode
- [ ] Gauge plot shows no obvious unit or gap problems
- [ ] Scene-count table reviewed and the reservoir list frozen

### Phase 2: Planning (week 1, about 4–5 h)

**Goal:** a repository and workflow that make everything after this reproducible.

**Tasks**

1. **Create the repository with the layout below.** *Done when:* `pip install -e .` works and `pytest` runs (even with one dummy test).
2. **Pin the environment.** Use conda-forge for the geospatial stack, then freeze exact versions after the first working run. *Done when:* a fresh machine builds the environment from the file.
3. **Set up quality tooling:** ruff (lint and format), pytest, pre-commit, a GitHub Actions workflow running lint and offline tests, and an experiment tracker (MLflow locally, or Weights & Biases free tier). *Done when:* a pull request shows a green check.
4. **Write the experiment plan** (`docs/01_experiment_plan.md`): the baseline ladder (B0 fixed threshold on VH; B1 Otsu per scene; B2 U-Net trained on Sen1Floods11; B3 B2 fine-tuned on your chips; B4 optional foundation model), the dataset and split for each rung, the metrics, and the pass/fail criteria from section 1.3. *Done when:* it is committed before any model is trained.
5. **Write a risk register** (top eight risks, one mitigation each): account delay; domain shift from flood imagery to reservoirs; weak area-storage relationship; GPU quota limits; inconsistent coverage across orbits; free-tier hosting sleeping; label noise; time overrun. *Done when:* each risk has an action and a date.
6. **Schedule the weeks.** Put milestones M0–M6 on a calendar and write a weekly definition of done. *Done when:* the next seven days are planned hour by hour.

**Snippets**

```
reservoir-sar/
├── README.md  Makefile  pyproject.toml  environment.yml
├── config/            # reservoirs.yaml, pipeline.yaml, aoi/*.geojson
├── data/              # git-ignored: raw/ interim/ processed/
├── notebooks/         # exploration only: no logic that lives only here
├── src/reservoir_sar/
│   ├── io/            # stac.py, cdec.py, storage.py, schemas.py
│   ├── preprocess/    # sar.py, tiling.py, masks.py
│   ├── labels/        # sen1floods11.py, otsu.py
│   ├── models/        # dataset.py, train.py, infer.py, metrics.py
│   ├── hydrology/     # area.py, cleaning.py, rating_curve.py, validate.py
│   └── serve/         # api.py, tiles.py
├── pipelines/         # orchestration definitions
├── tests/             # unit/ and integration/
├── docs/              # design docs, decision records, figures
└── web/               # MapLibre front end
```

```yaml
name: reservoir-sar
channels: [conda-forge]
dependencies:
  - python=3.12
  - rasterio
  - geopandas
  - xarray
  - rioxarray
  - dask
  - pystac-client
  - planetary-computer
  - odc-stac
  - scikit-learn
  - pytorch
  - pytest
  - ruff
  - pip
  - pip:
      - segmentation-models-pytorch
```

**Technical decisions explained**

- **`src/` layout plus a config directory.** *What:* code lives in an installable package and settings live in YAML. *Why:* tests import the same code the pipeline runs, and you change reservoirs or thresholds without editing code. *Alternatives:* a flat scripts folder (faster at first, harder to test) or notebook-first work (fine for exploration, but results trapped in notebooks cannot be reproduced). Rule of thumb: a notebook may call functions, but may not hold the only copy of one.
- **conda-forge for the geospatial stack.** GDAL-based libraries have native dependencies that pip sometimes cannot resolve cleanly. *Alternatives:* uv or pip with wheels (simpler, occasional native-library surprises) or Docker (most portable, heavier day to day). Whichever you choose, pin versions.
- **Experiment tracking.** *What:* a log of every run’s parameters, data version, metrics and artifacts. *Why:* otherwise you will forget which run produced which number. *Alternatives:* a spreadsheet plus saved JSON (adequate at this size) or DVC (versions data and models, more setup).
- **A pre-registered baseline ladder.** A deep model means nothing without simple baselines, and each rung answers a specific question (does the model beat thresholding? does in-domain fine-tuning help?). Writing the ladder first prevents moving the goalposts.

**Common pitfalls**

- Coding before writing the evaluation plan, then unconsciously choosing metrics the model looks good on.
- Hard-coded absolute paths and secrets in the repo; add `.gitignore` and use environment variables from day one.
- No seeds and no pinned versions, so results cannot be reproduced.
- Building orchestration before one scene works end to end.
- Ignoring licences: the Planetary Computer Sentinel-1 RTC collection is CC BY 4.0 (attribute it), and you should check Sen1Floods11’s terms before redistributing any chips (do not commit them).

**Verification gate**

- [ ] Fresh clone → environment → `make test` passes locally and in CI
- [ ] Experiment plan and success criteria committed before any training run
- [ ] Secrets live in environment variables; `.gitignore` covers `data/`, `.env` and model weights
- [ ] Calendar for weeks 1–2 is filled in

### Phase 3: Design (weeks 1–2, about 5–6 h)

**Goal:** freeze the architecture, data contracts and evaluation protocol before the core code exists, so every later result is comparable and nothing is tuned against the test set.

**Tasks**

1. **Draw the architecture** on one page (`docs/02_architecture.md`). *Done when:* every arrow has a named input and output file.
2. **Define data contracts:** the exact columns and types of every table the pipeline writes, with a validation-schema stub for each in `src/reservoir_sar/io/schemas.py`. *Done when:* the four tables below are specified.
3. **Freeze the evaluation protocol** (`docs/03_evaluation_protocol.md`) as described below. *Done when:* for each metric you can say which data it uses and why it cannot leak.
4. **Set QC rules:** accept a scene only if at least 95% of the AOI has valid data; keep orbit direction and relative orbit as columns; ignore pixels the RTC product flags as radar shadow. *Done when:* the thresholds live in `config/pipeline.yaml`.
5. **Choose the serving design:** dynamic (FastAPI plus TiTiler on a small container host) as primary and static precomputed files as the fallback, with a written rule for switching. *Done when:* the rule is in the architecture doc.
6. **Write five short decision records** (context, decision, alternatives, consequences; 200 words or fewer each) in `docs/adr/`: radar vs. optical; RTC product; U-Net plus in-domain fine-tuning; evaluation splits; deployment style.

**Reference: architecture, contracts, protocol**

```
Planetary Computer STAC -> scene catalog -> windowed read (dB, nodata masked) -> U-Net -> probability map
reservoir footprint + full-pool-elevation mask --------------------------------> water mask (COG) -> area (km2)
CDEC gauges (storage, elevation) ---------------> validation <- rating curve <- cleaned area series
Parquet tables + COGs in object storage -> TiTiler + FastAPI -> MapLibre dashboard
```

- `scenes`: scene\_id, aoi\_id, datetime\_utc, orbit\_state, relative\_orbit, platform, valid\_fraction, mask\_uri
- `area_timeseries`: aoi\_id, scene\_id, datetime\_utc, orbit\_state, relative\_orbit, water\_area\_km2, valid\_fraction, qc\_flag, model\_version
- `gauge_daily`: station\_id, date, storage\_af, elevation\_ft, data\_flag
- `storage_estimates`: aoi\_id, date, storage\_af\_est, storage\_af\_lo, storage\_af\_hi, curve\_version

Evaluation protocol:

- **Segmentation, generalization:** the Sen1Floods11 Bolivia hold-out event, never used for training or tuning.
- **Segmentation, in-domain:** your own labeled reservoir chips, leave-one-reservoir-out, so the model is always tested on a reservoir it has not seen.
- **Hydrology:** fit each area-to-storage curve on the first \~60% of dates and test on the remaining \~40%. Baselines: seasonal climatology and the Otsu-derived area series.
- **Uncertainty:** bootstrap confidence intervals that resample whole weeks rather than single scenes.
- **Rule:** each final model touches the test sets once, and any analysis choice made after seeing test results is reported as such.

**Technical decisions explained**

- **Batch, idempotent pipeline (not streaming).** *What:* work runs in discrete batches, and *idempotent* means re-running a step on the same inputs gives the same outputs without duplicating rows. *Why:* satellites revisit every few days, so real time buys nothing, while safe re-runs after a bug fix are essential. Key every output by (aoi\_id, scene\_id, model\_version). *Alternatives:* streaming (overkill here) or ad-hoc notebooks (not re-runnable).
- **File formats.** A **COG (Cloud-Optimized GeoTIFF)** is tiled and has overviews so software can fetch only the bytes it needs over HTTP; that is how a tile server reads a huge scene without downloading it. **Parquet / GeoParquet** are compressed, typed, columnar tables (the latter adds geometry), readable from pandas and DuckDB. *Alternatives:* CSV (untyped, bigger), PostGIS (powerful queries, but a server to run), Zarr or NetCDF (great for large multi-dimensional arrays, more machinery than a few thousand masks need).
- **Area in a metric projection.** Degrees of latitude and longitude are not equal-sized, so counting degree-squared pixels is wrong. The RTC data arrive in UTM (a metric grid per 6-degree longitude zone) where one 10 m pixel is 100 m²; distortion within a zone is far smaller than your other error sources. *Alternative:* an equal-area projection for very large or zone-straddling AOIs.
- **Splitting by event, reservoir and time.** Neighboring chips and consecutive dates are near-copies, so random splits let a model see the test set. These splits measure what you care about: performance on new places and new dates.

**Common pitfalls**

- Designing the evaluation after seeing results, the easiest way to fool yourself.
- Random chip splits (inflated IoU), or fitting the rating curve on all dates (leakage).
- Changing a table schema ad hoc so downstream code breaks silently.
- Postponing orbit handling; it affects every table.
- A design too ambitious for your hours: cut scope in the design doc, not in week 5.

**Verification gate**

- [ ] Architecture, contracts, evaluation protocol and five decision records committed
- [ ] For each metric you can state its data source and why it cannot leak
- [ ] A reader (or you after a day away) knows exactly what to run from the protocol alone

### Phase 4: Implementation (weeks 2–5, about 45–55 h)

Five sub-phases, each ending in a milestone. Get one reservoir working end to end first, then add the others.

#### 4A. Data acquisition and preprocessing (week 2, about 10–14 h)

**Goal:** a function that takes a reservoir and a date range and returns clean, analysis-ready dB arrays, streaming only what it needs.

**Tasks**

1. **Create reservoir footprints.** For each reservoir make an AOI polygon: the maximum plausible water extent plus a 1–2 km buffer (draw it in QGIS or geojson.io, or start from an open water-body layer such as OpenStreetMap water polygons). *Done when:* `config/aoi/{id}.geojson` files exist in a documented CRS and plot correctly over a basemap.
2. **Write the STAC query function** (reuse the Phase 1 snippet) with retries and a pinned output CRS. *Done when:* two runs return the same item IDs and orbit filtering works.
3. **Write the windowed loader** (snippet below): load only the AOI window lazily, mask nodata, convert to dB, record scene metadata. *Done when:* one reservoir-year loads within your RAM in minutes, not hours.
4. **Build the plausibility mask.** (a) Keep the radar-shadow flags the RTC product provides (inspect how they appear in your scenes). (b) Mark impossible water: pixels more than 10–20 m above the reservoir’s full-pool elevation cannot hold reservoir water. Take elevations from the Copernicus DEM (on the Planetary Computer as `cop-dem-glo-30`; check the collection ID) and the full-pool level from the maximum of the CDEC elevation record; the generous margin absorbs vertical-datum differences. *Done when:* the mask removes hillside shadows in a test scene without touching the lake.
5. **Test speckle handling** (none, 3×3 median, Lee filter) on five scenes and treat it as an ablation for 4C. *Done when:* a before/after image pair shows the shoreline is not blurred.
6. **Write per-scene quality fields** (valid fraction, orbit, relative orbit, platform) to `scenes.parquet`. *Done when:* it validates against the contract.
7. **Set the caching policy.** Do not download everything. Cache raw windows only for labeled chips and a development subset; production streams a scene, writes a mask and discards the input. *Done when:* the disk footprint of one reservoir-year is documented.

**Snippets**

```python
from odc.stac import load
import numpy as np

def load_db(items, bbox, crs='utm', resolution=10):
    ds = load(items, bands=['vv', 'vh'], bbox=bbox, crs=crs, resolution=resolution,
              chunks={'x': 1024, 'y': 1024}, groupby='solar_day')    # lazy; merges same-day slices
    db = lambda a: 10 * np.log10(a.where(a > 0))                       # nodata and zeros -> NaN, then dB
    return ds.assign(vv_db=db(ds.vv), vh_db=db(ds.vh))
```

`crs='utm'` lets odc-stac choose the UTM zone; pin a specific EPSG code for AOIs near a zone boundary.

**Technical decisions explained**

- **Decibels.** Backscatter spans orders of magnitude in linear units; dB (10 × log10) compresses it so the water and land modes are visible and roughly bell-shaped. Zeros and negatives must be masked first because the log of zero is −∞.
- **Lazy loading with Dask.** *What:* xarray arrays wrapped in Dask hold a recipe for computing chunks instead of the data itself, so only the chunks you use are read. *Why:* a scene is hundreds of kilometers wide and you need a small window. *Alternatives:* downloading whole scenes (simple, slow, storage-heavy) or Google Earth Engine (no downloads, closed platform).
- **Keeping orbits separate.** Ascending and descending are the satellite’s north- and southbound passes; a relative orbit is one repeating ground track with its own incidence angle (the angle between the radar beam and the vertical). Geometry changes backscatter and shadow, so naively mixing tracks creates saw-tooth artifacts. Keep the orbit fields and decide in 4D how to combine them.
- **Speckle.** The grainy noise inherent to radar imaging. Filters reduce it but blur edges, and shorelines are where your answer lives. Segmentation networks can learn to cope with speckle, so filtering is an ablation, not a default.

**Common pitfalls**

- Treating the nodata value (−32768) as data, mixing linear and dB, or taking the log of zero.
- Letting each scene pick its own UTM zone so neighbors misalign; pin the CRS.
- Memory blow-ups from badly sized chunks; start at 1024×1024 and measure.
- Access tokens expiring mid-loop; sign items right before reading.
- Partial scenes at AOI edges read as “less water”; always compute valid fraction.

**Verification gate**

- [ ] Unit tests: dB conversion (including zeros and nodata), valid fraction, mask shape and CRS
- [ ] Visual checks: AOI polygon over the first image; mask overlay on three scenes
- [ ] Histogram of a scene inside the AOI shows a separable low-backscatter mode (calm open water is typically far darker than land, often around −20 dB or lower in VV and −25 dB or lower in VH, but your histograms are the authority)
- [ ] One reservoir-year loads within your memory and time budget

#### 4B. Labels, baselines and datasets (weeks 2–3, about 8–10 h)

**Goal:** training data, an in-domain test set and baseline numbers that any model must beat.

**Tasks**

1. **Download only the Sen1Floods11 hand-labeled subset** (commands below), not the whole bucket. *Done when:* 446 radar and label pairs plus the split CSVs are on disk and a script confirms the counts.
2. **Inspect the data.** Print value ranges per band and the unique label values (labels distinguish water, non-water and no-data; I believe −1, 0 and 1, but confirm with `np.unique`). Check whether the radar values are in dB and which band is VV. *Done when:* these facts are in your data card.
3. **Implement baselines and the metrics function:** B0 fixed VH threshold, B1 Otsu on VH dB over valid pixels. *Done when:* B0 and B1 results on the validation, test and Bolivia sets are saved to `results/baselines.json` with the commit hash.
4. **Build your in-domain labeled set** (the best-value hours you will spend). Pick 40–60 scenes across reservoirs, seasons and both orbit directions. Cut 256×256 chips centered on shorelines, where the errors are. Pair each with a cloud-free Sentinel-2 image within about 2 days to guide you (an MNDWI rendering in QGIS works well), and speed up by correcting the Otsu mask instead of drawing from scratch. Write a one-page labeling guideline first (mixed pixels, vegetation, islands, shadows). *Done when:* at least 40 chips with masks exist, with a table of reservoir, date and orbit.
5. **Write the dataset class and augmentations** (snippet below). *Done when:* a DataLoader yields tensors of the expected shape, dtype and range, and 10 random samples overlay correctly.
6. **Optional:** Sen1Floods11 also ships 4,385 weakly labeled chips (Otsu-derived, noisy). Use them for pre-training as an ablation.

**Snippets**

```
gsutil -m rsync -r gs://sen1floods11/v1.1/data/flood_events/HandLabeled/S1Hand    data/raw/s1f11/S1Hand
gsutil -m rsync -r gs://sen1floods11/v1.1/data/flood_events/HandLabeled/LabelHand data/raw/s1f11/LabelHand
gsutil -m rsync -r gs://sen1floods11/v1.1/splits/flood_handlabeled                data/raw/s1f11/splits
```

If gsutil asks for credentials, authenticate with any Google account, or fetch the same paths over HTTPS. Look in the splits folder for the Bolivia hold-out list.

```python
def iou_f1(pred, target, ignore=-1):
    valid = target != ignore
    p, t = pred[valid].astype(bool), target[valid].astype(bool)
    tp, fp, fn = (p & t).sum(), (p & ~t).sum(), (~p & t).sum()
    return float(tp / max(tp + fp + fn, 1)), float(2 * tp / max(2 * tp + fp + fn, 1))   # IoU, F1
```

```python
import numpy as np, rasterio, torch
from torch.utils.data import Dataset

class ChipDataset(Dataset):
    def __init__(self, pairs, train=False):
        self.pairs, self.train = pairs, train                    # list of (radar_path, label_path)
    def __len__(self): return len(self.pairs)
    def __getitem__(self, i):
        s1, lab = self.pairs[i]
        with rasterio.open(s1) as f: x = np.nan_to_num(f.read().astype('float32'), nan=-30.0)   # (2,H,W) VV, VH in dB: verify!
        with rasterio.open(lab) as f: y = f.read(1).astype('int64')                              # -1 nodata, 0 land, 1 water
        vv, vh = np.clip(x[0], -25, 0), np.clip(x[1], -30, -5)
        x = np.stack([(vv + 25) / 25, (vh + 30) / 25, (vv - vh + 20) / 50])                      # 3 channels, roughly 0..1
        if self.train:                                                                          # geometry-only augmentation
            k = np.random.randint(4); x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
            if np.random.rand() < 0.5: x, y = x[:, :, ::-1], y[:, ::-1]
        return torch.from_numpy(x.copy()).float(), torch.from_numpy(y.copy())
```

**Technical decisions explained**

- **Sen1Floods11 plus your own labels.** The dataset provides real, labeled Sentinel-1 water examples, so you do not start from zero. But it shows flood events, and its radar chips were not produced by the same processing chain as the Planetary Computer RTC (check the paper for the exact chain), so brightness can differ by a few dB. A model that scores well there can still stumble on calm reservoirs. In-domain chips measure and repair that *domain shift*. *Alternatives:* weak labels from Sentinel-2 MNDWI at scale (cheap, noisy), self-training with pseudo-labels, or formal domain adaptation (more complex).
- **Metrics.** IoU (intersection over union) is the overlap of predicted and true water divided by their combined area; F1 (Dice) is a close cousin. Plain accuracy misleads because land dominates, so predicting all land scores well. Also compute **relative area error per chip**, because area is what you use downstream.
- **Otsu thresholding.** An automatic method that picks the cutoff splitting a histogram into two classes with minimal within-class variance. It works when the histogram has two clear modes and fails on chips with little or no water, so apply it per scene across the AOI, not per tiny chip. *Alternatives:* fixed thresholds, or hierarchical and Bayesian threshold methods.

**Common pitfalls**

- Treating −1 (no-data) as a class or as water; mask it out of the loss and metrics.
- Tuning thresholds, normalization or hyperparameters on the test or Bolivia set.
- Labeling inconsistently because there was no guideline; label in two sessions and compare.
- Computing normalization statistics over all data, test included.
- Reporting Sen1Floods11’s chip-level validation or test numbers as generalization; neighboring chips share events. Use the Bolivia event and your reservoir chips as the honest tests.

**Verification gate**

- [ ] Metrics function passes hand-computed cases (perfect → 1.0; empty prediction → 0.0; ignore index respected)
- [ ] Baseline numbers are plausible (not 0.99, not 0.0) and saved with the commit hash
- [ ] No overlap between train, validation and test by reservoir or event
- [ ] A second look at 10 labeled chips finds no obvious labeling errors

#### 4C. Model training (weeks 3–4, about 12–16 h)

**Goal:** a segmentation model that beats the baselines on the hold-out event and on unseen reservoirs.

**Tasks**

1. **Write the training script** with config-driven hyperparameters, fixed seeds, per-epoch checkpoints (Colab sessions disconnect) and logging to MLflow or W&B. *Done when:* a 2-epoch smoke run completes and logs metrics.
2. **Overfit one batch.** Train on 8 chips until loss is near 0 and IoU near 1. *Done when:* it does; if not, there is a bug in the data, loss or labels.
3. **Run E1:** U-Net (ResNet-34 encoder) trained on the Sen1Floods11 hand-labeled train split, evaluated on validation, the Bolivia hold-out and your reservoir chips (zero-shot). *Done when:* the results are in the experiment table.
4. **Run E2–E4.** E2 adds weak-label pre-training. E3 fine-tunes on in-domain chips with leave-one-reservoir-out cross-validation. E4 ablates input channels (VV only, VH only, both, both plus ratio), speckle filter on or off, encoder size and loss. Keep a table of experiment, change, Bolivia IoU, in-domain IoU and area error. *Done when:* the table is full and the best configuration was chosen on validation data only.
5. **Cap the hyperparameter search** at about 15 trials (for example with Optuna); the evaluation sets are small, and heavy tuning fits noise.
6. **Write the inference function:** sliding windows with 25–50% overlap, blended predictions, padding to multiples of 32, `torch.inference_mode()`, optional flip test-time augmentation. *Done when:* a full AOI scene predicts in about a minute on CPU and the mask has no tile seams.
7. **Do the error analysis.** Confusion maps; metrics by reservoir, orbit and season; save the 20 worst scenes as a failure gallery with a cause label (wind, shadow, snow, shoreline mixed pixels, ice). *Done when:* the gallery exists as figures you can show.
8. **Write the model card:** training data, intended use, metrics with intervals, known failure modes.

**Snippets**

```python
import torch, torch.nn.functional as F
import segmentation_models_pytorch as smp

model = smp.Unet(encoder_name='resnet34', encoder_weights='imagenet', in_channels=3, classes=1)

def masked_bce_dice(logits, y):                       # y in {-1, 0, 1}; -1 = no data
    valid, t, z = (y != -1).float(), y.clamp(min=0).float(), logits.squeeze(1)
    bce = (F.binary_cross_entropy_with_logits(z, t, reduction='none') * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(z) * valid
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * valid).sum() + 1)
    return bce + dice

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
scaler, best = torch.amp.GradScaler('cuda'), 0.0
for epoch in range(EPOCHS):
    model.train()
    for x, y in train_dl:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            loss = masked_bce_dice(model(x), y)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    sched.step()
    val_iou = evaluate(model, val_dl)                 # your function: IoU at threshold 0.5 on validation data
    if val_iou > best: best = val_iou; torch.save(model.state_dict(), 'best.pt')
```

This U-Net needs input height and width divisible by 32, and the GradScaler call needs a recent PyTorch.

**Technical decisions explained**

- **U-Net.** *What:* an encoder compresses the image into abstract features, a decoder expands them back to a full-resolution map, and skip connections pass fine detail across so shorelines stay sharp. *Why:* it is the standard, data-efficient choice for pixel labeling, and 446 chips is small. *Alternatives:* DeepLabv3+ (wider context, slightly coarser edges), SegFormer or Swin-style transformers (strong but data-hungry), a random forest on pixel features (fast, interpretable, lower ceiling), geospatial foundation models such as Prithvi (heavy, mostly optical).
- **ImageNet-pretrained encoder on radar.** The encoder expects three channels, so feed it VV, VH and a VV−VH ratio; the pretrained edge and texture detectors transfer surprisingly well and help with a small dataset. *Alternatives:* train from scratch on two channels (no head start) or use SAR-specific pretrained weights if you find them.
- **Loss = BCE + Dice.** Binary cross-entropy scores every pixel; Dice directly optimizes overlap and resists class imbalance. *Alternatives:* focal loss (down-weights easy pixels) or Lovász (optimizes IoU directly). The masked version ignores no-data pixels.
- **Mixed precision, seeds, early stopping.** Half precision saves memory and time, seeds make runs repeatable, and stopping on validation IoU avoids overfitting a small training set.

**Common pitfalls**

- Choosing the best epoch on test data: select on validation, report on test once.
- Predicting all land because of class imbalance; check the predicted water fraction early.
- A learning rate too high for the pretrained encoder; stay near 1e-4 to 3e-4 with AdamW.
- A model that learned flood-scene appearance rather than reservoir water; the in-domain test is what catches this.
- Good IoU but poor area: a few shoreline pixels matter a lot, so always track area error too.
- Single-run results: report the mean and spread over about 3 seeds for headline numbers.

**Verification gate**

- [ ] Overfit-one-batch test passes
- [ ] A shuffled-label run collapses to chance (confirms the model is not exploiting a leak)
- [ ] The final model beats B1 (Otsu) by the pre-committed margin on the Bolivia hold-out and on leave-one-reservoir-out chips, with intervals
- [ ] The same seed reproduces metrics within a small tolerance; 3-seed mean and spread recorded
- [ ] Failure gallery and model card exist

#### 4D. From masks to area to storage to validation (weeks 4–5, about 10–14 h)

**Goal:** turn water masks into trustworthy area series and test, honestly, how well they track storage.

**Tasks**

1. **Run inference over every scene** of every reservoir and post-process each mask: clip to the AOI; remove the impossible-water pixels from 4A; keep only the connected water body that touches a seed point inside the reservoir (this drops rivers, farm ponds and hillside false positives); fill speckle-sized holes but keep real islands. Save each mask as a COG with its model version, threshold and scene ID. *Done when:* 20 random masks look right on visual inspection.
2. **Compute area** as water pixels × 100 m² ÷ 1,000,000 = km², stored with valid fraction and orbit fields. *Done when:* a unit test on a synthetic mask matches a hand calculation.
3. **Clean the time series.** (a) Drop scenes below the valid-fraction threshold. (b) Flag outliers with a Hampel filter. (c) Check each orbit’s series for a systematic offset; if one track runs consistently high or low, estimate the offset from dates when two tracks fall within ±2 days, or model orbit as a covariate. *Done when:* the cleaned series shows no saw-tooth pattern tied to orbit and every removed point has a logged reason.
4. **Join to the gauge data** by date with a ±1-day tolerance (Sentinel-1 passes near dawn or dusk local time while gauge values are daily). *Done when:* each reservoir has a paired table of date, area, storage and elevation.
5. **Fit the area-to-storage curve on the training period only** (first \~60% of dates), compare candidates (isotonic, power law, quadratic) by out-of-time error, and estimate uncertainty from residual quantiles on a calibration slice. *Done when:* each reservoir has a saved, versioned curve and a prediction band.
6. **Validate on the test period**, per reservoir: Spearman ρ, R², MAE (acre-feet and % of capacity), bias, skill versus seasonal climatology, and the correlation of 30-day *changes* (does the satellite catch filling and drawdown?). Also validate against elevation (CDEC sensor 6), often a cleaner physical link than storage. Compare the Otsu-derived series with the U-Net series to show what the model buys you in hydrology terms. *Done when:* a results table covers all reservoirs with bootstrap intervals (resampling whole weeks).
7. **Analyze failures** by month, orbit and reservoir shape. *Done when:* you can explain, with figures, the three largest error sources.
8. **Run a sensitivity analysis:** how much does a ±5% area error move the storage estimate for each reservoir? *Done when:* each reservoir has a one-line takeaway (some will be insensitive).

**Snippets**

```python
def water_area_km2(mask, pixel_m=10):                    # mask: boolean array on a metric (UTM) grid
    return float(mask.sum()) * pixel_m ** 2 / 1e6

def hampel_outliers(s, window=7, n_sigmas=3.0):          # s: pandas Series ordered by time
    med = s.rolling(window, center=True, min_periods=3).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=3).median()
    return (s - med).abs() > n_sigmas * 1.4826 * mad     # True = suspected outlier
```

```python
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression

paired = pd.merge_asof(area.sort_values('date'), gauge.sort_values('date'), on='date',
                       direction='nearest', tolerance=pd.Timedelta(days=1)).dropna(subset=['storage_af'])
cut = paired.date.iloc[int(0.6 * len(paired))]            # first ~60% of dates train, the rest test
train, test = paired[paired.date <= cut], paired[paired.date > cut]

iso = IsotonicRegression(increasing=True, out_of_bounds='clip').fit(train.area_km2, train.storage_af)
pred = iso.predict(test.area_km2)

clim = train.groupby(train.date.dt.dayofyear).storage_af.mean()                 # seasonal-climatology baseline
base = test.date.dt.dayofyear.map(clim).fillna(train.storage_af.mean())
mae = lambda a, b: float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))
skill = 1 - mae(pred, test.storage_af) / mae(base, test.storage_af)             # > 0: beats the calendar
```

**Technical decisions explained**

- **Why area tracks storage.** A reservoir’s shape (its *hypsometry*: how surface area grows with water depth) links area, elevation and volume. Broad, shallow basins gain a lot of area per unit of storage, so area is a sensitive gauge; steep canyons gain little, so area is a weak gauge. Near full pool, area saturates while storage still rises. *Alternatives:* estimate water level from shoreline elevations in a DEM and apply a published level-storage curve (more physical, needs a good DEM and curve), or radar altimetry (direct level, but sparse tracks).
- **Isotonic regression.** *What:* it fits the best non-decreasing step-like function through the (area, storage) pairs. *Why:* storage should not fall when area rises, and no functional form is assumed. *Trade-off:* it cannot extrapolate; outside the training range predictions saturate (the `clip` option). A power law extrapolates but may fit worse, so report both when a drought pushes area below the training range.
- **Hampel filter.** It flags a point whose deviation from a rolling median exceeds a few robust standard deviations (MAD is the median absolute deviation; 1.4826 scales it to a standard deviation for bell-shaped data). *Why:* it is robust to the very outliers it hunts. *Alternatives:* Kalman or state-space smoothing (uses a dynamic model, more setup) and Savitzky–Golay smoothing (blurs real jumps).
- **Out-of-time validation and the seasonal baseline.** Time series are autocorrelated, so random splits leak; train on the past and test on the future. Many reservoirs follow a yearly cycle, so a method only adds value if it beats “same day, other years.”
- **Shoreline uncertainty.** Pixels on the water’s edge are mixed, so assume about half a pixel (5 m) of error along the perimeter. For a 20 km² reservoir with a 100 km shoreline that is about 0.5 km² (2.5%), and branching reservoirs have more shoreline per unit area.

**Common pitfalls**

- Computing area from latitude/longitude pixels instead of a metric grid.
- Counting rivers and upstream pools as the reservoir (no connected-component step).
- Combining orbits naively, which produces a saw-tooth series.
- Fitting the curve on all dates and then reporting a high R² (leakage); reporting R² alone, which seasonality inflates. Add MAE, skill and change-correlation.
- Ignoring that capacities drift slowly (sedimentation) and that gauge datums differ.
- Time-zone and date misalignment when pairing satellite and gauge values.

**Verification gate**

- [ ] Tests: synthetic-mask area; Hampel flags injected spikes; curve predictions are monotone; training dates precede test dates (asserted in code)
- [ ] Full-pool area from your series is within a sensible range of published surface-area figures for the reservoir (a sanity check; expect agreement within several percent)
- [ ] Results table for all reservoirs, with intervals and the Otsu comparison

#### 4E. Orchestration, storage and serving (week 5, about 10–14 h)

**Goal:** a weekly, unattended pipeline that appends new scenes and refreshes the dashboard.

**Tasks**

1. **Make every stage a pure, idempotent function** with explicit inputs and outputs keyed by (aoi\_id, scene\_id, model\_version); skip work whose output already exists. *Done when:* running the whole pipeline twice produces identical outputs and no duplicate rows.
2. **Wrap the stages as orchestrator assets** (Dagster below): scene catalog, water masks, area series, storage estimates, published files. Add data-quality checks (valid-fraction bounds, monotonic timestamps, schema validation). *Done when:* the UI shows the lineage graph and a failed check blocks publishing.
3. **Choose storage.** Local `data/` for development; for production an S3-compatible bucket (AWS S3, Cloudflare R2 or Backblaze B2; check current free tiers) holding `masks/{aoi}/{date}_{scene}.tif` COGs and `tables/*.parquet`. *Done when:* an upload followed by a read-back from another machine works.
4. **Build the API (FastAPI)** with `/reservoirs`, `/reservoirs/{id}/timeseries?start=&end=` and `/reservoirs/{id}/validation`, returning typed (Pydantic) responses from the Parquet tables. *Done when:* the auto-generated `/docs` page works and contract tests pass.
5. **Add the tile server (TiTiler)**, locked down so it serves only your files (snippet below). *Done when:* a tile URL returns a correctly georeferenced image.
6. **Build the dashboard (MapLibre GL JS):** an open basemap (with its attribution), the mask layer from the tile server, a date slider that swaps the tile URL, and a chart of satellite area or estimated storage against gauge storage with the train/test split shaded. Add a visible validation panel with the numbers from 4D. *Done when:* moving the slider changes the mask and the highlighted chart point.
7. **Schedule it:** a weekly cron (GitHub Actions, a Dagster schedule or a VM cron), logging scenes found, processed, skipped and failed. *Done when:* it ran unattended for two consecutive weeks (or you simulated two weeks with partitions).

**Snippets**

```python
import dagster as dg

weekly = dg.WeeklyPartitionsDefinition(start_date='2023-01-02')

@dg.asset(partitions_def=weekly)
def scene_catalog(context: dg.AssetExecutionContext):
    window = context.partition_time_window            # start and end of this week
    ...                                                # STAC search for every AOI; write scenes_{week}.parquet

@dg.asset(partitions_def=weekly, deps=[scene_catalog])
def water_masks(context: dg.AssetExecutionContext):
    ...                                                # infer, post-process, write COGs; skip scenes already done

@dg.asset(deps=[water_masks])
def area_timeseries():
    ...                                                # append, clean, validate, write Parquet

defs = dg.Definitions(assets=[scene_catalog, water_masks, area_timeseries])
```

Dagster API names move between versions; check the docs for the one you install.

```python
with rasterio.open(out_path, 'w', driver='COG', compress='deflate', **profile) as dst:
    dst.write(mask.astype('uint8'), 1)              # GDAL COG driver; needs GDAL 3.1 or newer
```

```python
from fastapi import FastAPI, Query
from starlette.middleware.cors import CORSMiddleware
from titiler.core.factory import TilerFactory

BUCKET = 'https://<your-bucket-domain>/masks'          # replace

def mask_path(aoi: str = Query(...), date: str = Query(...)) -> str:
    return f'{BUCKET}/{aoi}/{date}.tif'                # never accept a user-supplied URL

app = FastAPI(title='reservoir-sar tiles')
app.add_middleware(CORSMiddleware, allow_origins=['https://<your-site>'], allow_methods=['GET'], allow_headers=['*'])
app.include_router(TilerFactory(path_dependency=mask_path).router, prefix='/cog')
# tiles: /cog/tiles/WebMercatorQuad/{z}/{x}/{y}.png?aoi=shasta&date=2024-06-01&rescale=0,1&colormap_name=blues
```

Check the app’s `/docs` page for the exact tile route in your installed TiTiler version.

```javascript
const tiles = d => [`https://<tiles-host>/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.png?aoi=shasta&date=${d}&rescale=0,1&colormap_name=blues`];
function show(d) {
  if (map.getLayer('mask')) { map.removeLayer('mask'); map.removeSource('mask'); }
  map.addSource('mask', { type: 'raster', tiles: tiles(d), tileSize: 256 });
  map.addLayer({ id: 'mask', type: 'raster', source: 'mask', paint: { 'raster-opacity': 0.7 } });
}
slider.oninput = () => show(DATES[slider.value]);
```

**Technical decisions explained**

- **Orchestrator.** *What:* software that runs steps in dependency order on a schedule, retries failures and records lineage. *Why Dagster:* it models data assets (tables and files), which matches this project, and its UI makes a good demo. *Alternatives:* Airflow (industry standard, task-centric, heavier), Prefect (light, Pythonic), or plain cron with a Makefile or GitHub Actions (simplest, and fine for the MVP). Choose the simplest thing that runs weekly; showing Dagster is a bonus, not the point.
- **Partitions.** Splitting the timeline into weekly units lets you backfill history and re-run any single week without touching the rest.
- **TiTiler versus alternatives.** *What:* a tile server that renders map tiles on the fly from COGs. *Why:* nothing to pre-render and always current. *Alternatives:* pre-rendered tiles or PMTiles (a single static file of tiles: no server, cheapest, but regenerate on change) and GeoServer (full-featured, heavy). A static-first design is a perfectly good portfolio choice, with the dynamic server as a bonus.
- **Parquet plus DuckDB or pandas behind the API.** Reading a few thousand rows from Parquet is fast and needs no database server. *Alternative:* PostGIS, which pays off with many users or spatial queries.

**Common pitfalls**

- Building the orchestrator before the pipeline works on one scene.
- Non-idempotent writes: a crash leaves a partial file and a corrupt series. Write to a temporary name, then rename.
- Leaving TiTiler as an open proxy that accepts any `url=`; the `path_dependency` pattern above prevents that.
- CORS errors in the browser: set allowed origins on the tile and API servers (and on the bucket, including the `Range` header, if the browser reads COGs directly).
- Mixing old and new model versions in one series; record `model_version` and reprocess the whole series when the model changes.
- Secrets in code or logs; use environment variables or your platform’s secret store.

**Verification gate**

- [ ] Run-twice test: identical outputs and no duplicate rows
- [ ] An integration test over a two-scene fixture passes through every stage without network access
- [ ] API contract tests pass, and a failed data-quality check prevents publishing
- [ ] In a browser, tiles line up with the basemap shoreline (checks CRS and transform)

### Phase 5: Testing and quality assurance (continuous, about 5 h focused)

**Goal:** be able to say “I know this works, and I would know if it broke.”

**Tasks**

1. **Build a test pyramid.** *Unit tests* for pure functions (dB conversion, valid fraction, area, metrics, Hampel filter, curve monotonicity); *data tests* (schema validation on every table the pipeline writes); *model tests* (output shape and range, overfit-one-batch, invariance to flips); an *integration test* on a tiny offline fixture (two scenes, one AOI); a *regression test* that recomputes metrics on a frozen mini-evaluation set and fails if they drift beyond a tolerance; and an *end-to-end smoke test* that runs one scene in CI. *Done when:* each layer has at least one test.
2. **Add leakage tests** that fail the build if train and test overlap by date, scene, reservoir or event. *Done when:* they exist and pass.
3. **Mark network tests** and exclude them from the default CI run; run them manually or nightly. *Done when:* CI runs offline in minutes.
4. **Set up CI** (snippet below). *Done when:* every push runs lint and offline tests and the badge appears in the README.
5. **Rehearse a break.** Deliberately introduce a bug (for example, swap VV and VH, or shift a mask by one pixel) and confirm that a test or metric catches it. *Done when:* at least two injected bugs are caught automatically.

**Snippets**

```python
def test_area_known_mask():
    m = np.zeros((100, 100), bool); m[:50, :40] = True            # 2,000 pixels
    assert abs(water_area_km2(m, 10) - 0.2) < 1e-9                 # 2,000 px x 100 m2 = 0.2 km2

def test_no_leakage(train, test):
    assert train.date.max() < test.date.min()
    assert set(train.scene_id).isdisjoint(set(test.scene_id))

def test_rating_curve_is_monotone():
    a = np.linspace(1, 20, 50)
    s = 5000 * a + np.random.default_rng(0).normal(0, 500, 50)
    pred = IsotonicRegression(increasing=True).fit(a, s).predict(a)
    assert np.all(np.diff(pred) >= 0)
```

```yaml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    defaults: { run: { shell: 'bash -el {0}' } }
    steps:
      - uses: actions/checkout@v4
      - uses: mamba-org/setup-micromamba@v2
        with: { environment-file: environment.yml, cache-environment: true }
      - run: ruff check . && pytest -m 'not network' -q
```

**Debugging playbook (symptom, likely cause, first check)**

- Model predicts water everywhere: nodata treated as data, or a wrong dB conversion. Print min, max and NaN counts before the model.
- High IoU but bad area: shoreline mixed pixels or a poorly chosen threshold. Compute area error per chip and sweep the threshold on validation data.
- Great on Sen1Floods11, poor on reservoirs: domain shift. Compare backscatter histograms from both sources and add in-domain fine-tuning.
- Saw-tooth area series: mixed orbits or platforms. Plot by relative orbit.
- A sudden step in the series: a platform, processing or coverage change. Check scene metadata and valid fraction at the step.
- Tiles shifted: CRS or transform mismatch. Compare a mask corner’s coordinates with the basemap.
- Metrics differ between runs: missing seeds or unsorted file listings. Fix seeds and sort inputs.

**Common pitfalls**

- Tests that need the network and fail randomly.
- Over-mocking, so tests pass while the real pipeline fails; keep one real end-to-end test.
- Testing only the model and never the boring code (units, joins, time alignment), which is where most errors live.
- Skipping leakage tests because you are sure the splits are right.

**Verification gate**

- [ ] CI green on a fresh clone; frozen-metrics test passing
- [ ] Two injected bugs caught automatically
- [ ] Leakage tests in place for dates, scenes, reservoirs and events

### Phase 6: Deployment (week 6, about 5–6 h)

**Goal:** a public URL that works for a stranger on a phone, and a pipeline that runs without you.

**Tasks**

1. **Containerize the API and tile server** (snippet below). *Done when:* `docker run` serves `/health` and a tile locally.
2. **Pick hosting** (check current free tiers and limits): a container platform such as Google Cloud Run, Fly.io or Render for the API and tiles; static hosting (GitHub Pages, Cloudflare Pages or Netlify) for the front end; the object-storage bucket for COGs and tables. *Done when:* the public front end loads data from the deployed API.
3. **Run the weekly pipeline** from a GitHub Actions cron or a small VM, with the Planetary Computer key stored as a CI secret. *Done when:* a scheduled run succeeds and updates the published tables.
4. **Add the static fallback:** precompute the last N dates’ masks as PNG or PMTiles and the time series as JSON; the front end switches to them if the API does not answer within a few seconds. *Done when:* the demo still works with the API switched off.
5. **Monitor:** an uptime check on `/health`, a failure notification for the pipeline (email or chat webhook), a “data last updated” label on the dashboard, and a budget alert on your cloud account. *Done when:* you have received a test alert.
6. **Write a post-deploy smoke-test script** that hits `/health`, one tile and one time series, and run it from CI after each deploy. *Done when:* it passes against production.

**Snippets**

```dockerfile
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir titiler.core fastapi uvicorn duckdb pandas pyarrow
COPY src ./src
ENV PYTHONPATH=/app/src
CMD uvicorn reservoir_sar.serve.app:app --host 0.0.0.0 --port 8080
```

**Technical decisions explained**

- **Containers.** *What:* a packaged runtime (code plus libraries) that behaves the same everywhere. *Why:* it avoids “works on my machine,” especially with GDAL-based libraries. *Alternatives:* deploying from source on a platform builder (less control) or a VM with a conda environment (simple, manual).
- **Serverless versus a VM.** Serverless container platforms scale to zero (cheap, but cold starts of several seconds); a small VM is always on (predictable, slightly more upkeep). The static fallback covers cold starts.
- **Public bucket plus CDN.** Serving COGs from object storage behind a CDN is cheap and fast; the trade-off is that the data are public, which is fine here because the inputs are open data (keep the attributions).

**Common pitfalls**

- Secrets baked into images or committed in workflow files.
- Missing CORS configuration, so the browser blocks requests.
- Forgetting attributions: Sentinel-1 data through the Planetary Computer (CC BY 4.0), the basemap’s credit, the Sen1Floods11 citation, and CDEC as the gauge source.
- A free tier asleep during your interview: keep the static fallback and a recorded demo.
- Unpinned dependencies: the container builds today and breaks next month.
- Surprise bills from egress or storage; set budgets and alerts before launch.

**Verification gate**

- [ ] The public URL works in a private browser window on a phone
- [ ] The smoke-test script passes against production
- [ ] The scheduled pipeline ran at least once unattended and updated the data
- [ ] The static fallback works with the API switched off
- [ ] Attributions and licences are displayed

### Phase 7: Documentation (week 6 plus buffer, about 6–8 h)

**Goal:** a reader can understand, trust and reproduce the project quickly.

**Tasks**

1. **Write the README** using the skeleton below plus project-specific sections: a study-area map; “How do we know it works?” with the gauge-validation figure near the top; the baseline-ladder table; limitations grounded in SAR physics (wind, snow and ice, shadow, steep terrain); and data licences and attributions. *Done when:* a first-time reader gets the headline result in 30 seconds.
2. **Produce nine figures:** (1) study-area map; (2) pipeline diagram; (3) scene-to-mask overlay; (4) segmentation metrics versus baselines with intervals; (5) area-versus-storage scatter per reservoir, with train and test in different colors; (6) time-series overlay with the split marked; (7) error by month and orbit; (8) failure gallery; (9) skill versus the seasonal baseline. Label axes with units and show intervals.
3. **Write the model card and data card** (sources, versions, licences, labeling guideline, known biases).
4. **Add `RESULTS.md`** that regenerates every reported number from a tagged commit (`make reproduce`).
5. **Write a one-page “what didn’t work” section** (failed ablations, reservoirs where area was uninformative). It signals maturity.
6. **Record a 60–90 second demo video** and put a GIF at the top of the README.
7. **Optional:** a 1,000-word blog post that follows the talk structure in Section 4.

**README skeleton:** (1) title, one-line outcome with your headline number, live demo link and GIF; (2) problem and why it matters; (3) architecture diagram; (4) data sources, licences, refresh cadence; (5) approach, baselines first, ablations, what did not work; (6) results table with intervals; (7) how to run (`make up`), tests, CI badge, monitoring; (8) limitations and failure analysis; (9) reproducibility (pinned environment, seeds, commit hash for reported numbers).

**Common pitfalls**

- A README that explains the architecture but never shows a result.
- Numbers that no longer match the latest code; regenerate them from a tagged commit.
- Hiding failures; reviewers trust projects that name their limits.
- Screenshots without units, dates or legends.

**Verification gate**

- [ ] A friend follows the README on a clean machine and reproduces the headline figure within 30 minutes
- [ ] Every number in the README appears in `RESULTS.md` with its commit hash
- [ ] The limitations section names at least three failure modes with evidence

## 4. Final presentation

### 4.1 Suggested structure (10-minute talk plus 5 minutes of questions)

| # | Slide | Time | Message |
| --- | --- | --- | --- |
| 1 | Title and headline result | 0:30 | One sentence with your best number |
| 2 | Why reservoirs, why radar | 1:00 | Clouds block optical imagery; storage matters for water management |
| 3 | Data and pipeline | 1:00 | One diagram: STAC, masks, area, storage, map |
| 4 | How water is detected | 1:00 | SAR physics in one picture; before and after mask |
| 5 | How I validated | 1:00 | In-domain chips; out-of-time gauge test; why that is honest |
| 6 | Results I: segmentation | 1:00 | Baselines versus U-Net, with intervals |
| 7 | Results II: area versus storage | 1:30 | Best, typical and worst reservoir; skill versus seasonal baseline |
| 8 | Failure modes | 1:00 | Gallery: wind, snow, shadow, steep terrain |
| 9 | Live demo | 2:00 | See 4.2 |
| 10 | Engineering | 0:30 | Orchestration, tests, CI, deployment, cost |
| 11 | Limits and next steps | 0:30 | What you would do with another month |
| 12+ | Backup slides |  | Confusion matrices, ablations, hyperparameters, curve fits |

### 4.2 What to demo (scripted, 2 minutes)

1. Open the map at one reservoir and drag the time slider through a drawdown and refill so the shoreline visibly moves.
2. Click a point on the chart and show the raw radar image beside the mask for that date.
3. Show the gauge overlay and say the validation number out loud (for example, “Spearman 0.9x on dates the curve never saw”).
4. Jump to one failure case and explain it in a sentence; this earns trust.
5. Show the pipeline lineage graph and the CI badge for ten seconds.

Always have a recorded fallback video, and record it before the day.

### 4.3 Explaining design choices

Use one template for every decision: **decision, alternatives considered, why this one, evidence.** Rehearse six: (1) radar over optical; (2) the RTC product; (3) U-Net with in-domain fine-tuning; (4) event, reservoir and time-based splits; (5) a monotonic area-to-storage curve judged against a seasonal baseline; (6) a batch pipeline with static-first deployment.

### 4.4 Likely questions and strong answers

1. **Why radar instead of optical?** Clouds create gaps and radar sees through them. Optical is often more accurate on clear days, so fusing both is a natural extension.
2. **How do you know it works on reservoirs, not just flood images?** I labeled chips from my own reservoirs and tested leave-one-reservoir-out; the flood dataset is used only for training and a separate hold-out event.
3. **What is your IoU, and why is it not the whole story?** \[Your numbers.\] IoU weighs all pixels equally; for storage, shoreline errors become area errors, so I also report per-chip area error and downstream gauge validation.
4. **How did you prevent leakage?** Splits by event, reservoir and time; curves fitted on the first 60% of dates; automated tests assert that train and test do not overlap.
5. **How accurate are the storage estimates?** \[Your table.\] Strong for wide, shallow reservoirs and weaker for steep ones, where area barely changes with storage; I report it per reservoir.
6. **What breaks the model?** Wind-roughened water, wet snow, radar shadow in steep terrain and ice. I have a failure gallery with causes and mitigations.
7. **Why isotonic regression, and what about extrapolation?** It enforces monotonicity without assuming a shape but cannot extrapolate beyond the training range, so I compare with a power law and flag out-of-range dates.
8. **Why a U-Net and not a transformer or foundation model?** Small labeled set, strong results with a pretrained CNN encoder and cheap inference; foundation models are a listed extension.
9. **How would this scale to a thousand reservoirs?** The work is per scene and per AOI, so it parallelizes; windowed STAC reads avoid downloads; the main costs are inference compute and labeling for new regions.
10. **How would you detect drift or a satellite change?** Monitor valid fraction, per-orbit offsets and platform metadata; step changes trigger a review; a frozen evaluation set is re-run on every model version.
11. **Why Dagster?** Asset lineage and partitions suit a weekly, backfillable pipeline; a cron job would do for a minimal setup.
12. **How would a water manager use this, and what are the risks?** As a monitoring supplement where gauges are missing or delayed, shown with uncertainty bands, not as a replacement for operational data.
13. **What was the hardest bug?** Prepare a real story (orbit offsets, a coordinate mismatch, or a leak you found and fixed).
14. **What would you do with another month?** See Section 5.2 and pick two with a reason.

### 4.5 Tips for slides, documentation and the README

- One message per slide, a figure over text, and a takeaway title (for example, “Radar tracks storage in 4 of 6 reservoirs”).
- Always show uncertainty and at least one failure.
- Use consistent colors across figures: one per reservoir, and one pair for satellite versus gauge.
- Put code on at most one slide; the pipeline diagram communicates better.
- README order: demo GIF, headline result, run-it command, method, results, limitations. The top screen should stand alone.
- Add speaker notes with the transition sentence to the next slide, and rehearse twice with a timer. Cut content rather than speaking faster.

## 5. Wrap-up

### 5.1 Final checklist before submission

**Science**

- [ ] Success criteria from section 1.3 evaluated and reported, including any misses
- [ ] Test sets used once per final model; leakage tests pass
- [ ] In-domain labeled chips, baselines and ablations reported with intervals
- [ ] Failure analysis with a gallery and causes

**Engineering**

- [ ] One-command setup and reproduction; environment pinned
- [ ] CI green; unit, data, model and integration tests present
- [ ] Pipeline idempotent; model version recorded in every output
- [ ] Secrets out of the repo; `.gitignore` correct

**Deployment**

- [ ] Public demo works on a phone; static fallback works
- [ ] Weekly job ran unattended; monitoring and budget alerts set
- [ ] Attributions and licences visible (Sentinel-1 via the Planetary Computer, basemap, Sen1Floods11 citation, CDEC)

**Documentation and presentation**

- [ ] README top screen shows the result, a GIF and the run command
- [ ] Model card, data card, `RESULTS.md` and decision records committed
- [ ] Demo video recorded; slides rehearsed twice; backup slides ready
- [ ] Resume bullets updated with measured numbers, plus repo and demo links

### 5.2 Ideas for extending the project

1. **Foundation-model comparison:** fine-tune a geospatial foundation model such as Prithvi-EO with TerraTorch on Sentinel-2 and compare it with the radar U-Net on accuracy, cost and robustness.
2. **Optical–radar fusion:** use Sentinel-2 water indices on clear days and radar otherwise; quantify the accuracy gain and the extra gaps filled.
3. **Uncertainty quantification:** deep ensembles or test-time augmentation for mask uncertainty, and conformal prediction bands on storage (a natural bridge to Project #4).
4. **Elevation-based storage:** derive shoreline elevation from a DEM and apply a level-storage curve so storage can be estimated without gauge training data.
5. **Transfer test:** apply the trained model to reservoirs outside California with public data (another agency or country) and report the degradation.
6. **Forecasting and alerts:** short-horizon storage forecasts, plus alerts for unusually fast drawdowns or slow fills.
7. **Ice, wind and snow flags:** auxiliary classifiers or weather data to flag unreliable scenes automatically.
8. **Publish it:** a documented open dataset of reservoir area series and a small installable Python package.

## Appendix A: Plain-language glossary

- **SAR (Synthetic Aperture Radar):** satellite radar that sends microwave pulses and records the echo; works through clouds and at night.
- **Backscatter:** the part of the radar pulse that returns to the satellite. Calm water returns little (dark); rough or built surfaces return more (bright).
- **Polarization (VV, VH):** the orientation of the sent and received waves. VV is vertical in, vertical out; VH is vertical in, horizontal out (cross-polarized).
- **dB (decibel):** a logarithmic scale for backscatter, 10 × log10(value).
- **Speckle:** the grainy noise typical of radar images.
- **GRD, RTC, gamma-naught:** Ground Range Detected is the standard radar image product; Radiometric Terrain Correction adjusts brightness for slopes so tracks are comparable; gamma-naught is that corrected brightness measure.
- **Layover and shadow:** geometric distortions in steep terrain. Shadow areas receive no signal and can look like water.
- **Ascending and descending, relative orbit, incidence angle:** the satellite’s northbound and southbound passes; one repeating ground track; the angle between the radar beam and the vertical.
- **STAC:** a standard API for searching satellite scenes by place and time.
- **COG (Cloud-Optimized GeoTIFF):** a raster file arranged so software can read small pieces over the internet.
- **CRS and UTM:** coordinate reference system; a metric map grid per longitude zone, suitable for measuring area.
- **Parquet and GeoParquet:** compact, typed, column-oriented table formats (the latter with geometry).
- **Dask and lazy loading:** computing only the pieces of a large array that you actually use.
- **Segmentation and U-Net:** labeling every pixel of an image; a network with an encoder, a decoder and skip connections.
- **IoU and F1 (Dice):** overlap scores between predicted and true water.
- **Otsu threshold:** an automatic cutoff that best splits a histogram into two classes.
- **MNDWI:** an optical water index computed from green and shortwave-infrared bands.
- **Domain shift:** the training data differ from the real-world data (flood scenes versus calm reservoirs), so performance drops.
- **Out-of-time validation and leakage:** testing on dates later than training; leakage means information from the test set reaches training.
- **Isotonic regression:** fits a non-decreasing curve through data points.
- **Hampel filter:** an outlier detector based on a rolling median and the median absolute deviation.
- **Hypsometry and rating curve:** how a reservoir’s area, level and volume relate; a fitted mapping from one measurement to another.
- **Idempotent:** safe to run repeatedly with the same result.
- **Orchestrator and partition:** software that schedules and tracks pipeline steps; one slice of the timeline (such as a week) processed as a unit.
- **SAS token:** a short-lived access key attached to a cloud file URL.

## Appendix B: Key references

- Planetary Computer Sentinel-1 RTC dataset page: https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc ; STAC API root: https://planetarycomputer.microsoft.com/api/stac/v1
- Sen1Floods11 dataset and paper citation: https://github.com/cloudtostreet/Sen1Floods11 (public bucket gs://sen1floods11, v1.1 folder)
- CDEC CSV web service template: https://cdec.water.ca.gov/dynamicapp/req/CSVDataServlet?Stations={ID}&SensorNums={N}&dur\_code={D}&Start={YYYY-MM-DD}&End={YYYY-MM-DD} (sensor 15 = reservoir storage in acre-feet; sensor 6 = reservoir elevation in feet); reservoir capacities: http://cdec.water.ca.gov/misc/resinfo.html
- TiTiler documentation: https://developmentseed.org/titiler/
- Dagster documentation: https://docs.dagster.io

Provider terms, quotas and APIs change, so check each one before you build.
