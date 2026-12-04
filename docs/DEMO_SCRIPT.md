# 87-second narrated project demo

## Finished recording

The finished H.264 video is [`docs/portfolio/reservoir-sar-demo.mp4`](./portfolio/reservoir-sar-demo.mp4).
It is 1:26.7 long at 1280x720 and combines local browser captures, on-screen
captions, and narration generated offline with the Windows Microsoft Zira voice.
No project data or narration was sent to an external service.

## Re-record with your own voice

1. Run `powershell -ExecutionPolicy Bypass -File .\scripts\run_dashboard.ps1`.
2. Open `http://127.0.0.1:8000` and maximize the browser.
3. Close unrelated tabs and notifications; keep the address bar visible briefly.
4. Record at 1080p with a clean cursor path and speak the narration below.
5. Keep the final video between 60 and 90 seconds, then review it for legibility
   and accuracy before replacing the packaged MP4.

## Narration and screen plan

**0:00–0:12 — Project and result**

Show the dashboard header and metric cards.

> “This is Reservoir SAR, a Sentinel-1 monitoring pipeline for Shasta Lake. It turns monthly radar observations into a water-area series and checks that series against California’s public CDEC storage record.”

**0:12–0:30 — Data and method**

Scroll to the method summary and select a date with the slider.

> “The workflow discovers RTC scenes through the Planetary Computer catalog, converts VH backscatter to decibels, identifies candidate water with Otsu thresholding, and uses connected lake-arm seeds to measure the reservoir footprint.”

**0:30–0:48 — Interactive evidence**

Move the date slider through early, low-area and later observations. Show the selected scene, radar QA preview, date, and area/gauge values.

> “Each point links the date, scene metadata, radar-area estimate, and corresponding gauge reading. The highlighted portion is the later test period.”

**0:48–1:08 — Validation**

Point to the test-period metrics and split in the chart.

> “The area-to-storage curve uses 57 earlier months and is evaluated on 38 later months. On that held-out period, area and gauge storage have Spearman rho 0.928. Storage MAE is about 317 thousand acre-feet, compared with about 801 thousand for the seasonal baseline.”

**1:08–1:22 — Engineering and limits**

Open the Talk deck link and show the pipeline or failure-analysis slide.

> “The repository includes a reproducible pipeline, API, static dashboard, automated tests, CI, and documented failure analysis. This is a Shasta research prototype; additional reservoirs and orbit geometries are the next validation step.”

**1:22–1:30 — Close**

Show the GitHub project link or README.

> “The code, results, data sources, and run instructions are all in the repository.”

## Export

Use the screen recorder available on your computer, then save an H.264 MP4 as
`docs/portfolio/reservoir-sar-demo.mp4`. The repository includes a GIF fallback
for README previews; the recording should be added only after reviewing the final
capture for legibility and accuracy.
