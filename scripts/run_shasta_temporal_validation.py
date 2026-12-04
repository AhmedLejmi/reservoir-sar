import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import planetary_computer as pc
import pystac_client
from rasterio.errors import RasterioIOError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reservoir_sar.hydrology import evaluate_temporal_storage, select_monthly_scenes
from scripts import test as baseline_pipeline

INVENTORY_PATH = ROOT / "data" / "processed" / "shasta_scene_inventory.csv"
GAUGE_PATH = ROOT / "data" / "processed" / "shasta_gauge_daily.csv"
COLLECTION = "sentinel-1-rtc"
DEFAULT_RELATIVE_ORBIT = 137
MAX_READ_ATTEMPTS = 3


def fetch_selected_items(scene_ids):
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=pc.sign_inplace,
    )
    items = list(catalog.search(collections=[COLLECTION], ids=list(scene_ids)).items())
    by_id = {item.id: item for item in items}
    missing = set(scene_ids) - by_id.keys()
    if missing:
        raise RuntimeError(f"STAC did not return selected scenes: {sorted(missing)}")
    return by_id


def write_csv_checkpoint(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    frame.to_csv(temporary_path, index=False)
    temporary_path.replace(path)


def build_selection(row, item):
    return {
        "target": f"month_{row.month.replace('-', '')}",
        "target_storage_af": float(row.gauge_storage_af),
        "item": item,
        "acquired_utc": pd.Timestamp(row.acquired_utc).isoformat(),
        "scene_date": pd.Timestamp(row.scene_date),
        "gauge_date": pd.Timestamp(row.gauge_date),
        "gauge_storage_af": float(row.gauge_storage_af),
        "orbit_direction": row.orbit_direction,
        "relative_orbit": int(row.relative_orbit),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Build and validate a monthly Shasta Otsu area series on one orbit."
    )
    parser.add_argument(
        "--orbit-direction",
        choices=("ascending", "descending"),
        default="ascending",
        help="Orbit direction to analyze (default: ascending).",
    )
    parser.add_argument(
        "--relative-orbit",
        type=int,
        default=DEFAULT_RELATIVE_ORBIT,
        help=f"Relative orbit number (default: {DEFAULT_RELATIVE_ORBIT}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only the first N monthly scenes (for a smoke run).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess scenes even when their masks and area rows already exist.",
    )
    args = parser.parse_args()
    output_path = ROOT / "data" / "processed" / f"shasta_temporal_area_r{args.relative_orbit}.csv"
    predictions_path = (
        ROOT / "data" / "processed" / f"shasta_temporal_predictions_r{args.relative_orbit}.csv"
    )
    metrics_path = (
        ROOT / "data" / "processed" / f"shasta_temporal_metrics_r{args.relative_orbit}.json"
    )
    failures_path = (
        ROOT / "data" / "processed" / f"shasta_temporal_failures_r{args.relative_orbit}.csv"
    )
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if not INVENTORY_PATH.exists():
        raise FileNotFoundError(
            "Run python scripts/test.py once to create the Shasta scene inventory."
        )

    inventory = pd.read_csv(INVENTORY_PATH)
    gauge = baseline_pipeline.cdec_daily("SHA", sensor=15, start="2019-01-01")
    write_csv_checkpoint(gauge, GAUGE_PATH)
    selected = select_monthly_scenes(
        inventory,
        gauge,
        orbit_direction=args.orbit_direction,
        relative_orbit=args.relative_orbit,
        tolerance_days=1,
    )
    if args.limit is not None:
        selected = selected.head(args.limit)

    print(
        f"Selected {len(selected)} gauge-matched monthly scenes on {args.orbit_direction} "
        f"relative orbit {args.relative_orbit} from {selected['month'].min()} "
        f"to {selected['month'].max()}."
    )
    items = fetch_selected_items(selected["scene_id"].tolist())
    aoi = baseline_pipeline.load_aoi(baseline_pipeline.AOI_PATH)
    seed_lonlats = baseline_pipeline.load_connected_water_seeds(
        baseline_pipeline.RESERVOIR_CONFIG_PATH
    )
    diagnostic_distance = baseline_pipeline.load_diagnostic_max_distance(
        baseline_pipeline.RESERVOIR_CONFIG_PATH
    )

    previous = pd.read_csv(output_path) if output_path.exists() else pd.DataFrame()
    cached = {row["scene_id"]: row for row in previous.to_dict("records") if "scene_id" in row}
    failures = pd.read_csv(failures_path).to_dict("records") if failures_path.exists() else []
    results = []
    component_diagnostics = []
    for row in selected.itertuples(index=False):
        selection = build_selection(row, items[row.scene_id])
        cached_row = cached.get(row.scene_id)
        if not args.force and cached_row:
            mask_path = ROOT / Path(cached_row["mask_path"])
            preview_path = ROOT / Path(cached_row["preview_path"])
            if mask_path.exists() and preview_path.exists():
                cached_row.update(
                    {
                        "target": selection["target"],
                        "target_storage_af": selection["target_storage_af"],
                        "gauge_date": selection["gauge_date"].strftime("%Y-%m-%d"),
                        "gauge_storage_af": selection["gauge_storage_af"],
                        "platform": row.platform,
                    }
                )
                results.append(cached_row)
                print(f"Reusing cached scene {row.scene_id}.")
                continue

        result = None
        for attempt in range(MAX_READ_ATTEMPTS):
            try:
                result, diagnostics = baseline_pipeline.process_otsu_scene(
                    selection, aoi, seed_lonlats, diagnostic_distance
                )
                break
            except RasterioIOError as error:
                if attempt + 1 < MAX_READ_ATTEMPTS:
                    print(
                        f"Raster read failed for {row.scene_id} "
                        f"(attempt {attempt + 1}/{MAX_READ_ATTEMPTS}); refreshing its signed "
                        "asset URL and retrying."
                    )
                    time.sleep(2**attempt)
                    items[row.scene_id] = fetch_selected_items([row.scene_id])[row.scene_id]
                    selection = build_selection(row, items[row.scene_id])
                    continue
                failure = {
                    "month": row.month,
                    "scene_id": row.scene_id,
                    "orbit_direction": args.orbit_direction,
                    "relative_orbit": args.relative_orbit,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                failures = [entry for entry in failures if entry.get("scene_id") != row.scene_id]
                failures.append(failure)
                write_csv_checkpoint(pd.DataFrame(failures), failures_path)
                print(
                    f"Skipping {row.scene_id} after {MAX_READ_ATTEMPTS} raster read failures; "
                    f"recorded in {failures_path.relative_to(ROOT)}."
                )
        if result is None:
            continue
        result["platform"] = row.platform
        failures = [entry for entry in failures if entry.get("scene_id") != row.scene_id]
        if failures:
            write_csv_checkpoint(pd.DataFrame(failures), failures_path)
        results.append(result)
        component_diagnostics.extend(
            {"month": row.month, "scene_id": row.scene_id, **component} for component in diagnostics
        )
        write_csv_checkpoint(pd.DataFrame(results), output_path)

    completed_scene_ids = {result["scene_id"] for result in results}
    failures = [
        failure for failure in failures if failure.get("scene_id") not in completed_scene_ids
    ]
    write_csv_checkpoint(
        pd.DataFrame(
            failures,
            columns=[
                "month",
                "scene_id",
                "orbit_direction",
                "relative_orbit",
                "error_type",
                "error",
            ],
        ),
        failures_path,
    )
    area = pd.DataFrame(results)
    write_csv_checkpoint(area, output_path)
    valid_area = area.loc[area["qc_flag"] == "pass"].copy()
    if len(valid_area) < 5:
        print("Fewer than five QC-passing scenes; saved area rows but skipped temporal evaluation.")
        return

    metrics, predictions = evaluate_temporal_storage(valid_area, train_fraction=0.6)
    metrics["orbit_direction"] = args.orbit_direction
    metrics["relative_orbit"] = args.relative_orbit
    write_csv_checkpoint(predictions, predictions_path)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    diagnostics_path = (
        ROOT / "data" / "processed" / f"shasta_temporal_components_r{args.relative_orbit}.csv"
    )
    if component_diagnostics:
        write_csv_checkpoint(pd.DataFrame(component_diagnostics), diagnostics_path)
    print(json.dumps(metrics, indent=2))
    print(f"Saved temporal area series to {output_path.relative_to(ROOT)}.")
    print(f"Saved out-of-time predictions to {predictions_path.relative_to(ROOT)}.")
    print(f"Saved preliminary validation metrics to {metrics_path.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
