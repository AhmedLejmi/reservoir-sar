import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import test as pipeline

OUTPUT_PATH = ROOT / "data" / "processed" / "shasta_branch_seed_robustness.csv"
START_DATE = "2019-01-01"
ORBIT_DIRECTION = "ascending"
RELATIVE_ORBIT = 137
STORAGE_QUANTILES = (0.10, 0.25, 0.40, 0.60, 0.75, 0.90)
PILOT_SCENE_DATES = {"2019-04-28", "2022-09-13", "2023-03-14"}
BRANCH_SEED_LONLAT = (-122.349264, 40.846265)


def build_matched_scenes(items, gauge):
    scene_rows = []
    for item in items:
        if item.datetime is None or "vh" not in item.assets:
            continue
        acquired = pd.Timestamp(item.datetime)
        if acquired.tzinfo is None:
            acquired = acquired.tz_localize("UTC")
        else:
            acquired = acquired.tz_convert("UTC")
        scene_rows.append(
            {
                "item": item,
                "scene_id": item.id,
                "acquired_utc": acquired.isoformat(),
                "scene_date": acquired.tz_localize(None).normalize(),
                "orbit_direction": item.properties.get("sat:orbit_state", "unknown"),
                "relative_orbit": item.properties.get("sat:relative_orbit"),
            }
        )
    if not scene_rows:
        raise RuntimeError("No Sentinel-1 VH scenes were found for the Shasta AOI.")

    scenes = pd.DataFrame(scene_rows).sort_values(["scene_date", "scene_id"])
    gauge_matches = gauge[["date", "storage_af"]].copy()
    gauge_matches["date"] = pd.to_datetime(gauge_matches["date"]).dt.normalize()
    matched = pd.merge_asof(
        scenes,
        gauge_matches.sort_values("date"),
        left_on="scene_date",
        right_on="date",
        direction="nearest",
        tolerance=pd.Timedelta(days=1),
    ).dropna(subset=["storage_af"])
    track = matched.loc[
        (matched["orbit_direction"] == ORBIT_DIRECTION)
        & (matched["relative_orbit"] == RELATIVE_ORBIT)
    ].copy()
    track = track.loc[~track["scene_date"].dt.strftime("%Y-%m-%d").isin(PILOT_SCENE_DATES)]
    if track.empty:
        raise RuntimeError(
            f"No gauge-matched scenes found on {ORBIT_DIRECTION} relative orbit {RELATIVE_ORBIT}."
        )
    track["storage_percentile"] = track["storage_af"].rank(pct=True)
    return track


def select_storage_spread(track):
    selected = []
    selected_dates = set()
    for quantile in STORAGE_QUANTILES:
        target_storage = track["storage_af"].quantile(quantile)
        available = track.loc[~track["scene_date"].isin(selected_dates)].copy()
        available["storage_distance_af"] = (available["storage_af"] - target_storage).abs()
        row = available.sort_values(["storage_distance_af", "scene_date", "scene_id"]).iloc[0]
        selected_dates.add(row["scene_date"])
        selected.append(
            {
                "target": f"robust_q{int(quantile * 100):02d}",
                "target_storage_af": float(target_storage),
                "item": row["item"],
                "scene_id": row["scene_id"],
                "acquired_utc": row["acquired_utc"],
                "scene_date": row["scene_date"],
                "gauge_date": row["date"],
                "gauge_storage_af": float(row["storage_af"]),
                "orbit_direction": row["orbit_direction"],
                "relative_orbit": int(row["relative_orbit"]),
                "storage_percentile": float(row["storage_percentile"]),
            }
        )
    return selected


def find_branch_seed_index(seed_lonlats):
    for index, (longitude, latitude) in enumerate(seed_lonlats):
        if (
            abs(longitude - BRANCH_SEED_LONLAT[0]) < 1e-6
            and abs(latitude - BRANCH_SEED_LONLAT[1]) < 1e-6
        ):
            return seed_lonlats, index
    experiment_seeds = [*seed_lonlats, BRANCH_SEED_LONLAT]
    return experiment_seeds, len(experiment_seeds) - 1


def main():
    aoi = pipeline.load_aoi(pipeline.AOI_PATH)
    items = pipeline.search_scenes(aoi, START_DATE, date.today().isoformat())
    gauge = pipeline.cdec_daily("SHA", start=START_DATE)
    track = build_matched_scenes(items, gauge)
    selected = select_storage_spread(track)
    seed_lonlats = pipeline.load_connected_water_seeds(pipeline.RESERVOIR_CONFIG_PATH)
    seed_lonlats, branch_seed_index = find_branch_seed_index(seed_lonlats)
    diagnostic_distance_m = pipeline.load_diagnostic_max_distance(pipeline.RESERVOIR_CONFIG_PATH)

    print(
        f"Sampling {len(selected)} scenes on {ORBIT_DIRECTION} relative orbit "
        f"{RELATIVE_ORBIT}; {len(track)} scenes have matched gauge data."
    )
    print(f"Testing candidate branch seed {BRANCH_SEED_LONLAT} as an experiment only.")
    results = []
    for selection in selected:
        print(
            f"{selection['target']}: {selection['scene_date']:%Y-%m-%d}, "
            f"storage {selection['gauge_storage_af']:,.0f} acre-feet, "
            f"scene {selection['scene_id']}"
        )
        result, _ = pipeline.process_otsu_scene(
            selection,
            aoi,
            seed_lonlats,
            diagnostic_distance_m,
            comparison_seed_index=branch_seed_index,
        )
        result["storage_percentile"] = selection["storage_percentile"]
        result["scene_date"] = selection["scene_date"].strftime("%Y-%m-%d")
        result["comparison_seed_lonlat"] = (
            f"{BRANCH_SEED_LONLAT[0]:.6f},{BRANCH_SEED_LONLAT[1]:.6f}"
        )
        results.append(result)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)
    print(f"Saved branch-seed robustness results to {OUTPUT_PATH.relative_to(ROOT)}.")
    print(
        pd.DataFrame(results)[
            [
                "target",
                "scene_date",
                "gauge_storage_af",
                "storage_percentile",
                "comparison_seed_active",
                "comparison_seed_added_area_km2",
                "water_area_km2",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
