import sys
from pathlib import Path

import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.warp import reproject
from rasterio.warp import transform as transform_coords
from rasterio.windows import Window
from scipy import ndimage
from shapely.geometry import Point, box, mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from reservoir_sar.branch_benchmark import (
    binary_metrics,
    classify_optical_support,
    local_support_prediction,
)
from scripts import test as pipeline

OUTPUT_PATH = ROOT / "docs" / "evidence" / "component-review" / "branch-holdout-benchmark.csv"
BRANCH_SITE = ("branch", -122.349264, 40.846265)
SHADOW_CONTROL = ("shadow_control", -122.383074181, 40.897303098)
SITES = (BRANCH_SITE, SHADOW_CONTROL)
LOCAL_SUPPORT_RADIUS_M = 40.0
OPTICAL_RADIUS_M = 150.0
CLEAR_SCL_CLASSES = (4, 5, 6)

# Storage-stratified scenes were fixed without local labels; positive-enrichment scenes were selected by S2 support.
HOLDOUT_CASES = (
    {
        "target": "holdout_q10",
        "storage_percentile_target": 0.10,
        "storage_percentile": 0.098,
        "sar_date": "2021-07-22",
        "s1_scene_id": "S1A_IW_GRDH_1SDV_20210722T020027_20210722T020052_038884_049699_rtc",
        "s2_date": "2021-07-21",
        "s2_scene_id": "S2A_MSIL2A_20210721T185921_R013_T10TEL_20210722T074129",
    },
    {
        "target": "holdout_q30",
        "storage_percentile_target": 0.30,
        "storage_percentile": 0.300,
        "sar_date": "2020-09-07",
        "s1_scene_id": "S1B_IW_GRDH_1SDV_20200907T015947_20200907T020012_023263_02C2D8_rtc",
        "s2_date": "2020-09-06",
        "s2_scene_id": "S2B_MSIL2A_20200906T184919_R113_T10TEL_20201027T150614",
    },
    {
        "target": "holdout_q50",
        "storage_percentile_target": 0.50,
        "storage_percentile": 0.501,
        "sar_date": "2025-08-12",
        "s1_scene_id": "S1C_IW_GRDH_1SDV_20250812T015932_20250812T015957_003633_rtc",
        "s2_date": "2025-08-11",
        "s2_scene_id": "S2B_MSIL2A_20250811T184919_R113_T10TEL_20250811T223207",
    },
    {
        "target": "holdout_q70",
        "storage_percentile_target": 0.70,
        "storage_percentile": 0.706,
        "sar_date": "2020-05-22",
        "s1_scene_id": "S1B_IW_GRDH_1SDV_20200522T015941_20200522T020006_021688_0292AF_rtc",
        "s2_date": "2020-05-22",
        "s2_scene_id": "S2B_MSIL2A_20200522T185919_R013_T10TEL_20200910T151017",
    },
    {
        "target": "holdout_q90",
        "storage_percentile_target": 0.90,
        "storage_percentile": 0.899,
        "sar_date": "2023-07-12",
        "s1_scene_id": "S1A_IW_GRDH_1SDV_20230712T020035_20230712T020100_049384_05F041_rtc",
        "s2_date": "2023-07-11",
        "s2_scene_id": "S2A_MSIL2A_20230711T185921_R013_T10TEL_20230712T022050",
    },
    {
        "target": "holdout_extra_01",
        "storage_percentile_target": 0.20,
        "storage_percentile": 0.170,
        "sar_date": "2021-06-16",
        "s1_scene_id": "S1A_IW_GRDH_1SDV_20210616T020025_20210616T020050_038359_0486D8_rtc",
        "s2_date": "2021-06-16",
        "s2_scene_id": "S2B_MSIL2A_20210616T185919_R013_T10TEL_20210617T073014",
    },
    {
        "target": "holdout_extra_02",
        "storage_percentile_target": 0.10,
        "storage_percentile": 0.063,
        "sar_date": "2021-08-09",
        "s1_scene_id": "S1B_IW_GRDH_1SDV_20210809T015952_20210809T020017_028163_035C1C_rtc",
        "s2_date": "2021-08-10",
        "s2_scene_id": "S2A_MSIL2A_20210810T185921_R013_T10TEL_20210811T062647",
    },
    {
        "target": "holdout_extra_03",
        "storage_percentile_target": 0.30,
        "storage_percentile": 0.241,
        "sar_date": "2020-10-07",
        "s1_scene_id": "S1A_IW_GRDH_1SDV_20201007T020025_20201007T020050_034684_040A33_rtc",
        "s2_date": "2020-10-06",
        "s2_scene_id": "S2B_MSIL2A_20201006T185249_R113_T10TEL_20201010T054542",
    },
    {
        "target": "holdout_extra_04",
        "storage_percentile_target": 0.30,
        "storage_percentile": 0.312,
        "sar_date": "2026-10-19",
        "s1_scene_id": "S1D_IW_GRDH_1SDV_20261019T015954_20261019T020027_005078_0099B7_rtc",
        "s2_date": "2026-10-18",
        "s2_scene_id": "S2B_MSIL2A_20261018T190409_R013_T10TEL_20261018T225248",
    },
    {
        "target": "holdout_extra_05",
        "storage_percentile_target": 0.50,
        "storage_percentile": 0.532,
        "sar_date": "2023-10-28",
        "s1_scene_id": "S1A_IW_GRDH_1SDV_20231028T020038_20231028T020103_050959_0624B2_rtc",
        "s2_date": "2023-10-29",
        "s2_scene_id": "S2A_MSIL2A_20231029T190511_R013_T10TEL_20231030T011303",
    },
    {
        "target": "holdout_extra_06",
        "storage_percentile_target": 0.50,
        "storage_percentile": 0.411,
        "sar_date": "2025-12-10",
        "s1_scene_id": "S1C_IW_GRDH_1SDV_20251210T015932_20251210T015957_005383_00AB59_rtc",
        "s2_date": "2025-12-09",
        "s2_scene_id": "S2B_MSIL2A_20251209T185659_R113_T10TEL_20251209T204613",
    },
    {
        "target": "holdout_extra_07",
        "storage_percentile_target": 0.70,
        "storage_percentile": 0.682,
        "sar_date": "2023-08-29",
        "s1_scene_id": "S1A_IW_GRDH_1SDV_20230829T020037_20230829T020102_050084_0606D7_rtc",
        "s2_date": "2023-08-30",
        "s2_scene_id": "S2A_MSIL2A_20230830T185921_R013_T10TEL_20230831T040848",
    },
    {
        "target": "holdout_extra_08",
        "storage_percentile_target": 0.80,
        "storage_percentile": 0.759,
        "sar_date": "2019-08-26",
        "s1_scene_id": "S1A_IW_GRDH_1SDV_20190826T020017_20190826T020042_028734_0340DA_rtc",
        "s2_date": "2019-08-26",
        "s2_scene_id": "S2B_MSIL2A_20190826T185919_R013_T10TEL_20201005T051834",
    },
    {
        "target": "holdout_extra_09",
        "storage_percentile_target": 0.90,
        "storage_percentile": 0.915,
        "sar_date": "2024-04-01",
        "s1_scene_id": "S1A_IW_GRDH_1SDV_20240401T020035_20240401T020100_053234_067390_rtc",
        "s2_date": "2024-04-01",
        "s2_scene_id": "S2B_MSIL2A_20240401T185929_R013_T10TEL_20240402T002257",
    },
    {
        "target": "holdout_extra_10",
        "storage_percentile_target": 0.90,
        "storage_percentile": 0.910,
        "sar_date": "2025-05-26",
        "s1_scene_id": "S1A_IW_GRDH_1SDV_20250526T020027_20250526T020052_059359_075E12_rtc",
        "s2_date": "2025-05-26",
        "s2_scene_id": "S2B_MSIL2A_20250526T185919_R013_T10TEL_20250526T232409",
    },
    {
        "target": "positive_enrichment_01",
        "sampling_group": "positive_enrichment",
        "storage_percentile_target": 0.85,
        "storage_percentile": 0.838,
        "sar_date": "2019-03-11",
        "s1_scene_id": "S1A_IW_GRDH_1SDV_20190311T020008_20190311T020033_026284_02EFFE_rtc",
        "s2_date": "2019-03-11",
        "s2_scene_id": "S2A_MSIL2A_20190311T185201_R113_T10TEL_20221118T205520",
    },
    {
        "target": "positive_enrichment_02",
        "sampling_group": "positive_enrichment",
        "storage_percentile_target": 0.80,
        "storage_percentile": 0.800,
        "sar_date": "2024-02-25",
        "s1_scene_id": "S1A_IW_GRDH_1SDV_20240225T020034_20240225T020059_052709_0660A4_rtc",
        "s2_date": "2024-02-23",
        "s2_scene_id": "S2A_MSIL2A_20240223T185401_R113_T10TEL_20240224T001451",
    },
    {
        "target": "positive_enrichment_03",
        "sampling_group": "positive_enrichment",
        "storage_percentile_target": 0.85,
        "storage_percentile": 0.833,
        "sar_date": "2026-03-10",
        "s1_scene_id": "S1A_IW_GRDH_1SDV_20260310T020017_20260310T020042_063559_07FCC5_rtc",
        "s2_date": "2026-03-12",
        "s2_scene_id": "S2B_MSIL2A_20260312T190059_R013_T10TEL_20260313T001246",
    },
)


def pixel_window(source, x, y, radius_m):
    inverse = ~source.transform
    pixel_corners = [
        inverse * (x + dx, y + dy) for dx in (-radius_m, radius_m) for dy in (-radius_m, radius_m)
    ]
    columns, rows = zip(*pixel_corners)
    column_start = max(0, int(np.floor(min(columns))))
    row_start = max(0, int(np.floor(min(rows))))
    column_stop = min(source.width, int(np.ceil(max(columns))))
    row_stop = min(source.height, int(np.ceil(max(rows))))
    if column_stop <= column_start or row_stop <= row_start:
        raise ValueError("Requested optical window does not intersect the source raster.")
    window = Window(
        column_start,
        row_start,
        column_stop - column_start,
        row_stop - row_start,
    )
    return window, source.window_transform(window)


def optical_site_metrics(item, site):
    name, longitude, latitude = site
    with rasterio.open(item.assets["SCL"].href) as scl_source:
        scl_crs = scl_source.crs
        scl_grid_transform = scl_source.transform
        x, y = transform_coords("EPSG:4326", scl_crs, [longitude], [latitude])
        x, y = x[0], y[0]
        window, local_transform = pixel_window(scl_source, x, y, OPTICAL_RADIUS_M)
        scl = scl_source.read(1, window=window)
        scl_nodata = scl_source.nodata

    with rasterio.open(item.assets["B11"].href) as swir_source:
        if swir_source.crs != scl_crs or not swir_source.transform.almost_equals(
            scl_grid_transform
        ):
            raise ValueError("Sentinel-2 B11 and SCL grids are not aligned as expected.")
        swir = swir_source.read(1, window=window).astype(np.float32)
        swir_nodata = swir_source.nodata

    green = np.zeros(scl.shape, dtype=np.float32)
    with rasterio.open(item.assets["B03"].href) as green_source:
        reproject(
            rasterio.band(green_source, 1),
            green,
            src_transform=green_source.transform,
            src_crs=green_source.crs,
            src_nodata=green_source.nodata,
            dst_transform=local_transform,
            dst_crs=scl_crs,
            dst_nodata=0,
            resampling=Resampling.average,
        )

    region = geometry_mask(
        [mapping(Point(x, y).buffer(OPTICAL_RADIUS_M))],
        out_shape=scl.shape,
        transform=local_transform,
        invert=True,
    )
    scl_valid = np.ones(scl.shape, dtype=bool) if scl_nodata is None else scl != scl_nodata
    clear = region & scl_valid & np.isin(scl, CLEAR_SCL_CLASSES)
    reflectance_valid = clear & (green > 0) & (swir > 0)
    if swir_nodata is not None:
        reflectance_valid &= swir != swir_nodata

    denominator = green + swir
    mndwi = np.full(scl.shape, np.nan, dtype=np.float32)
    np.divide(green - swir, denominator, out=mndwi, where=reflectance_valid & (denominator != 0))
    if not region.any():
        raise ValueError("Optical support circle contains no pixels.")
    if not reflectance_valid.any():
        positive_fraction = float("nan")
        scl_water_fraction = float("nan")
    else:
        positive_fraction = float(np.mean(mndwi[reflectance_valid] > 0))
        scl_water_fraction = float(np.mean(scl[reflectance_valid] == 6))

    center_column, center_row = (~local_transform) * (x, y)
    center_column, center_row = int(np.floor(center_column)), int(np.floor(center_row))
    mndwi_at_site = float(mndwi[center_row, center_column])
    clear_fraction = float(clear.sum() / region.sum())
    return {
        "site": name,
        "s2_mndwi_at_site": mndwi_at_site,
        "s2_mndwi_positive_fraction_150m": positive_fraction,
        "s2_scl_water_fraction_150m": scl_water_fraction,
        "s2_clear_fraction_150m": clear_fraction,
    }


def locate_pixel(source, lonlat):
    x, y = transform_coords("EPSG:4326", source.crs, [lonlat[0]], [lonlat[1]])
    column, row = (~source.transform) * (x[0], y[0])
    return int(np.floor(row)), int(np.floor(column))


def radar_site_metrics(mask_path, site, original_seeds):
    name, longitude, latitude = site
    with rasterio.open(mask_path) as source:
        mask = source.read(1) == 1
        labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
        base_component_ids = set()
        for seed in original_seeds:
            row, column = locate_pixel(source, seed)
            if 0 <= row < labels.shape[0] and 0 <= column < labels.shape[1]:
                component_id = int(labels[row, column])
                if component_id:
                    base_component_ids.add(component_id)
        base_water = np.isin(labels, list(base_component_ids))
        row, column = locate_pixel(source, (longitude, latitude))
        if not (0 <= row < labels.shape[0] and 0 <= column < labels.shape[1]):
            raise ValueError(f"{name} test point falls outside the saved SAR mask.")
        component_id = int(labels[row, column])
        seed_active = component_id != 0
        pixel_area_m2 = abs(source.transform.a * source.transform.e)
        if not seed_active:
            added_pixels = 0
            distance_m = None
            component_pixels = 0
            connected_to_original = False
        else:
            component = labels == component_id
            connected_to_original = component_id in base_component_ids
            component_pixels = int(component.sum())
            added_pixels = 0 if connected_to_original else component_pixels
            if connected_to_original:
                distance_m = 0.0
            elif base_water.any():
                distance = ndimage.distance_transform_edt(
                    ~base_water,
                    sampling=(abs(source.transform.e), abs(source.transform.a)),
                )
                distance_m = float(distance[component].min())
            else:
                distance_m = None

    return {
        "site": name,
        "sar_seed_active": seed_active,
        "sar_component_pixels": component_pixels,
        "sar_added_area_km2": added_pixels * pixel_area_m2 / 1_000_000,
        "sar_component_connected_to_original_seed": connected_to_original,
        "distance_to_original_seed_water_m": distance_m,
        "local_support_40m_prediction": local_support_prediction(
            seed_active, distance_m, LOCAL_SUPPORT_RADIUS_M
        ),
    }


def match_gauge(gauge, sar_date):
    target_date = pd.Timestamp(sar_date)
    differences = (gauge["date"] - target_date).abs()
    nearest_index = differences.idxmin()
    if differences.loc[nearest_index] > pd.Timedelta(days=1):
        raise ValueError(f"No CDEC storage observation within one day of {sar_date}.")
    return gauge.loc[nearest_index]


def load_holdout_scene(case, aoi, gauge, catalog, original_seeds, diagnostic_distance_m):
    sar_items = pipeline.search_scenes(aoi, case["sar_date"], case["sar_date"])
    sar_item = next((item for item in sar_items if item.id == case["s1_scene_id"]), None)
    if sar_item is None:
        raise RuntimeError(f"Could not retrieve frozen Sentinel-1 scene {case['s1_scene_id']}.")

    longitude_values = [site[1] for site in SITES]
    latitude_values = [site[2] for site in SITES]
    search_bounds = box(
        min(longitude_values) - 0.01,
        min(latitude_values) - 0.01,
        max(longitude_values) + 0.01,
        max(latitude_values) + 0.01,
    )
    s2_start = (pd.Timestamp(case["sar_date"]) - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    s2_end = (pd.Timestamp(case["sar_date"]) + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    optical_items = catalog.search(
        collections=["sentinel-2-l2a"],
        intersects=search_bounds.__geo_interface__,
        datetime=f"{s2_start}/{s2_end}",
        max_items=50,
    ).items()
    s2_item = next((item for item in optical_items if item.id == case["s2_scene_id"]), None)
    if s2_item is None:
        raise RuntimeError(f"Could not retrieve frozen Sentinel-2 scene {case['s2_scene_id']}.")

    gauge_row = match_gauge(gauge, case["sar_date"])
    scene_date = pd.Timestamp(sar_item.datetime)
    if scene_date.tzinfo is not None:
        scene_date = scene_date.tz_localize(None)
    selection = {
        "target": case["target"],
        "target_storage_af": float(gauge_row["storage_af"]),
        "item": sar_item,
        "scene_id": sar_item.id,
        "acquired_utc": pd.Timestamp(sar_item.datetime).isoformat(),
        "scene_date": scene_date.normalize(),
        "gauge_date": pd.Timestamp(gauge_row["date"]),
        "gauge_storage_af": float(gauge_row["storage_af"]),
        "orbit_direction": sar_item.properties.get("sat:orbit_state", "unknown"),
        "relative_orbit": int(sar_item.properties.get("sat:relative_orbit", -1)),
    }

    test_seeds = [(site[1], site[2]) for site in SITES]
    all_seeds = [*original_seeds, *test_seeds]
    result, _ = pipeline.process_otsu_scene(
        selection,
        aoi,
        all_seeds,
        diagnostic_distance_m,
    )
    rows = []
    for site in SITES:
        optical = optical_site_metrics(s2_item, site)
        radar = radar_site_metrics(result["mask_path"], site, original_seeds)
        reference_label = classify_optical_support(
            optical["s2_mndwi_positive_fraction_150m"],
            optical["s2_scl_water_fraction_150m"],
            optical["s2_clear_fraction_150m"],
            (
                pd.Timestamp(s2_item.datetime).tz_localize(None).normalize()
                - scene_date.normalize()
            ).days,
        )
        rows.append(
            {
                "case": case["target"],
                "sampling_group": case.get("sampling_group", "storage_stratified_holdout"),
                "storage_percentile_target": case["storage_percentile_target"],
                "storage_percentile": case["storage_percentile"],
                "sar_date": case["sar_date"],
                "s1_scene_id": sar_item.id,
                "gauge_storage_af": selection["gauge_storage_af"],
                "orbit_direction": selection["orbit_direction"],
                "relative_orbit": selection["relative_orbit"],
                "s2_date": pd.Timestamp(s2_item.datetime).strftime("%Y-%m-%d"),
                "s2_scene_id": s2_item.id,
                "s2_scene_cloud_percent": s2_item.properties.get("eo:cloud_cover"),
                "s2_offset_days": (
                    pd.Timestamp(s2_item.datetime).tz_localize(None).normalize()
                    - scene_date.normalize()
                ).days,
                "site_lon": site[1],
                "site_lat": site[2],
                **optical,
                "reference_label": reference_label,
                "reference_basis": "Sentinel-2 local MNDWI/SCL support heuristic; not ground truth",
                **radar,
                "mask_path": result["mask_path"].replace("\\", "/"),
            }
        )
    print(
        f"{case['target']} {case['sar_date']} storage {selection['gauge_storage_af']:,.0f} AF: "
        + "; ".join(
            f"{row['site']}={row['reference_label']}, "
            f"active={row['sar_seed_active']}, "
            f"distance={row['distance_to_original_seed_water_m']}m, "
            f"40m={row['local_support_40m_prediction']}"
            for row in rows
        ),
        flush=True,
    )
    return rows


def print_metrics(rows):
    for group in ("storage_stratified_holdout", "positive_enrichment"):
        for site_name in (site[0] for site in SITES):
            decisive = [
                row
                for row in rows
                if row["sampling_group"] == group
                and row["site"] == site_name
                and row["reference_label"] != "ambiguous"
            ]
            labels = [row["reference_label"] == "water_supported" for row in decisive]
            predictions = [row["local_support_40m_prediction"] for row in decisive]
            static_predictions = [row["sar_seed_active"] for row in decisive]
            metrics = binary_metrics(labels, predictions)
            static_metrics = binary_metrics(labels, static_predictions)
            sensitivity = (
                f"{metrics['true_positive'] / (metrics['true_positive'] + metrics['false_negative']):.2f}"
                if metrics["true_positive"] + metrics["false_negative"]
                else "n/a"
            )
            specificity = (
                f"{metrics['true_negative'] / (metrics['true_negative'] + metrics['false_positive']):.2f}"
                if metrics["true_negative"] + metrics["false_positive"]
                else "n/a"
            )
            print(
                f"{group} {site_name}: {len(decisive)} decisive, "
                f"40 m rule sensitivity={sensitivity} specificity={specificity} "
                f"(TP={metrics['true_positive']}, FP={metrics['false_positive']}, "
                f"TN={metrics['true_negative']}, FN={metrics['false_negative']}); "
                f"static-seed TP={static_metrics['true_positive']} "
                f"FP={static_metrics['false_positive']} TN={static_metrics['true_negative']} "
                f"FN={static_metrics['false_negative']}.",
                flush=True,
            )


def write_checkpoint(rows):
    temporary_path = OUTPUT_PATH.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temporary_path, index=False)
    temporary_path.replace(OUTPUT_PATH)


def main():
    aoi = pipeline.load_aoi(pipeline.AOI_PATH)
    gauge = pipeline.cdec_daily("SHA", start="2019-01-01")
    gauge["date"] = pd.to_datetime(gauge["date"]).dt.normalize()
    original_seeds = pipeline.load_connected_water_seeds(pipeline.RESERVOIR_CONFIG_PATH)
    diagnostic_distance_m = pipeline.load_diagnostic_max_distance(pipeline.RESERVOIR_CONFIG_PATH)
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=pc.sign_inplace,
    )
    results = pd.read_csv(OUTPUT_PATH).to_dict("records") if OUTPUT_PATH.exists() else []
    cases_by_target = {case["target"]: case for case in HOLDOUT_CASES}
    for row in results:
        case = cases_by_target[row["case"]]
        if pd.isna(row.get("sampling_group")):
            row["sampling_group"] = case.get("sampling_group", "storage_stratified_holdout")
        if pd.isna(row.get("storage_percentile")):
            row["storage_percentile"] = case["storage_percentile"]
    if results:
        write_checkpoint(results)
    for case in HOLDOUT_CASES:
        saved = [row for row in results if row["case"] == case["target"]]
        if len(saved) == len(SITES) and {row["s1_scene_id"] for row in saved} == {
            case["s1_scene_id"]
        }:
            print(f"Skipping completed {case['target']} checkpoint.", flush=True)
            continue
        results = [row for row in results if row["case"] != case["target"]]
        rows = load_holdout_scene(case, aoi, gauge, catalog, original_seeds, diagnostic_distance_m)
        results.extend(rows)
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        write_checkpoint(results)

    print(f"Saved independent holdout benchmark to {OUTPUT_PATH.relative_to(ROOT)}.", flush=True)
    print_metrics(results)


if __name__ == "__main__":
    main()
