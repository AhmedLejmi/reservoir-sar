import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
import yaml
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.warp import transform as transform_coords
from rasterio.warp import transform_bounds, transform_geom
from rasterio.windows import Window
from shapely.geometry import shape
from shapely.ops import unary_union

from reservoir_sar.baseline import (
    nearby_water_mask,
    otsu_threshold_from_histogram,
    retain_seed_connected_water,
    significant_removed_candidate_mask,
    water_area_km2,
    water_component_diagnostics,
)
from reservoir_sar.hydrology import aggregate_daily_gauge

ROOT = Path(__file__).resolve().parents[1]
AOI_PATH = ROOT / "config" / "aoi" / "shasta.geojson"
INVENTORY_PATH = ROOT / "data" / "processed" / "shasta_scene_inventory.csv"
RADAR_PLOT_PATH = ROOT / "data" / "processed" / "shasta_radar_preview.png"
GAUGE_PLOT_PATH = ROOT / "data" / "processed" / "shasta_gauge_storage.png"
BASELINE_PATH = ROOT / "data" / "processed" / "shasta_otsu_baseline.csv"
COMPONENT_DIAGNOSTICS_PATH = ROOT / "data" / "processed" / "shasta_otsu_components.csv"
MASK_DIR = ROOT / "data" / "processed" / "shasta_otsu_masks"
RESERVOIR_CONFIG_PATH = ROOT / "config" / "reservoirs.yaml"
START_DATE = "2019-01-01"
MIN_DIAGNOSTIC_COMPONENT_PIXELS = 100
MIN_HIGHLIGHT_COMPONENT_PIXELS = 500


def load_aoi(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("type") == "FeatureCollection":
        features = payload.get("features", [])
    elif payload.get("type") == "Feature":
        features = [payload]
    else:
        raise ValueError(f"{path} must contain a GeoJSON Feature or FeatureCollection.")

    if not features:
        raise ValueError(f"{path} contains no GeoJSON features.")

    geometries = []
    for feature in features:
        geometry = feature.get("geometry")
        if not geometry:
            raise ValueError(f"A feature in {path} has no geometry.")
        geometries.append(shape(geometry))

    aoi = unary_union(geometries)
    if aoi.is_empty or not aoi.is_valid:
        raise ValueError(f"The boundary in {path} is empty or invalid.")
    return aoi


def load_connected_water_seeds(path):
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    coordinates = config["reservoirs"]["shasta"]["area_of_interest"]["connected_water_seeds_lonlat"]
    if not coordinates or any(len(point) != 2 for point in coordinates):
        raise ValueError("Connected-water seeds must be [longitude, latitude] coordinate pairs.")
    return [(float(point[0]), float(point[1])) for point in coordinates]


def load_diagnostic_max_distance(path):
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    distance_m = float(
        config["reservoirs"]["shasta"]["area_of_interest"]["diagnostic_max_distance_m"]
    )
    if distance_m < 0:
        raise ValueError("Diagnostic maximum distance must be non-negative.")
    return distance_m


def cdec_daily(station, sensor=15, start="2019-01-01", end=None):
    if end is None:
        end = pd.Timestamp.now().strftime("%Y-%m-%d")

    url = (
        "https://cdec.water.ca.gov/dynamicapp/req/CSVDataServlet"
        f"?Stations={station}&SensorNums={sensor}&dur_code=D&Start={start}&End={end}"
    )
    df = pd.read_csv(url, na_values=["---"])
    df.columns = [column.strip().lower().replace(" ", "_") for column in df.columns]
    print(df.head())

    date_columns = [column for column in df.columns if "obs" in column]
    if not date_columns:
        raise ValueError(f"CDEC response has no observation-date column: {list(df.columns)}")
    if "value" not in df.columns:
        raise ValueError(f"CDEC response has no value column: {list(df.columns)}")

    value_column = {15: "storage_af", 6: "elevation_ft"}.get(sensor, "value")
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df[date_columns[0]], errors="coerce").dt.normalize(),
            value_column: pd.to_numeric(df["value"], errors="coerce"),
        }
    )
    return aggregate_daily_gauge(out, value_column=value_column)


def search_scenes(aoi, start_date, end_date):
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=pc.sign_inplace,
    )
    search = catalog.search(
        collections=["sentinel-1-rtc"],
        intersects=aoi.__geo_interface__,
        datetime=f"{start_date}/{end_date}",
    )
    items = list(search.items())

    def acquisition_time(item):
        if item.datetime is None:
            return pd.Timestamp.min.tz_localize("UTC")
        timestamp = pd.Timestamp(item.datetime)
        if timestamp.tzinfo is None:
            return timestamp.tz_localize("UTC")
        return timestamp.tz_convert("UTC")

    items.sort(key=acquisition_time)
    return items


def save_and_print_inventory(items):
    if not items:
        raise RuntimeError(
            "No Sentinel-1 scenes were found for the Shasta boundary and requested dates."
        )

    inventory = pd.DataFrame(
        [
            {
                "scene_id": item.id,
                "acquired_utc": item.datetime.isoformat() if item.datetime else None,
                "orbit_direction": item.properties.get("sat:orbit_state", "unknown"),
                "relative_orbit": item.properties.get("sat:relative_orbit"),
                "platform": item.properties.get("platform", "unknown"),
            }
            for item in items
        ]
    )
    inventory["orbit_direction"] = inventory["orbit_direction"].fillna("unknown")
    INVENTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(INVENTORY_PATH, index=False)

    inventory["month"] = pd.to_datetime(inventory["acquired_utc"], utc=True).dt.strftime("%Y-%m")
    monthly_counts = inventory.groupby(["month", "orbit_direction"]).size().unstack(fill_value=0)

    print(
        f"Found {len(inventory)} scenes from {inventory['month'].min()} to {inventory['month'].max()}."
    )
    print("\nScene counts by month and orbit direction:")
    print(monthly_counts.to_string())
    print(f"\nSaved scene details to {INVENTORY_PATH.relative_to(ROOT)}.")


def read_preview_band(item, band, aoi):
    with rasterio.open(item.assets[band].href) as source:
        if source.crs is None:
            raise RuntimeError(f"Scene {item.id} band {band} has no coordinate reference system.")

        projected_bounds = transform_bounds("EPSG:4326", source.crs, *aoi.bounds)
        inverse_transform = ~source.transform
        pixel_corners = [
            inverse_transform * (x, y)
            for x in (projected_bounds[0], projected_bounds[2])
            for y in (projected_bounds[1], projected_bounds[3])
        ]
        column_start = max(0, int(np.floor(min(point[0] for point in pixel_corners))))
        row_start = max(0, int(np.floor(min(point[1] for point in pixel_corners))))
        column_stop = min(source.width, int(np.ceil(max(point[0] for point in pixel_corners))))
        row_stop = min(source.height, int(np.ceil(max(point[1] for point in pixel_corners))))
        if column_start >= column_stop or row_start >= row_stop:
            raise RuntimeError(f"Scene {item.id} band {band} does not overlap the Shasta boundary.")

        height = row_stop - row_start
        width = column_stop - column_start
        scale = min(1.0, 1800 / max(height, width))
        preview_shape = (max(1, round(height * scale)), max(1, round(width * scale)))
        pixels = source.read(
            1,
            window=((row_start, row_stop), (column_start, column_stop)),
            out_shape=preview_shape,
            resampling=Resampling.average,
            masked=True,
        )
        projected_aoi = shape(transform_geom("EPSG:4326", source.crs, aoi.__geo_interface__))
        map_corners = [
            source.transform * (column, row)
            for column in (column_start, column_stop)
            for row in (row_start, row_stop)
        ]
        extent = (
            min(point[0] for point in map_corners),
            max(point[0] for point in map_corners),
            min(point[1] for point in map_corners),
            max(point[1] for point in map_corners),
        )

    return pixels, extent, projected_aoi


def grayscale_preview(pixels):
    linear_backscatter = np.ma.masked_less_equal(pixels, 0)
    backscatter_db = 10 * np.ma.log10(linear_backscatter)
    normalized = np.clip((backscatter_db.filled(-30.0) + 30.0) / 25.0, 0.0, 1.0)
    grayscale = np.asarray(normalized * 255, dtype=np.uint8)
    return Image.fromarray(grayscale).convert("RGB")


def draw_aoi_outline(image, geometry, extent):
    left, right, bottom, top = extent
    x_span = max(right - left, 1e-12)
    y_span = max(top - bottom, 1e-12)

    def to_pixel(x, y):
        column = round((x - left) / x_span * (image.width - 1))
        row = round((top - y) / y_span * (image.height - 1))
        return column, row

    polygons = [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)
    draw = ImageDraw.Draw(image)
    for polygon in polygons:
        outline = [to_pixel(x, y) for x, y in polygon.exterior.coords]
        draw.line(outline, fill=(0, 255, 255), width=2)


def plot_scene(items, aoi):
    bands = ("vv", "vh")
    sample = next(
        (
            item
            for item in reversed(items)
            if item.datetime and all(band in item.assets for band in bands)
        ),
        None,
    )
    if sample is None:
        raise RuntimeError("No matching scene with both VV and VH bands was found to plot.")

    previews = []
    titles = (
        "VV: vertical transmit/receive",
        "VH: vertical transmit, horizontal receive",
    )
    for band in bands:
        pixels, extent, projected_aoi = read_preview_band(sample, band, aoi)
        preview = grayscale_preview(pixels)
        draw_aoi_outline(preview, projected_aoi, extent)
        previews.append(preview)

    acquisition_date = sample.datetime.strftime("%Y-%m-%d")
    orbit = sample.properties.get("sat:orbit_state", "unknown")
    print(f"\nPlotting scene {sample.id}, acquired {acquisition_date}, {orbit} orbit.")
    panel_width, panel_height = previews[0].size
    padding = 24
    header_height = 72
    panel_gap = 24
    canvas_width = padding * 2 + panel_width * 2 + panel_gap
    canvas_height = header_height + panel_height + padding + 24
    canvas = Image.new("RGB", (canvas_width, canvas_height), (248, 249, 250))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text(
        (padding, 16),
        f"Shasta Lake Sentinel-1 | {acquisition_date} | {orbit} orbit",
        fill=(24, 35, 44),
        font=font,
    )
    for index, (preview, title) in enumerate(zip(previews, titles)):
        x = padding + index * (panel_width + panel_gap)
        draw.rectangle((x, 46, x + panel_width, 68), fill=(37, 52, 63))
        draw.text((x + 8, 51), title, fill=(255, 255, 255), font=font)
        canvas.paste(preview, (x, header_height))
    draw.text(
        (padding, header_height + panel_height + 6),
        "Backscatter: black = -30 dB, white = -5 dB; cyan = processing boundary",
        fill=(40, 50, 58),
        font=font,
    )
    print(f"Saving radar preview to {RADAR_PLOT_PATH.relative_to(ROOT)}.", flush=True)
    canvas.save(RADAR_PLOT_PATH, format="PNG")
    print(f"Saved radar preview to {RADAR_PLOT_PATH.relative_to(ROOT)}.")


def save_gauge_chart(gauge, station):
    width, height = 1400, 700
    left, right, top, bottom = 110, width - 40, 80, height - 80
    values = gauge["storage_af"].to_numpy(dtype=float)
    timestamps = pd.to_datetime(gauge["date"]).astype("int64").to_numpy()
    value_min, value_max = float(values.min()), float(values.max())
    time_min, time_max = int(timestamps.min()), int(timestamps.max())
    value_span = max(value_max - value_min, 1.0)
    time_span = max(time_max - time_min, 1)
    chart_width, chart_height = right - left, bottom - top

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text((left, 24), f"{station} daily reservoir storage", fill=(24, 35, 44), font=font)
    draw.text((left, 46), "Storage (acre-feet)", fill=(55, 65, 72), font=font)

    for fraction in np.linspace(0.0, 1.0, 6):
        y = round(bottom - fraction * chart_height)
        value = value_min + fraction * value_span
        draw.line((left, y, right, y), fill=(224, 229, 232), width=1)
        draw.text((8, y - 5), f"{value:,.0f}", fill=(55, 65, 72), font=font)

    points = [
        (
            round(left + (int(timestamp) - time_min) / time_span * chart_width),
            round(bottom - (value - value_min) / value_span * chart_height),
        )
        for timestamp, value in zip(timestamps, values)
    ]
    draw.line(points, fill=(0, 105, 145), width=2)
    draw.line((left, top, left, bottom, right, bottom), fill=(55, 65, 72), width=1)

    for index in np.linspace(0, len(gauge) - 1, 5, dtype=int):
        x = points[index][0]
        label = pd.Timestamp(gauge.iloc[index]["date"]).strftime("%Y-%m")
        draw.text((x - 22, bottom + 12), label, fill=(55, 65, 72), font=font)

    draw.text((right - 28, height - 24), "Date", fill=(55, 65, 72), font=font)
    print(f"Saving gauge plot to {GAUGE_PLOT_PATH.relative_to(ROOT)}.", flush=True)
    image.save(GAUGE_PLOT_PATH, format="PNG")
    print(f"Saved gauge plot to {GAUGE_PLOT_PATH.relative_to(ROOT)}.")


def select_scenes_by_storage(items, gauge):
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
        raise RuntimeError("No Sentinel-1 scenes with a VH band are available for selection.")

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
    if matched.empty:
        raise RuntimeError("No Sentinel-1 scenes could be matched to gauge storage within one day.")

    target_storage = gauge["storage_af"].quantile([0.1, 0.5, 0.9])
    selected = []
    used_dates = set()
    for label, quantile in (("low", 0.1), ("mid", 0.5), ("high", 0.9)):
        available = matched.loc[~matched["scene_date"].isin(used_dates)].copy()
        if available.empty:
            raise RuntimeError(f"Could not select a distinct scene for the {label}-storage target.")
        available["storage_distance"] = (
            available["storage_af"] - target_storage.loc[quantile]
        ).abs()
        chosen = available.sort_values(["storage_distance", "scene_date", "scene_id"]).iloc[0]
        used_dates.add(chosen["scene_date"])
        selected.append(
            {
                "target": label,
                "target_storage_af": float(target_storage.loc[quantile]),
                "item": chosen["item"],
                "acquired_utc": chosen["acquired_utc"],
                "scene_date": chosen["scene_date"],
                "gauge_date": chosen["date"],
                "gauge_storage_af": float(chosen["storage_af"]),
                "orbit_direction": chosen["orbit_direction"],
                "relative_orbit": chosen["relative_orbit"],
            }
        )
    return selected


def scene_window(source, aoi):
    projected_bounds = transform_bounds("EPSG:4326", source.crs, *aoi.bounds)
    inverse_transform = ~source.transform
    pixel_corners = [
        inverse_transform * (x, y)
        for x in (projected_bounds[0], projected_bounds[2])
        for y in (projected_bounds[1], projected_bounds[3])
    ]
    column_start = max(0, int(np.floor(min(point[0] for point in pixel_corners))))
    row_start = max(0, int(np.floor(min(point[1] for point in pixel_corners))))
    column_stop = min(source.width, int(np.ceil(max(point[0] for point in pixel_corners))))
    row_stop = min(source.height, int(np.ceil(max(point[1] for point in pixel_corners))))
    if column_start >= column_stop or row_start >= row_stop:
        raise RuntimeError("The scene's VH raster does not overlap the Shasta boundary.")

    window = Window(
        column_start,
        row_start,
        column_stop - column_start,
        row_stop - row_start,
    )
    projected_aoi = shape(transform_geom("EPSG:4326", source.crs, aoi.__geo_interface__))
    return window, projected_aoi


def read_valid_pixels(source, window, projected_aoi):
    values = source.read(1, window=window, masked=True)
    data = np.asarray(values.data, dtype=np.float32)
    inside_aoi = geometry_mask(
        [projected_aoi.__geo_interface__],
        out_shape=data.shape,
        transform=source.window_transform(window),
        invert=True,
    )
    valid = inside_aoi & ~np.ma.getmaskarray(values) & np.isfinite(data) & (data > 0)
    backscatter_db = np.full(data.shape, np.nan, dtype=np.float32)
    np.log10(data, out=backscatter_db, where=valid)
    backscatter_db[valid] *= 10
    return inside_aoi, valid, backscatter_db


def save_baseline_preview(
    item, window, projected_aoi, mask_path, raw_water, removed_candidates, result
):
    max_dimension = 1200
    scale = min(1.0, max_dimension / max(window.width, window.height))
    preview_shape = (
        max(1, round(window.height * scale)),
        max(1, round(window.width * scale)),
    )
    with rasterio.open(item.assets["vh"].href) as source:
        vh_pixels = source.read(
            1,
            window=window,
            out_shape=preview_shape,
            resampling=Resampling.average,
            masked=True,
        )
        transform = source.window_transform(window)
        corners = [
            transform * (column, row)
            for column, row in (
                (0, 0),
                (window.width, 0),
                (0, window.height),
                (window.width, window.height),
            )
        ]
        extent = (
            min(point[0] for point in corners),
            max(point[0] for point in corners),
            min(point[1] for point in corners),
            max(point[1] for point in corners),
        )

    with rasterio.open(mask_path) as mask_source:
        mask_values = mask_source.read(
            1,
            out_shape=preview_shape,
            resampling=Resampling.nearest,
            masked=True,
        ).filled(255)

    vh_image = grayscale_preview(vh_pixels)
    draw_aoi_outline(vh_image, projected_aoi, extent)
    raw_mask_preview = Image.fromarray((raw_water * 255).astype(np.uint8)).resize(
        (preview_shape[1], preview_shape[0]),
        resample=Image.Resampling.NEAREST,
    )
    raw_mask_image = Image.new("RGB", raw_mask_preview.size, (24, 24, 24))
    raw_mask_image.paste((245, 245, 245), mask=raw_mask_preview)
    removed_preview = Image.fromarray((removed_candidates * 255).astype(np.uint8)).resize(
        (preview_shape[1], preview_shape[0]),
        resample=Image.Resampling.NEAREST,
    )
    removed_image = Image.new("RGB", removed_preview.size, (24, 24, 24))
    removed_image.paste((255, 205, 0), mask=removed_preview)
    mask_gray = np.where(mask_values == 255, 100, np.where(mask_values == 1, 245, 24))
    mask_image = Image.fromarray(mask_gray.astype(np.uint8)).convert("RGB")
    overlay_array = np.asarray(vh_image).copy()
    water_pixels = mask_values == 1
    overlay_array[water_pixels] = (
        overlay_array[water_pixels] * 0.4 + np.array([255, 55, 45]) * 0.6
    ).astype(np.uint8)
    overlay = Image.fromarray(overlay_array)
    draw_aoi_outline(overlay, projected_aoi, extent)

    panels = (
        (vh_image, "VH backscatter"),
        (raw_mask_image, "Raw Otsu candidates"),
        (removed_image, "Removed by connectivity"),
        (mask_image, "Seed-connected water"),
        (overlay, "Filtered overlay"),
    )
    panel_width, panel_height = vh_image.size
    padding, header_height, gap = 20, 72, 16
    canvas = Image.new(
        "RGB",
        (
            padding * 2 + panel_width * len(panels) + gap * (len(panels) - 1),
            header_height + panel_height + 24,
        ),
        (248, 249, 250),
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    scene_date = pd.Timestamp(item.datetime).strftime("%Y-%m-%d")
    draw.text(
        (padding, 16),
        f"Shasta {result['target']} storage | {scene_date} | VH threshold {result['threshold_db']:.2f} dB",
        fill=(24, 35, 44),
        font=font,
    )
    for index, (panel, title) in enumerate(panels):
        x = padding + index * (panel_width + gap)
        draw.rectangle((x, 46, x + panel_width, 68), fill=(37, 52, 63))
        draw.text((x + 8, 51), title, fill=(255, 255, 255), font=font)
        canvas.paste(panel, (x, header_height))

    preview_path = mask_path.with_name(mask_path.stem.replace("_water", "_qa") + ".png")
    canvas.save(preview_path, format="PNG")
    return preview_path


def process_otsu_scene(
    selection, aoi, seed_lonlats, diagnostic_max_distance_m, comparison_seed_index=None
):
    item = selection["item"]
    scene_date = pd.Timestamp(item.datetime).strftime("%Y%m%d")
    mask_name = f"{selection['target']}_{scene_date}_{item.id}_water.tif"
    mask_path = MASK_DIR / mask_name
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Processing {selection['target']} scene {item.id} for {scene_date}.", flush=True)
    histogram_edges = np.linspace(-60, 10, 257)

    with rasterio.open(item.assets["vh"].href) as source:
        if source.crs is None or not source.crs.is_projected:
            raise RuntimeError(
                f"Scene {item.id} does not use a projected CRS for area measurement."
            )
        window, projected_aoi = scene_window(source, aoi)
        print(
            f"Reading full-resolution AOI window {int(window.width)} x "
            f"{int(window.height)} pixels.",
            flush=True,
        )
        transform = source.window_transform(window)
        pixel_area_m2 = abs(transform.a * transform.e - transform.b * transform.d)
        if pixel_area_m2 <= 0:
            raise RuntimeError(f"Scene {item.id} has an invalid pixel area.")

        inside_aoi, valid, backscatter_db = read_valid_pixels(source, window, projected_aoi)
        aoi_pixel_count = int(inside_aoi.sum())
        valid_pixel_count = int(valid.sum())
        histogram = np.histogram(backscatter_db[valid], bins=histogram_edges)[0]
        threshold_db = otsu_threshold_from_histogram(histogram, histogram_edges)
        print(f"Computed VH Otsu threshold: {threshold_db:.2f} dB.", flush=True)
        seed_pixels = []
        for seed_lon, seed_lat in seed_lonlats:
            seed_x, seed_y = transform_coords("EPSG:4326", source.crs, [seed_lon], [seed_lat])
            seed_column, seed_row = (~source.transform) * (seed_x[0], seed_y[0])
            seed_row = int(np.floor(seed_row)) - int(window.row_off)
            seed_column = int(np.floor(seed_column)) - int(window.col_off)
            seed_pixels.append((seed_row, seed_column))
        profile = source.profile.copy()
        profile.update(
            driver="GTiff",
            width=int(window.width),
            height=int(window.height),
            count=1,
            dtype="uint8",
            crs=source.crs,
            transform=transform,
            nodata=255,
            compress="deflate",
            tiled=True,
            blockxsize=256,
            blockysize=256,
        )
        raw_water = valid & (backscatter_db <= threshold_db)
        connected_water, active_seed_count = retain_seed_connected_water(raw_water, seed_pixels)
        seed_active_flags = [bool(raw_water[row, column]) for row, column in seed_pixels]
        comparison_seed_pixel_count = None
        if comparison_seed_index is not None:
            if not 0 <= comparison_seed_index < len(seed_pixels):
                raise ValueError("Comparison seed index is outside the configured seed list.")
            other_seed_pixels = [
                point for index, point in enumerate(seed_pixels) if index != comparison_seed_index
            ]
            active_other_seeds = [
                point for point in other_seed_pixels if raw_water[point[0], point[1]]
            ]
            if active_other_seeds:
                connected_without_comparison_seed, _ = retain_seed_connected_water(
                    raw_water, other_seed_pixels
                )
            else:
                connected_without_comparison_seed = np.zeros_like(raw_water)
            comparison_seed_pixel_count = int(
                np.count_nonzero(connected_water & ~connected_without_comparison_seed)
            )
        diagnostic_eligible = nearby_water_mask(
            connected_water, diagnostic_max_distance_m / np.sqrt(pixel_area_m2)
        )
        removed_candidates = significant_removed_candidate_mask(
            raw_water, connected_water, MIN_HIGHLIGHT_COMPONENT_PIXELS, diagnostic_eligible
        )
        component_diagnostics = water_component_diagnostics(
            raw_water, connected_water, pixel_area_m2, diagnostic_eligible
        )
        component_diagnostics = [
            component
            for component in component_diagnostics
            if component["pixel_count"] >= MIN_DIAGNOSTIC_COMPONENT_PIXELS
        ]
        for component in component_diagnostics:
            component["x_center"], component["y_center"] = transform * (
                component["column_center"],
                component["row_center"],
            )
        mask_data = np.full(valid.shape, 255, dtype=np.uint8)
        mask_data[valid] = 0
        mask_data[connected_water] = 1
        raw_water_pixel_count = int(raw_water.sum())
        water_pixel_count = int(connected_water.sum())
        with rasterio.open(mask_path, "w", **profile) as mask_output:
            mask_output.write(mask_data, 1)
            print(f"Wrote full-resolution mask to {mask_path.relative_to(ROOT)}.", flush=True)

    valid_fraction = valid_pixel_count / aoi_pixel_count if aoi_pixel_count else 0.0
    result = {
        "target": selection["target"],
        "target_storage_af": selection["target_storage_af"],
        "scene_id": item.id,
        "acquired_utc": selection["acquired_utc"],
        "gauge_date": selection["gauge_date"].strftime("%Y-%m-%d"),
        "gauge_storage_af": selection["gauge_storage_af"],
        "orbit_direction": selection["orbit_direction"],
        "relative_orbit": selection["relative_orbit"],
        "threshold_db": threshold_db,
        "seed_count": len(seed_lonlats),
        "active_seed_count": active_seed_count,
        "seed_active_flags": ";".join("1" if active else "0" for active in seed_active_flags),
        "seed_coordinates_lonlat": ";".join(
            f"{longitude:.6f},{latitude:.6f}" for longitude, latitude in seed_lonlats
        ),
        "aoi_pixel_count": aoi_pixel_count,
        "valid_pixel_count": valid_pixel_count,
        "valid_fraction": valid_fraction,
        "otsu_candidate_pixel_count": raw_water_pixel_count,
        "water_pixel_count": water_pixel_count,
        "removed_disconnected_pixel_count": raw_water_pixel_count - water_pixel_count,
        "pixel_area_m2": pixel_area_m2,
        "water_area_km2": water_area_km2(water_pixel_count, pixel_area_m2),
        "qc_flag": "pass" if valid_fraction >= 0.95 else "low_valid_fraction",
        "mask_path": str(mask_path.relative_to(ROOT)),
    }
    if comparison_seed_index is not None:
        result["comparison_seed_active"] = seed_active_flags[comparison_seed_index]
        result["comparison_seed_added_pixel_count"] = comparison_seed_pixel_count
        result["comparison_seed_added_area_km2"] = water_area_km2(
            comparison_seed_pixel_count, pixel_area_m2
        )
    print("Creating downsampled QA composite.", flush=True)
    preview_path = save_baseline_preview(
        item, window, projected_aoi, mask_path, raw_water, removed_candidates, result
    )
    result["preview_path"] = str(preview_path.relative_to(ROOT))
    print(
        f"{result['target']}: {result['acquired_utc']} | {result['orbit_direction']} "
        f"orbit {result['relative_orbit']} | storage {result['gauge_storage_af']:,.0f} acre-feet | "
        f"area {result['water_area_km2']:.2f} km2 | valid {valid_fraction:.1%} | "
        f"threshold {threshold_db:.2f} dB"
    )
    return result, component_diagnostics


def run_otsu_baseline(items, gauge, aoi):
    seed_lonlats = load_connected_water_seeds(RESERVOIR_CONFIG_PATH)
    diagnostic_max_distance_m = load_diagnostic_max_distance(RESERVOIR_CONFIG_PATH)
    selected = select_scenes_by_storage(items, gauge)
    print(
        f"Using {len(seed_lonlats)} main-reservoir arm seeds.",
        flush=True,
    )
    print("\nSelected scenes near the low, median, and high gauge-storage quantiles:")
    results = []
    all_component_diagnostics = []
    for selection in selected:
        print(
            f"{selection['target']}: scene {selection['scene_date']:%Y-%m-%d}, "
            f"gauge {selection['gauge_storage_af']:,.0f} acre-feet, "
            f"{selection['orbit_direction']} orbit, relative orbit "
            f"{selection['relative_orbit']}.",
            flush=True,
        )
        result, component_diagnostics = process_otsu_scene(
            selection, aoi, seed_lonlats, diagnostic_max_distance_m
        )
        results.append(result)
        for component in component_diagnostics:
            all_component_diagnostics.append(
                {
                    "target": selection["target"],
                    "scene_id": selection["item"].id,
                    "scene_date": selection["scene_date"].strftime("%Y-%m-%d"),
                    "threshold_db": result["threshold_db"],
                    **component,
                }
            )
    baseline = pd.DataFrame(results)
    baseline.to_csv(BASELINE_PATH, index=False)
    print(f"Saved baseline metrics to {BASELINE_PATH.relative_to(ROOT)}.")
    pd.DataFrame(all_component_diagnostics).to_csv(COMPONENT_DIAGNOSTICS_PATH, index=False)
    print(f"Saved component diagnostics to {COMPONENT_DIAGNOSTICS_PATH.relative_to(ROOT)}.")


def main():
    if not AOI_PATH.exists():
        raise FileNotFoundError(
            f"Shasta boundary not found at {AOI_PATH}. "
            "Generate it with scripts/create_shasta_aoi.py first."
        )

    aoi = load_aoi(AOI_PATH)
    end_date = date.today().isoformat()
    print(f"Searching the Shasta boundary from {START_DATE} through {end_date}.")

    items = search_scenes(aoi, START_DATE, end_date)
    save_and_print_inventory(items)
    plot_scene(items, aoi)

    station = "SHA"
    gauge = cdec_daily(station)
    print(f"\n{station}: {len(gauge)} daily gauge observations")
    print(gauge.head())
    save_gauge_chart(gauge, station)
    run_otsu_baseline(items, gauge, aoi)


if __name__ == "__main__":
    main()
