import json
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds, transform_geom
from shapely.geometry import shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent
AOI_PATH = ROOT / "config" / "aoi" / "shasta.geojson"
INVENTORY_PATH = ROOT / "data" / "processed" / "shasta_scene_inventory.csv"
RADAR_PLOT_PATH = ROOT / "data" / "processed" / "shasta_radar_preview.png"
GAUGE_PLOT_PATH = ROOT / "data" / "processed" / "shasta_gauge_storage.png"
START_DATE = "2019-01-01"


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
    return out.dropna(subset=["date", value_column]).sort_values("date").reset_index(drop=True)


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

    figure, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    titles = (
        "VV: vertical transmit, vertical receive",
        "VH: vertical transmit, horizontal receive",
    )
    for axis, band, title in zip(axes, bands, titles):
        pixels, extent, projected_aoi = read_preview_band(sample, band, aoi)
        linear_backscatter = np.ma.masked_less_equal(pixels, 0)
        backscatter_db = 10 * np.ma.log10(linear_backscatter)
        image = axis.imshow(
            backscatter_db,
            extent=extent,
            origin="upper",
            cmap="gray",
            vmin=-30,
            vmax=-5,
        )
        figure.colorbar(image, ax=axis, label="Backscatter (decibels)")
        polygons = (
            [projected_aoi] if projected_aoi.geom_type == "Polygon" else list(projected_aoi.geoms)
        )
        for polygon in polygons:
            axis.plot(*polygon.exterior.xy, color="cyan", linewidth=0.7)
        axis.set_title(title)
        axis.set_xlabel("Easting (metres)")
        axis.set_ylabel("Northing (metres)")

    acquisition_date = sample.datetime.strftime("%Y-%m-%d")
    figure.suptitle(
        f"Shasta Lake Sentinel-1 radar scene: {acquisition_date} "
        f"({sample.properties.get('sat:orbit_state', 'unknown')} orbit)"
    )
    print(
        f"\nPlotting scene {sample.id}, acquired {acquisition_date}, "
        f"{sample.properties.get('sat:orbit_state', 'unknown')} orbit."
    )
    figure.savefig(RADAR_PLOT_PATH, dpi=150)
    print(f"Saved radar preview to {RADAR_PLOT_PATH.relative_to(ROOT)}.")
    plt.show()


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
    gauge_axis = gauge.plot(x="date", y="storage_af", title=f"{station} daily reservoir storage")
    gauge_figure = gauge_axis.figure
    gauge_figure.tight_layout()
    gauge_figure.savefig(GAUGE_PLOT_PATH, dpi=150)
    print(f"Saved gauge plot to {GAUGE_PLOT_PATH.relative_to(ROOT)}.")
    plt.show()


if __name__ == "__main__":
    main()
