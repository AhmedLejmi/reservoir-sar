from pathlib import Path

import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.warp import transform as transform_coords
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_PATH = ROOT / "docs" / "evidence" / "component-review" / "branch-holdout-benchmark.csv"
OUTPUT_DIR = ROOT / "data" / "labeling"
CHIP_DIR = OUTPUT_DIR / "chips"
MANIFEST_PATH = OUTPUT_DIR / "chip_manifest.csv"
CHIP_SIZE = 256
NODATA = -9999.0

SITES = (
    ("branch", -122.349264, 40.846265),
    ("shadow_control", -122.383074181, 40.897303098),
    ("known_seed_water", -122.4, 40.73),
)
OPTICAL_BANDS = ("B02", "B03", "B04", "B11", "SCL")


def load_holdout_cases():
    frame = pd.read_csv(HOLDOUT_PATH)
    cases = frame.drop_duplicates("case").copy()
    if len(cases) != 18:
        raise ValueError(f"Expected 18 unique holdout cases, found {len(cases)}.")
    return cases


def fetch_items(catalog, collection, ids):
    items = list(catalog.search(collections=[collection], ids=list(ids)).items())
    by_id = {item.id: item for item in items}
    missing = set(ids) - by_id.keys()
    if missing:
        raise RuntimeError(f"Could not retrieve {collection} items: {sorted(missing)}")
    return by_id


def chip_window(source, longitude, latitude):
    x, y = transform_coords("EPSG:4326", source.crs, [longitude], [latitude])
    column, row = (~source.transform) * (x[0], y[0])
    column, row = int(np.floor(column)), int(np.floor(row))
    offset = CHIP_SIZE // 2
    window = Window(column - offset, row - offset, CHIP_SIZE, CHIP_SIZE)
    if (
        window.col_off < 0
        or window.row_off < 0
        or window.col_off + window.width > source.width
        or window.row_off + window.height > source.height
    ):
        raise ValueError(f"Chip centered at {longitude},{latitude} exceeds the scene bounds.")
    return window


def radar_db(source, window):
    values = source.read(1, window=window, masked=True)
    raw = np.asarray(values.data, dtype=np.float32)
    valid = ~np.ma.getmaskarray(values) & np.isfinite(raw) & (raw > 0)
    output = np.full(raw.shape, NODATA, dtype=np.float32)
    output[valid] = 10.0 * np.log10(raw[valid])
    return output


def write_geotiff(path, profile, bands, descriptions, tags=None):
    temporary_path = path.with_name(path.stem + ".tmp" + path.suffix)
    with rasterio.open(temporary_path, "w", **profile) as destination:
        destination.write(np.asarray(bands))
        for index, description in enumerate(descriptions, start=1):
            destination.set_band_description(index, description)
        if tags:
            destination.update_tags(**tags)
    temporary_path.replace(path)


def chip_profile(source, window, count, dtype, nodata):
    profile = source.profile.copy()
    profile.update(
        driver="GTiff",
        width=CHIP_SIZE,
        height=CHIP_SIZE,
        count=count,
        dtype=dtype,
        nodata=nodata,
        transform=source.window_transform(window),
        compress="deflate",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    return profile


def reproject_optical_band(item, band, shape, transform, crs):
    with rasterio.open(item.assets[band].href) as source:
        output = np.full(shape, NODATA, dtype=np.float32)
        reproject(
            source=rasterio.band(source, 1),
            destination=output,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=transform,
            dst_crs=crs,
            dst_nodata=NODATA,
            resampling=Resampling.nearest if band == "SCL" else Resampling.average,
        )
    return output


def optical_chips(item, shape, transform, crs):
    missing = set(OPTICAL_BANDS) - item.assets.keys()
    if missing:
        raise ValueError(f"Sentinel-2 item {item.id} is missing bands {sorted(missing)}.")

    bands = {
        band: reproject_optical_band(item, band, shape, transform, crs) for band in OPTICAL_BANDS
    }
    green, swir = bands["B03"], bands["B11"]
    denominator = green + swir
    valid = (green != NODATA) & (swir != NODATA) & np.isfinite(denominator) & (denominator != 0)
    mndwi = np.full(shape, NODATA, dtype=np.float32)
    np.divide(green - swir, denominator, out=mndwi, where=valid)
    reference = np.stack(
        [bands["B02"], bands["B03"], bands["B04"], bands["B11"], mndwi, bands["SCL"]]
    ).astype(np.float32)

    weak_labels = np.full(shape, 255, dtype=np.uint8)
    clear_land = np.isin(bands["SCL"], (4, 5)) & valid & (mndwi <= 0)
    clear_water = (bands["SCL"] == 6) & valid & (mndwi > 0)
    weak_labels[clear_land] = 0
    weak_labels[clear_water] = 1
    return reference, weak_labels


def preview_panel_db(values):
    valid = values != NODATA
    scaled = np.zeros(values.shape, dtype=np.uint8)
    scaled[valid] = np.asarray(
        np.clip((values[valid] + 30.0) / 25.0, 0, 1) * 255,
        dtype=np.uint8,
    )
    return Image.fromarray(scaled, mode="L").convert("RGB")


def preview_rgb(reference):
    rgb = np.stack([reference[2], reference[1], reference[0]], axis=-1)
    scaled = np.clip(rgb / 3000.0, 0, 1) ** (1 / 2.2)
    scaled[np.any(rgb == NODATA, axis=-1)] = 0
    return Image.fromarray(np.asarray(scaled * 255, dtype=np.uint8), mode="RGB")


def preview_mndwi(reference):
    mndwi = reference[4]
    valid = mndwi != NODATA
    image = np.full((*mndwi.shape, 3), 110, dtype=np.uint8)
    positive = valid & (mndwi > 0)
    negative = valid & ~positive
    image[positive] = (35, 115, 190)
    image[negative] = (198, 139, 75)
    return Image.fromarray(image, mode="RGB")


def preview_weak_labels(labels):
    image = np.full((*labels.shape, 3), 150, dtype=np.uint8)
    image[labels == 0] = (195, 145, 85)
    image[labels == 1] = (35, 115, 190)
    return Image.fromarray(image, mode="RGB")


def save_preview(path, chip_id, radar, reference, weak_labels):
    panels = (
        (preview_panel_db(radar[0]), "VV dB"),
        (preview_panel_db(radar[1]), "VH dB"),
        (preview_rgb(reference), "S2 RGB"),
        (preview_mndwi(reference), "MNDWI"),
        (preview_weak_labels(weak_labels), "S2 weak suggestion"),
    )
    panel_size = CHIP_SIZE
    gap = 12
    header = 44
    canvas = Image.new(
        "RGB", (panel_size * len(panels) + gap * (len(panels) - 1), panel_size + header), "white"
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text(
        (8, 8),
        f"{chip_id} | blank labels; weak labels are S2-only suggestions",
        fill="black",
        font=font,
    )
    for index, (panel, title) in enumerate(panels):
        x = index * (panel_size + gap)
        draw.text((x + 4, 29), title, fill="black", font=font)
        canvas.paste(panel, (x, header))
    canvas.save(path, format="PNG")


def manifest_row(case, s1_item, s2_item, site):
    case_id = str(case["case"])
    return {
        "chip_id": f"{case_id}__{site[0]}",
        "case": case_id,
        "sampling_group": str(case["sampling_group"]),
        "scene_date": str(case["sar_date"]),
        "scene_group": s1_item.id,
        "dataset_partition": "development_only",
        "storage_percentile": float(case["storage_percentile"]),
        "gauge_storage_af": float(case["gauge_storage_af"]),
        "site": site[0],
        "center_lon": site[1],
        "center_lat": site[2],
        "s1_scene_id": s1_item.id,
        "s2_scene_id": s2_item.id,
        "s2_date": str(case["s2_date"]),
        "s2_offset_days": int(case["s2_offset_days"]),
        "radar_chip": f"data/labeling/chips/{case_id}__{site[0]}__radar.tif",
        "optical_reference_chip": f"data/labeling/chips/{case_id}__{site[0]}__s2_reference.tif",
        "s2_weak_label_suggestion": f"data/labeling/chips/{case_id}__{site[0]}__s2_weak_label.tif",
        "seeded_mask_review_only": f"data/labeling/chips/{case_id}__{site[0]}__seeded_mask_review.tif",
        "manual_label_template": f"data/labeling/chips/{case_id}__{site[0]}__label.tif",
        "preview": f"data/labeling/chips/{case_id}__{site[0]}__preview.png",
        "label_status": "unreviewed",
    }


def write_manifest(rows):
    temporary_path = MANIFEST_PATH.with_suffix(".tmp")
    frame = pd.DataFrame(rows).drop_duplicates("chip_id", keep="last")
    frame.to_csv(temporary_path, index=False)
    temporary_path.replace(MANIFEST_PATH)


def prepare_case(case, s1_item, s2_item, output_rows):
    scene_mask_path = ROOT / Path(str(case["mask_path"]).replace("/", "\\"))
    if not scene_mask_path.exists():
        raise FileNotFoundError(f"Missing holdout mask {scene_mask_path}.")

    case_id = str(case["case"])

    with (
        rasterio.open(s1_item.assets["vv"].href) as vv_source,
        rasterio.open(s1_item.assets["vh"].href) as vh_source,
    ):
        if vv_source.crs != vh_source.crs or not vv_source.transform.almost_equals(
            vh_source.transform
        ):
            raise ValueError(f"VV and VH are not aligned for {s1_item.id}.")
        with rasterio.open(scene_mask_path) as mask_source:
            if mask_source.crs != vh_source.crs:
                raise ValueError(f"Seeded mask CRS differs from SAR CRS for {case_id}.")

            for site, longitude, latitude in SITES:
                window = chip_window(vh_source, longitude, latitude)
                radar_path = CHIP_DIR / f"{case_id}__{site}__radar.tif"
                reference_path = CHIP_DIR / f"{case_id}__{site}__s2_reference.tif"
                weak_label_path = CHIP_DIR / f"{case_id}__{site}__s2_weak_label.tif"
                label_path = CHIP_DIR / f"{case_id}__{site}__label.tif"
                seeded_mask_path = CHIP_DIR / f"{case_id}__{site}__seeded_mask_review.tif"
                preview_path = CHIP_DIR / f"{case_id}__{site}__preview.png"
                required_paths = (
                    radar_path,
                    reference_path,
                    weak_label_path,
                    label_path,
                    seeded_mask_path,
                    preview_path,
                )
                if all(path.exists() for path in required_paths):
                    output_rows.append(
                        manifest_row(case, s1_item, s2_item, (site, longitude, latitude))
                    )
                    write_manifest(output_rows)
                    print(f"Reusing completed chip {case_id}/{site}.", flush=True)
                    continue

                radar = np.stack([radar_db(vv_source, window), radar_db(vh_source, window)])
                transform = vh_source.window_transform(window)

                radar_profile = chip_profile(vh_source, window, 2, "float32", NODATA)
                write_geotiff(
                    radar_path,
                    radar_profile,
                    radar,
                    ("VV_dB", "VH_dB"),
                    {"scene_id": s1_item.id, "value_units": "dB", "site": site},
                )

                reference, weak_labels = optical_chips(
                    s2_item, radar.shape[1:], transform, vh_source.crs
                )
                reference_profile = chip_profile(vh_source, window, 6, "float32", NODATA)
                write_geotiff(
                    reference_path,
                    reference_profile,
                    reference,
                    ("B02_blue", "B03_green", "B04_red", "B11_swir", "MNDWI", "SCL"),
                    {
                        "scene_id": s2_item.id,
                        "resampling": "reflectance average; SCL nearest",
                        "weak_label_note": "supporting imagery only; not reference truth",
                    },
                )
                weak_profile = chip_profile(vh_source, window, 1, "uint8", 255)
                write_geotiff(
                    weak_label_path,
                    weak_profile,
                    weak_labels[np.newaxis, ...],
                    ("S2_weak_suggestion",),
                    {"classes": "0=land,1=water,255=uncertain"},
                )

                blank_labels = np.full((1, CHIP_SIZE, CHIP_SIZE), 255, dtype=np.uint8)
                write_geotiff(
                    label_path,
                    weak_profile,
                    blank_labels,
                    ("manual_label_unreviewed",),
                    {"classes": "0=land,1=water,255=ignore_or_unreviewed"},
                )

                mask_row, mask_column = (
                    chip_window(mask_source, longitude, latitude).row_off,
                    chip_window(mask_source, longitude, latitude).col_off,
                )
                mask_window = Window(mask_column, mask_row, CHIP_SIZE, CHIP_SIZE)
                if mask_window.width != window.width or mask_window.height != window.height:
                    raise ValueError(f"Seeded mask window shape differs for {case_id}/{site}.")
                seeded_mask = mask_source.read(1, window=mask_window)
                seeded_profile = chip_profile(mask_source, mask_window, 1, "uint8", 255)
                write_geotiff(
                    seeded_mask_path,
                    seeded_profile,
                    seeded_mask[np.newaxis, ...],
                    ("current_seeded_mask_review_only",),
                    {"note": "existing Otsu/seed mask; not ground truth"},
                )
                save_preview(preview_path, f"{case_id} {site}", radar, reference, weak_labels)

                output_rows.append(
                    manifest_row(case, s1_item, s2_item, (site, longitude, latitude))
                )
                write_manifest(output_rows)


def main():
    cases = load_holdout_cases()
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=pc.sign_inplace,
    )
    s1_items = fetch_items(
        catalog,
        "sentinel-1-rtc",
        set(cases["s1_scene_id"].astype(str)),
    )
    s2_items = fetch_items(
        catalog,
        "sentinel-2-l2a",
        set(cases["s2_scene_id"].astype(str)),
    )

    CHIP_DIR.mkdir(parents=True, exist_ok=True)
    output_rows = pd.read_csv(MANIFEST_PATH).to_dict("records") if MANIFEST_PATH.exists() else []
    for case in cases.to_dict("records"):
        print(f"Preparing {case['case']} ({case['sar_date']}).", flush=True)
        prepare_case(
            case,
            s1_items[str(case["s1_scene_id"])],
            s2_items[str(case["s2_scene_id"])],
            output_rows,
        )

    output_rows = (
        pd.DataFrame(output_rows).drop_duplicates("chip_id", keep="last").to_dict("records")
    )
    print(f"Prepared {len(output_rows)} annotation-ready chips in {CHIP_DIR.relative_to(ROOT)}.")
    print(f"Manifest: {MANIFEST_PATH.relative_to(ROOT)}")
    print("Manual labels remain blank (255); Sentinel-2 weak labels are suggestions only.")


if __name__ == "__main__":
    main()
