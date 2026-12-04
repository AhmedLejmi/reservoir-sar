import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
ASSETS = ROOT / "docs" / "portfolio"
MASK_EVIDENCE = (
    ROOT
    / "docs"
    / "evidence"
    / "multi-seed"
    / "high_20190428_S1A_IW_GRDH_1SDV_20190428T020010_20190428T020035_026984_03099C_rtc_qa.png"
)


def font(size, bold=False):
    candidates = (
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def value_map(values, low, high, axis_low, axis_high):
    values = np.asarray(values, dtype=float)
    span = high - low
    return axis_low + (values - low) / span * (axis_high - axis_low) if span else axis_low


def add_header(draw, title, subtitle):
    draw.text((48, 34), title, fill=(20, 48, 58), font=font(34, True))
    draw.text((48, 78), subtitle, fill=(91, 111, 118), font=font(18))


def generate_time_series(predictions, gauge, metrics):
    frame = predictions.dropna(subset=["water_area_km2", "gauge_storage_af"]).copy()
    frame["date"] = pd.to_datetime(frame["date"])
    gauge["date"] = pd.to_datetime(gauge["date"])

    width, height = 1400, 760
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    add_header(
        draw,
        "Shasta Lake: radar area and gauge storage",
        "Monthly Sentinel-1 series with out-of-time gauge validation",
    )
    left, right, top, bottom = 90, 1310, 150, 650
    draw.rectangle((left, top, right, bottom), fill=(248, 251, 252), outline=(210, 220, 224))

    dates = pd.to_datetime(frame["date"])
    area = frame["water_area_km2"].to_numpy()
    storage = frame["gauge_storage_af"].to_numpy()
    x = value_map(
        dates.astype("int64").to_numpy(),
        dates.astype("int64").min(),
        dates.astype("int64").max(),
        left,
        right,
    )
    y_area = value_map(area, area.min() - 2, area.max() + 2, bottom, top)
    y_storage = value_map(storage, storage.min() - 100000, storage.max() + 100000, bottom, top)

    train_end = pd.Timestamp(metrics["train_end"])
    train_x = int(
        np.clip(
            value_map(
                pd.Timestamp(train_end).value,
                dates.astype("int64").min(),
                dates.astype("int64").max(),
                left,
                right,
            ),
            left,
            right,
        )
    )
    draw.rectangle((train_x, top, right, bottom), fill=(246, 248, 220))
    draw.line((train_x, top, train_x, bottom), fill=(185, 176, 99), width=2)
    draw.text((train_x + 10, top + 10), "Out-of-time test", fill=(128, 120, 63), font=font(15))

    draw.line(list(zip(x, y_area)), fill=(24, 117, 145), width=4)
    draw.line(list(zip(x, y_storage)), fill=(210, 123, 34), width=3)
    for x_value, y_value in zip(x, y_area):
        draw.ellipse((x_value - 3, y_value - 3, x_value + 3, y_value + 3), fill=(24, 117, 145))

    draw.text((left, 112), "Monthly observations", fill=(70, 91, 99), font=font(16))
    draw.text((left, 682), "Area", fill=(24, 117, 145), font=font(17, True))
    draw.text((left + 75, 682), "Gauge storage", fill=(210, 123, 34), font=font(17, True))
    draw.text(
        (left + 430, 682),
        f"Spearman rho = {metrics['test_area_storage_spearman_rho']:.3f}",
        fill=(20, 48, 58),
        font=font(17, True),
    )
    draw.text(
        (left + 760, 682),
        f"Storage MAE = {metrics['isotonic_storage_mae_af']:,.0f} acre-feet",
        fill=(20, 48, 58),
        font=font(17, True),
    )
    image.save(ASSETS / "shasta_time_series.png")


def generate_scatter(predictions, metrics):
    frame = predictions.dropna(subset=["water_area_km2", "gauge_storage_af"]).copy()
    width, height = 1000, 700
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    add_header(
        draw, "Area vs. gauge storage", "Chronological split: 57 training and 38 test observations"
    )
    left, right, top, bottom = 100, 920, 140, 620
    draw.rectangle((left, top, right, bottom), fill=(248, 251, 252), outline=(210, 220, 224))
    area = frame["water_area_km2"].to_numpy()
    storage = frame["gauge_storage_af"].to_numpy() / 1_000_000
    x = value_map(area, area.min() - 2, area.max() + 2, left, right)
    y = value_map(storage, storage.min() - 0.1, storage.max() + 0.1, bottom, top)

    for x_value, y_value, partition in zip(x, y, frame["partition"]):
        color = (24, 117, 145) if partition == "train" else (210, 123, 34)
        draw.ellipse(
            (x_value - 6, y_value - 6, x_value + 6, y_value + 6), fill=color, outline="white"
        )
    draw.text((left, 645), "Water area (km²)", fill=(70, 91, 99), font=font(16))
    draw.text((left, 110), "Gauge storage (million acre-feet)", fill=(70, 91, 99), font=font(16))
    draw.text((left + 500, 160), "Training", fill=(24, 117, 145), font=font(16, True))
    draw.text((left + 500, 185), "Test", fill=(210, 123, 34), font=font(16, True))
    draw.text(
        (left + 500, 220),
        f"Out-of-time rho = {metrics['test_area_storage_spearman_rho']:.3f}",
        fill=(20, 48, 58),
        font=font(18, True),
    )
    image.save(ASSETS / "shasta_area_storage.png")


def generate_metric_card(metrics):
    width, height = 1400, 650
    image = Image.new("RGB", (width, height), (246, 249, 250))
    draw = ImageDraw.Draw(image)
    add_header(
        draw,
        "Preliminary Shasta Lake validation",
        "Ascending Sentinel-1 relative orbit 137 | Monthly data | 2019–2026",
    )
    cards = [
        ("95", "monthly observations"),
        (f"{metrics['test_area_storage_spearman_rho']:.3f}", "Spearman rho"),
        (f"{metrics['isotonic_storage_mae_af'] / 1000:.0f}K", "acre-feet storage MAE"),
        (f"{metrics['skill_vs_seasonal_climatology']:.3f}", "skill vs. climatology"),
    ]
    left = 48
    for title, label in cards:
        draw.rounded_rectangle(
            (left, 150, left + 300, 330), radius=18, fill="white", outline=(210, 220, 224), width=2
        )
        draw.text((left + 24, 185), title, fill=(24, 117, 145), font=font(44, True))
        draw.text((left + 24, 250), label, fill=(70, 91, 99), font=font(18))
        left += 330
    draw.rounded_rectangle(
        (48, 370, 1352, 590), radius=18, fill="white", outline=(210, 220, 224), width=2
    )
    draw.text((78, 400), "Out-of-time result", fill=(20, 48, 58), font=font(24, True))
    ci = metrics["confidence_intervals_95"]
    draw.text(
        (78, 445),
        f"Storage MAE: {metrics['isotonic_storage_mae_af']:,.0f} acre-feet "
        f"(95% interval {ci['isotonic_storage_mae_af'][0]:,.0f}–"
        f"{ci['isotonic_storage_mae_af'][1]:,.0f})",
        fill=(70, 91, 99),
        font=font(20),
    )
    draw.text(
        (78, 485),
        f"Seasonal-climatology MAE: {metrics['seasonal_climatology_mae_af']:,.0f} acre-feet",
        fill=(70, 91, 99),
        font=font(20),
    )
    draw.text(
        (78, 525),
        f"Monthly area/storage change rho: {metrics['monthly_change_spearman_rho']:.3f}",
        fill=(70, 91, 99),
        font=font(20),
    )
    image.save(ASSETS / "shasta_results_card.png")


def generate_demo_gif(predictions, metrics):
    frame = predictions.dropna(subset=["water_area_km2", "gauge_storage_af"]).copy()
    frame["date"] = pd.to_datetime(frame["date"])
    width, height = 1200, 675
    frames = []
    for count in range(8, len(frame) + 1, max(1, len(frame) // 16)):
        image = Image.new("RGB", (width, height), (246, 249, 250))
        draw = ImageDraw.Draw(image)
        draw.text((50, 35), "Shasta Lake Radar Monitor", fill=(20, 48, 58), font=font(36, True))
        draw.text(
            (50, 82), "Monthly radar area tracks gauge storage", fill=(91, 111, 118), font=font(20)
        )
        left, right, top, bottom = 70, 1130, 180, 525
        draw.rounded_rectangle(
            (left, top, right, bottom), radius=16, fill="white", outline=(210, 220, 224), width=2
        )
        shown = frame.iloc[:count]
        dates = shown["date"]
        area = shown["water_area_km2"].to_numpy()
        x = value_map(
            dates.astype("int64").to_numpy(),
            frame["date"].astype("int64").min(),
            frame["date"].astype("int64").max(),
            left + 20,
            right - 20,
        )
        y = value_map(
            area,
            frame["water_area_km2"].min() - 3,
            frame["water_area_km2"].max() + 3,
            bottom - 20,
            top + 20,
        )
        draw.line(list(zip(x, y)), fill=(24, 117, 145), width=5)
        for x_value, y_value in zip(x, y):
            draw.ellipse((x_value - 5, y_value - 5, x_value + 5, y_value + 5), fill=(24, 117, 145))
        draw.rounded_rectangle((70, 570, 1130, 640), radius=12, fill=(20, 48, 58))
        draw.text(
            (95, 585),
            f"Test Spearman rho {metrics['test_area_storage_spearman_rho']:.3f}  |  "
            f"Storage MAE {metrics['isotonic_storage_mae_af']:,.0f} acre-feet",
            fill="white",
            font=font(22, True),
        )
        frames.append(image)
    frames[0].save(
        ASSETS / "shasta_demo.gif",
        save_all=True,
        append_images=frames[1:] + [frames[-1], frames[-1]],
        duration=160,
        loop=0,
    )


def generate_dashboard_preview(predictions, gauge, metrics):
    frame = predictions.dropna(subset=["water_area_km2", "gauge_storage_af"]).copy()
    frame["date"] = pd.to_datetime(frame["date"])
    gauge["date"] = pd.to_datetime(gauge["date"])
    width, height = 1200, 675
    image = Image.new("RGB", (width, height), (238, 244, 245))
    draw = ImageDraw.Draw(image)
    draw.text((40, 24), "Shasta Lake Radar Monitor", fill=(20, 48, 58), font=font(34, True))
    draw.text(
        (40, 62),
        "Monthly Sentinel-1 area and CDEC gauge storage, 2019–2026",
        fill=(91, 111, 118),
        font=font(17),
    )

    cards = [
        ("95", "Observations"),
        (f"{metrics['test_area_storage_spearman_rho']:.3f}", "Spearman rho"),
        (f"{metrics['isotonic_storage_mae_af'] / 1000:.0f}K AF", "Storage MAE"),
        (f"{metrics['skill_vs_seasonal_climatology']:.3f}", "Climatology skill"),
    ]
    left = 40
    for value, label in cards:
        draw.rounded_rectangle(
            (left, 100, left + 270, 190), radius=10, fill="white", outline=(210, 220, 224), width=2
        )
        draw.text((left + 18, 116), value, fill=(20, 48, 58), font=font(27, True))
        draw.text((left + 18, 153), label, fill=(91, 111, 118), font=font(15))
        left += 280

    draw.rounded_rectangle(
        (40, 220, 1160, 600), radius=12, fill="white", outline=(210, 220, 224), width=2
    )
    draw.text((65, 242), "Area and gauge storage", fill=(20, 48, 58), font=font(22, True))
    left, right, top, bottom = 80, 1120, 290, 550
    draw.rectangle((left, top, right, bottom), fill=(248, 251, 252), outline=(210, 220, 224))
    dates = frame["date"]
    area = frame["water_area_km2"].to_numpy()
    storage = frame["gauge_storage_af"].to_numpy()
    x = value_map(
        dates.astype("int64").to_numpy(),
        dates.astype("int64").min(),
        dates.astype("int64").max(),
        left,
        right,
    )
    y_area = value_map(area, area.min() - 3, area.max() + 3, bottom, top)
    y_storage = value_map(storage, storage.min() - 100000, storage.max() + 100000, bottom, top)
    draw.line(list(zip(x, y_area)), fill=(11, 110, 138), width=3)
    draw.line(list(zip(x, y_storage)), fill=(210, 123, 34), width=3)
    draw.text((left, 565), "Area", fill=(11, 110, 138), font=font(15, True))
    draw.text((left + 55, 565), "Gauge storage", fill=(210, 123, 34), font=font(15, True))
    image.save(ASSETS / "shasta_dashboard_preview.png")


def generate_mask_workflow():
    if not MASK_EVIDENCE.is_file():
        raise FileNotFoundError(f"Missing mask QA image: {MASK_EVIDENCE}")
    with Image.open(MASK_EVIDENCE) as source:
        image = source.convert("RGB")
        image.thumbnail((1800, 900), Image.Resampling.LANCZOS)
        image.save(
            ASSETS / "shasta_mask_workflow.jpg",
            "JPEG",
            quality=88,
            optimize=True,
            progressive=True,
        )


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(PROCESSED / "shasta_temporal_predictions_r137.csv")
    gauge = pd.read_csv(PROCESSED / "shasta_gauge_daily.csv")
    metrics = json.loads(
        (PROCESSED / "shasta_temporal_metrics_r137.json").read_text(encoding="utf-8")
    )
    generate_time_series(predictions, gauge, metrics)
    generate_scatter(predictions, metrics)
    generate_metric_card(metrics)
    generate_demo_gif(predictions, metrics)
    generate_dashboard_preview(predictions, gauge, metrics)
    generate_mask_workflow()
    print(f"Generated portfolio assets in {ASSETS.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
