import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
WEB_DATA = ROOT / "web" / "data"


def finite_float(value):
    if pd.isna(value):
        return None
    return float(value)


def main():
    area_path = PROCESSED / "shasta_temporal_area_r137.csv"
    predictions_path = PROCESSED / "shasta_temporal_predictions_r137.csv"
    metrics_path = PROCESSED / "shasta_temporal_metrics_r137.json"
    gauge_path = PROCESSED / "shasta_gauge_daily.csv"
    required = (area_path, predictions_path, metrics_path, gauge_path)
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        snapshot_path = WEB_DATA / "shasta.json"
        if snapshot_path.exists():
            print("Local processed inputs are unavailable; keeping the bundled dashboard snapshot.")
            return
        raise FileNotFoundError(
            "Dashboard data is incomplete. Run the temporal validation first. Missing: "
            + ", ".join(missing)
        )

    predictions = pd.read_csv(predictions_path)
    gauge = pd.read_csv(gauge_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    observations = []
    for row in predictions.itertuples(index=False):
        source_preview = ROOT / Path(str(row.preview_path))
        preview_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(row.scene_id)) + ".jpg"
        preview_path = WEB_DATA / "previews" / preview_name
        if source_preview.is_file():
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(source_preview) as image:
                image.thumbnail((1200, 360), Image.Resampling.LANCZOS)
                image.convert("RGB").save(preview_path, "JPEG", quality=76, optimize=True)
        else:
            preview_path = None
        observations.append(
            {
                "date": str(row.date),
                "partition": str(row.partition),
                "water_area_km2": finite_float(row.water_area_km2),
                "gauge_storage_af": finite_float(row.gauge_storage_af),
                "isotonic_storage_af": finite_float(getattr(row, "isotonic_storage_af", None)),
                "seasonal_climatology_storage_af": finite_float(
                    getattr(row, "seasonal_climatology_storage_af", None)
                ),
                "scene_id": str(row.scene_id),
                "platform": str(row.platform),
                "preview_path": (
                    preview_path.relative_to(ROOT / "web").as_posix() if preview_path else None
                ),
            }
        )

    gauge_rows = [
        {"date": str(row.date), "storage_af": float(row.storage_af)}
        for row in gauge.itertuples(index=False)
    ]

    payload = {
        "reservoir": {
            "id": "shasta",
            "name": "Shasta Lake",
            "state": "California",
            "station": "SHA",
        },
        "metrics": metrics,
        "observations": observations,
        "gauge": gauge_rows,
    }
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    (WEB_DATA / "shasta.json").write_text(
        json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    print(f"Built static dashboard data at {WEB_DATA / 'shasta.json'}.")


if __name__ == "__main__":
    main()
