from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

ROOT = Path(__file__).resolve().parents[2]
AREA_PATH = ROOT / "data" / "processed" / "shasta_temporal_area_r137.csv"
PREDICTIONS_PATH = ROOT / "data" / "processed" / "shasta_temporal_predictions_r137.csv"
METRICS_PATH = ROOT / "data" / "processed" / "shasta_temporal_metrics_r137.json"

app = FastAPI(
    title="Reservoir SAR API",
    description="Preliminary static-access API for the Shasta Lake Otsu baseline.",
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/reservoirs")
def reservoirs():
    return [
        {
            "id": "shasta",
            "name": "Shasta Lake",
            "state": "California",
            "station": "SHA",
            "status": "preliminary",
        }
    ]


@app.get("/reservoirs/{reservoir_id}/timeseries")
def reservoir_timeseries(reservoir_id: str):
    if reservoir_id != "shasta":
        raise HTTPException(status_code=404, detail="Unknown reservoir")
    if not PREDICTIONS_PATH.exists():
        raise HTTPException(status_code=503, detail="Processed time series is unavailable")
    frame = pd.read_csv(PREDICTIONS_PATH)
    columns = [
        "date",
        "partition",
        "water_area_km2",
        "gauge_storage_af",
        "isotonic_storage_af",
        "seasonal_climatology_storage_af",
        "scene_id",
        "platform",
    ]
    observations = []
    for row in frame[columns].itertuples(index=False, name=None):
        observation = {}
        for column, value in zip(columns, row):
            if pd.isna(value):
                observation[column] = None
            elif hasattr(value, "item"):
                observation[column] = value.item()
            else:
                observation[column] = value
        observations.append(observation)
    return {
        "reservoir": reservoir_id,
        "observations": observations,
    }


@app.get("/reservoirs/{reservoir_id}/validation")
def reservoir_validation(reservoir_id: str):
    if reservoir_id != "shasta":
        raise HTTPException(status_code=404, detail="Unknown reservoir")
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=503, detail="Validation metrics are unavailable")
    import json

    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
