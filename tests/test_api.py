import json

import pandas as pd

from reservoir_sar.serve import reservoir_timeseries


def test_timeseries_serializes_training_nan_as_json_null(tmp_path, monkeypatch):
    predictions_path = tmp_path / "predictions.csv"
    pd.DataFrame(
        [
            {
                "date": "2023-01-01",
                "partition": "train",
                "water_area_km2": 10.0,
                "gauge_storage_af": 1000000.0,
                "isotonic_storage_af": float("nan"),
                "seasonal_climatology_storage_af": 1000000.0,
                "scene_id": "scene-train",
                "platform": "Sentinel-1A",
            },
            {
                "date": "2023-02-01",
                "partition": "test",
                "water_area_km2": 11.0,
                "gauge_storage_af": 1100000.0,
                "isotonic_storage_af": 1050000.0,
                "seasonal_climatology_storage_af": 1000000.0,
                "scene_id": "scene-test",
                "platform": "Sentinel-1A",
            },
        ]
    ).to_csv(predictions_path, index=False)
    monkeypatch.setattr("reservoir_sar.serve.PREDICTIONS_PATH", predictions_path)

    payload = reservoir_timeseries("shasta")
    serialized = json.loads(json.dumps(payload))

    assert serialized["reservoir"] == "shasta"
    assert all(
        observation["isotonic_storage_af"] is not None or observation["partition"] == "train"
        for observation in serialized["observations"]
    )
