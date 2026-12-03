import numpy as np
import pandas as pd
import pytest

from reservoir_sar.hydrology import (
    aggregate_daily_gauge,
    evaluate_temporal_storage,
    select_monthly_scenes,
)


def test_aggregate_daily_gauge_averages_duplicate_dates_and_drops_invalid_rows():
    gauge = pd.DataFrame(
        {
            "date": ["2020-01-01", "2020-01-01", "2020-01-02", "invalid"],
            "storage_af": [100.0, 120.0, 150.0, 200.0],
        }
    )

    daily = aggregate_daily_gauge(gauge)

    assert daily["date"].dt.strftime("%Y-%m-%d").tolist() == ["2020-01-01", "2020-01-02"]
    assert daily["storage_af"].tolist() == [110.0, 150.0]


def test_select_monthly_scenes_filters_orbit_matches_gauge_and_picks_midmonth():
    inventory = pd.DataFrame(
        [
            {
                "scene_id": "jan_early",
                "acquired_utc": "2020-01-03T02:00:00Z",
                "orbit_direction": "ascending",
                "relative_orbit": 137,
            },
            {
                "scene_id": "jan_mid",
                "acquired_utc": "2020-01-14T02:00:00Z",
                "orbit_direction": "ascending",
                "relative_orbit": 137,
            },
            {
                "scene_id": "jan_other_orbit",
                "acquired_utc": "2020-01-15T02:00:00Z",
                "orbit_direction": "ascending",
                "relative_orbit": 35,
            },
            {
                "scene_id": "feb_mid",
                "acquired_utc": "2020-02-15T02:00:00Z",
                "orbit_direction": "ascending",
                "relative_orbit": 137,
            },
        ]
    )
    gauge = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-03", "2020-01-14", "2020-02-15"]),
            "storage_af": [100.0, 110.0, 120.0],
        }
    )

    selected = select_monthly_scenes(inventory, gauge)

    assert selected["scene_id"].tolist() == ["jan_mid", "feb_mid"]
    assert selected["gauge_storage_af"].tolist() == [110.0, 120.0]


def test_evaluate_temporal_storage_keeps_later_dates_out_of_fit():
    dates = pd.date_range("2019-01-15", periods=20, freq="MS")
    area = pd.DataFrame(
        {
            "scene_id": [f"scene_{index}" for index in range(len(dates))],
            "acquired_utc": dates,
            "water_area_km2": np.arange(1, 21, dtype=float),
            "gauge_storage_af": np.arange(100, 2100, 100, dtype=float),
        }
    )

    metrics, predictions = evaluate_temporal_storage(area)

    assert metrics["n_train"] == 12
    assert metrics["n_test"] == 8
    assert metrics["train_end"] < metrics["test_start"]
    assert set(predictions["partition"]) == {"train", "test"}
    assert predictions.loc[predictions["partition"] == "test", "isotonic_storage_af"].notna().all()


def test_evaluate_temporal_storage_rejects_too_few_observations():
    area = pd.DataFrame(
        {
            "acquired_utc": pd.date_range("2020-01-01", periods=4),
            "water_area_km2": [1, 2, 3, 4],
            "gauge_storage_af": [100, 200, 300, 400],
        }
    )

    with pytest.raises(ValueError, match="At least five"):
        evaluate_temporal_storage(area)
