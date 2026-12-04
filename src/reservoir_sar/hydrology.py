import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


def _spearman_rho(left, right):
    left_ranks = pd.Series(left).rank(method="average").to_numpy(dtype=float)
    right_ranks = pd.Series(right).rank(method="average").to_numpy(dtype=float)
    left_centered = left_ranks - left_ranks.mean()
    right_centered = right_ranks - right_ranks.mean()
    denominator = np.sqrt(
        np.dot(left_centered, left_centered) * np.dot(right_centered, right_centered)
    )
    if denominator == 0:
        return np.nan
    return float(np.dot(left_centered, right_centered) / denominator)


def moving_block_bootstrap_intervals(
    test,
    *,
    n_bootstrap=1000,
    block_size=3,
    random_state=20261203,
):
    required = {
        "water_area_km2",
        "gauge_storage_af",
        "isotonic_storage_af",
        "seasonal_climatology_storage_af",
    }
    if not required.issubset(test.columns):
        raise ValueError(f"Test predictions must include {sorted(required)}.")
    if n_bootstrap < 1:
        raise ValueError("Bootstrap replicate count must be positive.")
    count = len(test)
    if block_size < 1 or block_size > count:
        raise ValueError("Bootstrap block size must fit the test sample.")

    area = test["water_area_km2"].to_numpy(dtype=float)
    observed = test["gauge_storage_af"].to_numpy(dtype=float)
    predicted = test["isotonic_storage_af"].to_numpy(dtype=float)
    seasonal = test["seasonal_climatology_storage_af"].to_numpy(dtype=float)
    random = np.random.default_rng(random_state)
    samples = {
        "test_area_storage_spearman_rho": [],
        "isotonic_storage_mae_af": [],
        "seasonal_climatology_mae_af": [],
        "skill_vs_seasonal_climatology": [],
    }

    for _ in range(n_bootstrap):
        indices = []
        while len(indices) < count:
            start = int(random.integers(0, count - block_size + 1))
            indices.extend(range(start, start + block_size))
        indices = np.asarray(indices[:count])
        isotonic_mae = float(np.mean(np.abs(predicted[indices] - observed[indices])))
        seasonal_mae = float(np.mean(np.abs(seasonal[indices] - observed[indices])))
        rho = _spearman_rho(area[indices], observed[indices])
        samples["test_area_storage_spearman_rho"].append(rho)
        samples["isotonic_storage_mae_af"].append(isotonic_mae)
        samples["seasonal_climatology_mae_af"].append(seasonal_mae)
        samples["skill_vs_seasonal_climatology"].append(
            1 - isotonic_mae / seasonal_mae if seasonal_mae > 0 else np.nan
        )

    intervals = {}
    for metric, values in samples.items():
        finite_values = np.asarray(values, dtype=float)
        finite_values = finite_values[np.isfinite(finite_values)]
        intervals[metric] = (
            [float(value) for value in np.percentile(finite_values, [2.5, 97.5])]
            if finite_values.size
            else None
        )
    return intervals


def aggregate_daily_gauge(gauge, value_column="storage_af"):
    required = {"date", value_column}
    if not required.issubset(gauge.columns):
        raise ValueError(f"Gauge data must include {sorted(required)}.")
    daily = gauge[["date", value_column]].copy()
    daily["date"] = (
        pd.to_datetime(daily["date"], utc=True, errors="coerce").dt.tz_convert(None).dt.normalize()
    )
    daily[value_column] = pd.to_numeric(daily[value_column], errors="coerce")
    return (
        daily.dropna(subset=["date", value_column])
        .groupby("date", as_index=False, sort=True)[value_column]
        .mean()
    )


def _grouped_test_metrics(test, group_column):
    summaries = {}
    for group, rows in test.groupby(group_column, dropna=False, sort=True):
        observed = rows["gauge_storage_af"].to_numpy(dtype=float)
        predicted = rows["isotonic_storage_af"].to_numpy(dtype=float)
        seasonal = rows["seasonal_climatology_storage_af"].to_numpy(dtype=float)
        seasonal_mae = float(np.mean(np.abs(seasonal - observed)))
        rho = _spearman_rho(rows["water_area_km2"], observed)
        summaries[str(group)] = {
            "n_test": len(rows),
            "area_storage_spearman_rho": float(rho) if np.isfinite(rho) else None,
            "isotonic_storage_mae_af": float(np.mean(np.abs(predicted - observed))),
            "isotonic_storage_bias_af": float(np.mean(predicted - observed)),
            "seasonal_climatology_mae_af": seasonal_mae,
            "skill_vs_seasonal_climatology": (
                float(1 - np.mean(np.abs(predicted - observed)) / seasonal_mae)
                if seasonal_mae > 0
                else None
            ),
        }
    return summaries


def select_monthly_scenes(
    inventory,
    gauge,
    *,
    orbit_direction="ascending",
    relative_orbit=137,
    tolerance_days=1,
):
    required_inventory = {
        "scene_id",
        "acquired_utc",
        "orbit_direction",
        "relative_orbit",
    }
    required_gauge = {"date", "storage_af"}
    if not required_inventory.issubset(inventory.columns):
        raise ValueError(f"Scene inventory must include {sorted(required_inventory)}.")
    if not required_gauge.issubset(gauge.columns):
        raise ValueError(f"Gauge data must include {sorted(required_gauge)}.")

    scenes = inventory.copy()
    scenes["acquired_utc"] = pd.to_datetime(scenes["acquired_utc"], utc=True, errors="coerce")
    scenes["scene_date"] = scenes["acquired_utc"].dt.tz_convert(None).dt.normalize()
    scenes["relative_orbit"] = pd.to_numeric(scenes["relative_orbit"], errors="coerce")
    scenes = scenes.loc[
        scenes["orbit_direction"].str.lower().eq(orbit_direction.lower())
        & scenes["relative_orbit"].eq(relative_orbit)
    ].dropna(subset=["scene_date"])
    if scenes.empty:
        raise ValueError("No scenes match the requested orbit direction and relative orbit.")

    gauge_rows = aggregate_daily_gauge(gauge)
    gauge_rows["gauge_date"] = pd.to_datetime(
        gauge_rows.pop("date"), errors="coerce"
    ).dt.normalize()
    gauge_rows["gauge_storage_af"] = pd.to_numeric(gauge_rows.pop("storage_af"), errors="coerce")
    gauge_rows = gauge_rows.dropna(subset=["gauge_date", "gauge_storage_af"])
    if gauge_rows.empty:
        raise ValueError("No valid daily storage observations were provided.")

    matched = pd.merge_asof(
        scenes.sort_values(["scene_date", "scene_id"]),
        gauge_rows.sort_values("gauge_date"),
        left_on="scene_date",
        right_on="gauge_date",
        direction="nearest",
        tolerance=pd.Timedelta(days=tolerance_days),
    ).dropna(subset=["gauge_storage_af"])
    if matched.empty:
        raise ValueError("No scenes have gauge observations within the requested date tolerance.")

    matched["month"] = matched["scene_date"].dt.to_period("M").astype(str)
    month_midpoint = matched["scene_date"].dt.to_period("M").dt.start_time + pd.Timedelta(days=14)
    matched["_midmonth_distance"] = (matched["scene_date"] - month_midpoint).abs()
    selected = matched.sort_values(
        ["month", "_midmonth_distance", "scene_id"], kind="stable"
    ).drop_duplicates("month")
    return selected.drop(columns="_midmonth_distance").reset_index(drop=True)


def evaluate_temporal_storage(area, train_fraction=0.6):
    required = {"acquired_utc", "water_area_km2", "gauge_storage_af"}
    if not required.issubset(area.columns):
        raise ValueError(f"Area observations must include {sorted(required)}.")
    if not 0.5 <= train_fraction < 1:
        raise ValueError("Training fraction must be in [0.5, 1).")

    observations = area.copy()
    observations["date"] = (
        pd.to_datetime(observations["acquired_utc"], utc=True, errors="coerce")
        .dt.tz_convert(None)
        .dt.normalize()
    )
    observations["water_area_km2"] = pd.to_numeric(observations["water_area_km2"], errors="coerce")
    observations["gauge_storage_af"] = pd.to_numeric(
        observations["gauge_storage_af"], errors="coerce"
    )
    observations = observations.dropna(subset=["date", "water_area_km2", "gauge_storage_af"])
    sort_columns = ["date", *(["scene_id"] if "scene_id" in observations else [])]
    observations = observations.sort_values(sort_columns, kind="stable")
    if len(observations) < 5:
        raise ValueError("At least five valid observations are needed for a temporal split.")

    split_index = int(np.floor(len(observations) * train_fraction))
    if split_index < 2 or len(observations) - split_index < 2:
        raise ValueError("The chronological split needs at least two rows in each partition.")
    train = observations.iloc[:split_index].copy()
    test = observations.iloc[split_index:].copy()
    if train["date"].max() >= test["date"].min():
        raise ValueError("Training and test dates overlap.")

    curve = IsotonicRegression(increasing=True, out_of_bounds="clip")
    curve.fit(train["water_area_km2"], train["gauge_storage_af"])
    test["isotonic_storage_af"] = curve.predict(test["water_area_km2"])

    monthly_storage = train.groupby(train["date"].dt.month)["gauge_storage_af"].mean()
    test["seasonal_climatology_storage_af"] = (
        test["date"].dt.month.map(monthly_storage).fillna(train["gauge_storage_af"].mean())
    )
    isotonic_error = np.abs(test["isotonic_storage_af"] - test["gauge_storage_af"])
    seasonal_error = np.abs(test["seasonal_climatology_storage_af"] - test["gauge_storage_af"])
    seasonal_mae = float(seasonal_error.mean())

    changes = test[["date", "water_area_km2", "gauge_storage_af"]].copy()
    elapsed_days = changes["date"].diff().dt.days
    valid_changes = (elapsed_days >= 20) & (elapsed_days <= 45)
    area_change = changes["water_area_km2"].diff()[valid_changes]
    storage_change = changes["gauge_storage_af"].diff()[valid_changes]
    change_rho = None
    if len(area_change) >= 3:
        value = _spearman_rho(area_change, storage_change)
        change_rho = float(value) if np.isfinite(value) else None

    test_rho = _spearman_rho(test["water_area_km2"], test["gauge_storage_af"])
    test["storage_residual_af"] = test["isotonic_storage_af"] - test["gauge_storage_af"]
    train_min = float(train["water_area_km2"].min())
    train_max = float(train["water_area_km2"].max())
    metrics = {
        "status": "preliminary_out_of_time_validation_of_otsu_area_estimates",
        "n_observations": len(observations),
        "n_train": len(train),
        "n_test": len(test),
        "train_start": train["date"].min().strftime("%Y-%m-%d"),
        "train_end": train["date"].max().strftime("%Y-%m-%d"),
        "test_start": test["date"].min().strftime("%Y-%m-%d"),
        "test_end": test["date"].max().strftime("%Y-%m-%d"),
        "test_area_storage_spearman_rho": (float(test_rho) if np.isfinite(test_rho) else None),
        "isotonic_storage_mae_af": float(isotonic_error.mean()),
        "seasonal_climatology_mae_af": seasonal_mae,
        "skill_vs_seasonal_climatology": (
            float(1 - isotonic_error.mean() / seasonal_mae) if seasonal_mae > 0 else None
        ),
        "test_area_outside_train_range_fraction": float(
            ((test["water_area_km2"] < train_min) | (test["water_area_km2"] > train_max)).mean()
        ),
        "monthly_change_spearman_rho": change_rho,
        "monthly_change_pairs": len(area_change),
        "train_area_range_km2": [train_min, train_max],
    }
    test["season"] = test["date"].dt.month.map(
        {
            12: "winter",
            1: "winter",
            2: "winter",
            3: "spring",
            4: "spring",
            5: "spring",
            6: "summer",
            7: "summer",
            8: "summer",
            9: "autumn",
            10: "autumn",
            11: "autumn",
        }
    )
    metrics["test_by_season"] = _grouped_test_metrics(test, "season")
    if "platform" in test:
        test["platform_group"] = test["platform"].fillna("unknown").str.upper()
        metrics["test_by_platform"] = _grouped_test_metrics(test, "platform_group")
    bootstrap_block_size = min(3, len(test))
    metrics["confidence_intervals_95"] = moving_block_bootstrap_intervals(
        test, block_size=bootstrap_block_size
    )
    metrics["bootstrap_method"] = "moving_block_bootstrap"
    metrics["bootstrap_block_months"] = bootstrap_block_size
    metrics["bootstrap_replicates"] = 1000
    metrics["bootstrap_random_state"] = 20261203

    train["partition"] = "train"
    train["isotonic_storage_af"] = np.nan
    train["seasonal_climatology_storage_af"] = np.nan
    test["partition"] = "test"
    predictions = pd.concat([train, test], ignore_index=True).sort_values("date")
    predictions["date"] = predictions["date"].dt.strftime("%Y-%m-%d")
    return metrics, predictions.reset_index(drop=True)
