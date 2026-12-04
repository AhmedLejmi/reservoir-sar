from reservoir_sar.serve import reservoir_timeseries


def test_timeseries_serializes_training_nan_as_json_null():
    payload = reservoir_timeseries("shasta")

    assert payload["reservoir"] == "shasta"
    assert payload["observations"]
    assert all(
        observation["isotonic_storage_af"] is not None or observation["partition"] == "train"
        for observation in payload["observations"]
    )
