from collections.abc import Sequence
from math import isfinite


def classify_optical_support(
    mndwi_positive_fraction: float,
    scl_water_fraction: float,
    clear_fraction: float,
    offset_days: int,
) -> str:
    """Assign a conservative Sentinel-2 support label, not a ground-truth class."""
    values = (mndwi_positive_fraction, scl_water_fraction, clear_fraction)
    if not all(isfinite(value) for value in values) or clear_fraction < 0.9:
        return "ambiguous"
    if abs(offset_days) > 2:
        return "ambiguous"
    if mndwi_positive_fraction <= 0.01 and scl_water_fraction <= 0.01:
        return "dry_supported"
    if mndwi_positive_fraction >= 0.5 and scl_water_fraction >= 0.5:
        return "water_supported"
    return "ambiguous"


def local_support_prediction(
    seed_active: bool,
    distance_to_existing_water_m: float | None,
    maximum_distance_m: float = 40.0,
) -> bool:
    if maximum_distance_m < 0:
        raise ValueError("Maximum support distance cannot be negative.")
    return (
        seed_active
        and distance_to_existing_water_m is not None
        and distance_to_existing_water_m <= maximum_distance_m
    )


def binary_metrics(labels: Sequence[bool], predictions: Sequence[bool]) -> dict[str, float | int]:
    if len(labels) != len(predictions):
        raise ValueError("Labels and predictions must have equal lengths.")
    true_positive = sum(label and prediction for label, prediction in zip(labels, predictions))
    false_positive = sum(not label and prediction for label, prediction in zip(labels, predictions))
    true_negative = sum(
        not label and not prediction for label, prediction in zip(labels, predictions)
    )
    false_negative = sum(label and not prediction for label, prediction in zip(labels, predictions))
    total = len(labels)
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "accuracy": (true_positive + true_negative) / total if total else 0.0,
        "precision": true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0,
        "recall": true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0,
    }
