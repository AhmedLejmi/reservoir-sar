import pytest

from reservoir_sar.branch_benchmark import (
    binary_metrics,
    classify_optical_support,
    local_support_prediction,
)


def test_optical_support_label_requires_clear_nearby_agreement():
    assert classify_optical_support(0.0, 0.0, 1.0, 1) == "dry_supported"
    assert classify_optical_support(0.63, 0.68, 1.0, -1) == "water_supported"
    assert classify_optical_support(0.86, 0.0, 1.0, 1) == "ambiguous"
    assert classify_optical_support(0.0, 0.0, 1.0, -5) == "ambiguous"


def test_local_support_rule_requires_activation_and_proximity():
    assert local_support_prediction(True, 36.1)
    assert not local_support_prediction(True, 50.0)
    assert not local_support_prediction(False, None)
    with pytest.raises(ValueError, match="cannot be negative"):
        local_support_prediction(True, 1.0, -1.0)


def test_binary_metrics_report_confusion_counts_and_scores():
    metrics = binary_metrics([True, False, False], [True, True, False])

    assert metrics == {
        "true_positive": 1,
        "false_positive": 1,
        "true_negative": 1,
        "false_negative": 0,
        "accuracy": pytest.approx(2 / 3),
        "precision": pytest.approx(0.5),
        "recall": pytest.approx(1.0),
    }


def test_binary_metrics_reject_mismatched_inputs():
    with pytest.raises(ValueError, match="equal lengths"):
        binary_metrics([True], [])
