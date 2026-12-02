import numpy as np
import pytest

from reservoir_sar.weak_label_model import radar_feature_matrix, sample_weak_label_pixels
from scripts import train_weak_label_baseline


def test_radar_feature_matrix_builds_db_features_and_validity_mask():
    radar = np.array(
        [
            [[-12.0, -10.0], [-9999.0, -6.0]],
            [[-22.0, -18.0], [-19.0, np.nan]],
        ],
        dtype=np.float32,
    )

    features, valid = radar_feature_matrix(radar)

    assert features.shape == (4, 3)
    assert features[0].tolist() == [-12.0, -22.0, 10.0]
    assert valid.tolist() == [True, True, False, False]


def test_radar_feature_matrix_requires_two_bands():
    with pytest.raises(ValueError, match="VV and VH"):
        radar_feature_matrix(np.zeros((1, 4, 4), dtype=np.float32))


def test_weak_label_sampling_caps_each_class_and_ignores_uncertain_pixels():
    features = np.arange(18, dtype=np.float32).reshape(6, 3)
    labels = np.array([0, 0, 1, 1, 1, 255], dtype=np.uint8)

    sampled_features, sampled_labels = sample_weak_label_pixels(
        features,
        labels,
        maximum_per_class=1,
        rng=np.random.default_rng(10),
    )

    assert sampled_features.shape == (2, 3)
    assert sorted(sampled_labels.tolist()) == [0, 1]


def test_weak_label_sampling_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="matching lengths"):
        sample_weak_label_pixels(
            np.zeros((2, 3), dtype=np.float32),
            np.array([0]),
            maximum_per_class=1,
            rng=np.random.default_rng(0),
        )


def test_evaluation_collection_includes_every_site(monkeypatch):
    chip_features = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)
    chip_labels = np.array([1], dtype=np.uint8)
    monkeypatch.setattr(
        train_weak_label_baseline,
        "read_weak_labeled_chip",
        lambda row: (chip_features, chip_labels),
    )

    evaluation = train_weak_label_baseline.collect_evaluation_samples(
        [
            {"site": "branch"},
            {"site": "shadow_control"},
            {"site": "known_seed_water"},
        ]
    )

    assert set(evaluation) == {"branch", "shadow_control", "known_seed_water"}
    assert all(len(labels) == 1 for _, labels in evaluation.values())
