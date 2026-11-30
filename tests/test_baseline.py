import numpy as np
import pytest

from reservoir_sar.baseline import (
    nearby_water_mask,
    otsu_threshold_from_histogram,
    retain_seed_connected_water,
    significant_removed_candidate_mask,
    water_area_km2,
    water_component_diagnostics,
)


def test_otsu_threshold_separates_two_histogram_modes():
    threshold = otsu_threshold_from_histogram(np.array([10, 0, 0, 10]), [0, 1, 2, 3, 4])

    assert 0 < threshold < 4


def test_otsu_threshold_rejects_empty_or_single_class_histograms():
    with pytest.raises(ValueError, match="empty histogram"):
        otsu_threshold_from_histogram([0, 0], [0, 1, 2])

    with pytest.raises(ValueError, match="two occupied"):
        otsu_threshold_from_histogram([0, 5], [0, 1, 2])


def test_water_area_uses_pixel_area_in_square_metres():
    assert water_area_km2(2_000, 100) == pytest.approx(0.2)


def test_seed_connected_filter_keeps_components_from_multiple_seeds():
    water = np.array(
        [
            [0, 0, 1, 1, 0],
            [0, 0, 0, 1, 0],
            [1, 1, 0, 0, 0],
        ],
        dtype=bool,
    )

    connected, active_seed_count = retain_seed_connected_water(
        water,
        [(0, 2), (2, 0), (1, 4)],
    )

    assert connected.sum() == 5
    assert active_seed_count == 2
    assert not connected[1, 4]


def test_seed_connected_filter_rejects_when_all_seeds_are_dry():
    with pytest.raises(ValueError, match="None of the connected-water seeds"):
        retain_seed_connected_water(np.zeros((3, 3), dtype=bool), [(1, 1), (2, 2)])


def test_component_diagnostics_identify_disconnected_candidates():
    candidates = np.array(
        [
            [1, 1, 0, 0, 1],
            [1, 0, 0, 0, 1],
            [0, 0, 1, 0, 0],
        ],
        dtype=bool,
    )
    retained = candidates.copy()
    retained[2, 2] = False

    reference = np.zeros_like(candidates)
    reference[0, 0] = True
    components = water_component_diagnostics(candidates, retained, 100, reference)

    assert len(components) == 3
    assert components[0]["pixel_count"] == 3
    assert components[0]["area_km2"] == pytest.approx(0.0003)
    assert components[0]["seed_connected"]
    assert components[0]["eligible_overlap_pixels"] == 1
    assert components[0]["eligible_overlap_fraction"] == pytest.approx(1 / 3)
    assert components[2]["pixel_count"] == 1
    assert not components[2]["seed_connected"]


def test_significant_removed_mask_excludes_small_components_and_retained_water():
    candidates = np.array(
        [
            [1, 1, 1, 0, 1, 1, 1, 0, 1],
            [1, 1, 1, 0, 1, 1, 1, 0, 0],
        ],
        dtype=bool,
    )
    retained = np.zeros_like(candidates)
    retained[:, 4:7] = candidates[:, 4:7]

    removed = significant_removed_candidate_mask(candidates, retained, 4)

    assert removed.sum() == 6
    assert not removed[0, 4]
    assert not removed[0, 8]


def test_significant_removed_mask_requires_eligibility_overlap():
    candidates = np.array([[1, 1, 0, 0, 1, 1]], dtype=bool)
    retained = np.array([[1, 1, 0, 0, 0, 0]], dtype=bool)
    eligible = np.array([[0, 0, 0, 0, 1, 0]], dtype=bool)

    removed = significant_removed_candidate_mask(candidates, retained, 2, eligible)

    assert removed.tolist() == [[False, False, False, False, True, True]]


def test_nearby_water_mask_uses_pixel_distance():
    water = np.zeros((5, 5), dtype=bool)
    water[2, 2] = True

    nearby = nearby_water_mask(water, 1.5)

    assert nearby[2, 3]
    assert not nearby[0, 0]
