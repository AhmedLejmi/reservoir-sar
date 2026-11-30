from collections.abc import Sequence

import numpy as np
from scipy import ndimage


def otsu_threshold_from_histogram(histogram: Sequence[int], bin_edges: Sequence[float]) -> float:
    if len(bin_edges) != len(histogram) + 1:
        raise ValueError("The histogram must have one fewer bin than the number of bin edges.")
    if len(histogram) == 0 or any(count < 0 for count in histogram):
        raise ValueError("The histogram must contain non-negative counts.")

    total = sum(histogram)
    if total == 0:
        raise ValueError("Cannot compute an Otsu threshold from an empty histogram.")

    centers = [(bin_edges[index] + bin_edges[index + 1]) / 2 for index in range(len(histogram))]
    total_moment = sum(count * center for count, center in zip(histogram, centers))
    left_count = 0
    left_moment = 0.0
    best_score = -1.0
    best_threshold = None

    for index, (count, center) in enumerate(zip(histogram[:-1], centers[:-1])):
        left_count += count
        left_moment += count * center
        right_count = total - left_count
        if left_count == 0 or right_count == 0:
            continue

        left_mean = left_moment / left_count
        right_mean = (total_moment - left_moment) / right_count
        score = left_count * right_count * (left_mean - right_mean) ** 2
        if score > best_score:
            best_score = score
            best_threshold = bin_edges[index + 1]

    if best_threshold is None:
        raise ValueError("Otsu thresholding requires at least two occupied histogram bins.")
    return float(best_threshold)


def water_area_km2(water_pixel_count: int, pixel_area_m2: float) -> float:
    if water_pixel_count < 0:
        raise ValueError("Water pixel count cannot be negative.")
    if pixel_area_m2 <= 0:
        raise ValueError("Pixel area must be positive.")
    return water_pixel_count * pixel_area_m2 / 1_000_000


def water_component_diagnostics(
    candidate_mask, retained_mask, pixel_area_m2: float, eligible_mask=None
):
    candidate_mask = np.asarray(candidate_mask, dtype=bool)
    retained_mask = np.asarray(retained_mask, dtype=bool)
    if candidate_mask.ndim != 2 or retained_mask.ndim != 2:
        raise ValueError("Candidate and retained masks must be two-dimensional arrays.")
    if candidate_mask.shape != retained_mask.shape:
        raise ValueError("Candidate and retained masks must have matching shapes.")
    if np.any(retained_mask & ~candidate_mask):
        raise ValueError("Retained water must be a subset of candidate water.")
    if eligible_mask is None:
        eligible_mask = np.zeros(candidate_mask.shape, dtype=bool)
    else:
        eligible_mask = np.asarray(eligible_mask, dtype=bool)
        if eligible_mask.shape != candidate_mask.shape:
            raise ValueError("Eligibility mask must match the candidate mask shape.")
    if pixel_area_m2 <= 0:
        raise ValueError("Pixel area must be positive.")

    labels, component_count = ndimage.label(
        candidate_mask, structure=np.ones((3, 3), dtype=np.uint8)
    )
    retained_labels = set(np.unique(labels[retained_mask]))
    eligible_counts = np.bincount(labels[eligible_mask].ravel(), minlength=component_count + 1)
    components = []
    for component_id, component_slice in enumerate(ndimage.find_objects(labels), start=1):
        if component_slice is None:
            continue
        row_start, row_stop = component_slice[0].start, component_slice[0].stop
        column_start, column_stop = component_slice[1].start, component_slice[1].stop
        pixel_count = int(np.count_nonzero(labels[component_slice] == component_id))
        components.append(
            {
                "component_id": component_id,
                "pixel_count": pixel_count,
                "area_km2": water_area_km2(pixel_count, pixel_area_m2),
                "row_min": row_start,
                "row_max": row_stop,
                "column_min": column_start,
                "column_max": column_stop,
                "row_center": (row_start + row_stop - 1) / 2,
                "column_center": (column_start + column_stop - 1) / 2,
                "seed_connected": component_id in retained_labels,
                "eligible_overlap_pixels": int(eligible_counts[component_id]),
                "eligible_overlap_fraction": float(eligible_counts[component_id] / pixel_count),
            }
        )
    return components


def nearby_water_mask(water_mask, maximum_distance_pixels: float):
    water_mask = np.asarray(water_mask, dtype=bool)
    if water_mask.ndim != 2:
        raise ValueError("Water mask must be a two-dimensional array.")
    if maximum_distance_pixels < 0:
        raise ValueError("Maximum distance must be non-negative.")
    distance = ndimage.distance_transform_edt(~water_mask)
    return distance <= maximum_distance_pixels


def significant_removed_candidate_mask(
    candidate_mask, retained_mask, minimum_pixel_count: int, eligible_mask=None
):
    candidate_mask = np.asarray(candidate_mask, dtype=bool)
    retained_mask = np.asarray(retained_mask, dtype=bool)
    if candidate_mask.ndim != 2 or retained_mask.ndim != 2:
        raise ValueError("Candidate and retained masks must be two-dimensional arrays.")
    if candidate_mask.shape != retained_mask.shape:
        raise ValueError("Candidate and retained masks must have matching shapes.")
    if np.any(retained_mask & ~candidate_mask):
        raise ValueError("Retained water must be a subset of candidate water.")
    if eligible_mask is None:
        eligible_mask = np.ones(candidate_mask.shape, dtype=bool)
    else:
        eligible_mask = np.asarray(eligible_mask, dtype=bool)
        if eligible_mask.shape != candidate_mask.shape:
            raise ValueError("Eligibility mask must match the candidate mask shape.")
    if minimum_pixel_count < 1:
        raise ValueError("Minimum component size must be at least one pixel.")

    labels, component_count = ndimage.label(
        candidate_mask, structure=np.ones((3, 3), dtype=np.uint8)
    )
    component_sizes = np.bincount(labels.ravel(), minlength=component_count + 1)
    retained_labels = np.zeros(component_count + 1, dtype=bool)
    retained_labels[np.unique(labels[retained_mask])] = True
    eligible_labels = np.zeros(component_count + 1, dtype=bool)
    eligible_labels[np.unique(labels[eligible_mask])] = True
    component_ids = np.arange(component_count + 1)
    removed_ids = component_ids[
        (component_sizes >= minimum_pixel_count) & ~retained_labels & eligible_labels
    ]
    removed_ids = removed_ids[removed_ids != 0]
    return np.isin(labels, removed_ids)


def retain_seed_connected_water(water_mask, seed_pixels: Sequence[tuple[int, int]]):
    water_mask = np.asarray(water_mask, dtype=bool)
    if water_mask.ndim != 2:
        raise ValueError("Water mask must be a two-dimensional array.")
    if not seed_pixels:
        raise ValueError("At least one connected-water seed is required.")

    labels, _ = ndimage.label(water_mask, structure=np.ones((3, 3), dtype=np.uint8))
    seed_labels = set()
    active_seed_count = 0
    for seed_row, seed_column in seed_pixels:
        if not (0 <= seed_row < water_mask.shape[0] and 0 <= seed_column < water_mask.shape[1]):
            raise ValueError("Seed pixel is outside the water mask.")
        if water_mask[seed_row, seed_column]:
            seed_labels.add(labels[seed_row, seed_column])
            active_seed_count += 1

    if not seed_labels:
        raise ValueError("None of the connected-water seeds are classified as water in this scene.")
    return np.isin(labels, list(seed_labels)), active_seed_count
