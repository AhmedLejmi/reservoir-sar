import csv
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform as transform_coords
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reservoir_sar.branch_benchmark import (
    binary_metrics,
    classify_optical_support,
    local_support_prediction,
)

EVIDENCE_DIR = ROOT / "docs" / "evidence" / "component-review"
ROBUSTNESS_PATH = ROOT / "data" / "processed" / "shasta_branch_seed_robustness.csv"
OPTICAL_PATH = EVIDENCE_DIR / "branch-seed-optical-summary.csv"
OUTPUT_PATH = EVIDENCE_DIR / "branch-specific-benchmark.csv"
LOCAL_SUPPORT_RADIUS_M = 40.0


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def candidate_component_distance(mask_path, candidate_lonlat, expected_added_pixels):
    with rasterio.open(mask_path) as source:
        mask = source.read(1) == 1
        x, y = transform_coords(
            "EPSG:4326", source.crs, [candidate_lonlat[0]], [candidate_lonlat[1]]
        )
        candidate_column, candidate_row = (~source.transform) * (x[0], y[0])
        candidate_row = int(np.floor(candidate_row))
        candidate_column = int(np.floor(candidate_column))
        labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
        component_id = labels[candidate_row, candidate_column]
        if component_id == 0:
            if expected_added_pixels:
                raise ValueError("Candidate is inactive but the summary reports added pixels.")
            return None, 0

        candidate_component = labels == component_id
        component_pixels = int(candidate_component.sum())
        if component_pixels != expected_added_pixels:
            raise ValueError(
                "Candidate component size does not match the recorded counterfactual area: "
                f"{component_pixels} != {expected_added_pixels}."
            )
        existing_water = mask & ~candidate_component
        if not existing_water.any():
            return None, component_pixels

        distance = ndimage.distance_transform_edt(
            ~existing_water,
            sampling=(abs(source.transform.e), abs(source.transform.a)),
        )
        return float(distance[candidate_component].min()), component_pixels


def make_benchmark_rows(robustness_rows, optical_rows):
    optical_by_target = {row["target"]: row for row in optical_rows}
    if len(optical_by_target) != len(optical_rows):
        raise ValueError("Optical summary contains duplicate target rows.")
    if {row["target"] for row in robustness_rows} != set(optical_by_target):
        raise ValueError("Robustness and optical summaries must contain the same six targets.")

    output = []
    for sar in robustness_rows:
        optical = optical_by_target[sar["target"]]
        label = classify_optical_support(
            float(optical["mndwi_positive_fraction_150m"]),
            float(optical["scl_water_fraction_150m"]),
            float(optical["clear_fraction_150m"]),
            int(optical["offset_days"]),
        )
        candidate_lonlat = tuple(float(value) for value in sar["comparison_seed_lonlat"].split(","))
        mask_path = ROOT / Path(sar["mask_path"])
        distance_m, component_pixels = candidate_component_distance(
            mask_path,
            candidate_lonlat,
            int(sar["comparison_seed_added_pixel_count"]),
        )
        seed_active = sar["comparison_seed_active"].lower() == "true"
        output.append(
            {
                "target": sar["target"],
                "sar_date": sar["scene_date"],
                "storage_percentile": sar["storage_percentile"],
                "gauge_storage_af": sar["gauge_storage_af"],
                "s2_date": optical["s2_date"],
                "s2_offset_days": optical["offset_days"],
                "s2_clear_fraction_150m": optical["clear_fraction_150m"],
                "mndwi_at_seed": optical["mndwi_at_seed"],
                "mndwi_positive_fraction_150m": optical["mndwi_positive_fraction_150m"],
                "scl_water_fraction_150m": optical["scl_water_fraction_150m"],
                "reference_label": label,
                "reference_basis": "Sentinel-2 MNDWI and SCL support heuristic; not ground truth",
                "seed_active": seed_active,
                "seed_added_area_km2": sar["comparison_seed_added_area_km2"],
                "candidate_component_pixels": component_pixels,
                "distance_to_original_seed_water_m": distance_m,
                "local_support_40m_prediction": local_support_prediction(
                    seed_active, distance_m, LOCAL_SUPPORT_RADIUS_M
                ),
                "mask_path": sar["mask_path"].replace("\\", "/"),
            }
        )
    return output


def print_assessment(rows):
    decisive = [row for row in rows if row["reference_label"] != "ambiguous"]
    labels = [row["reference_label"] == "water_supported" for row in decisive]
    seed_predictions = [row["seed_active"] for row in decisive]
    support_predictions = [row["local_support_40m_prediction"] for row in decisive]
    print(f"Reference labels: {len(decisive)} decisive, {len(rows) - len(decisive)} ambiguous.")
    for name, predictions in (
        ("Static seed", seed_predictions),
        ("40 m local support", support_predictions),
    ):
        metrics = binary_metrics(labels, predictions)
        print(
            f"{name}: accuracy {metrics['accuracy']:.2f}, precision {metrics['precision']:.2f}, "
            f"recall {metrics['recall']:.2f} "
            f"(TP {metrics['true_positive']}, FP {metrics['false_positive']}, "
            f"TN {metrics['true_negative']}, FN {metrics['false_negative']})."
        )


def main():
    robustness_rows = read_csv(ROBUSTNESS_PATH)
    optical_rows = read_csv(OPTICAL_PATH)
    rows = make_benchmark_rows(robustness_rows, optical_rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} benchmark rows to {OUTPUT_PATH.relative_to(ROOT)}.")
    print_assessment(rows)
    for row in rows:
        distance = row["distance_to_original_seed_water_m"]
        formatted_distance = "inactive" if distance is None else f"{distance:.1f} m"
        print(
            f"{row['target']}: {row['reference_label']}; seed active={row['seed_active']}; "
            f"distance={formatted_distance}; "
            f"40 m rule={row['local_support_40m_prediction']}"
        )


if __name__ == "__main__":
    main()
