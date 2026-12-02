import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reservoir_sar.weak_label_model import radar_feature_matrix, sample_weak_label_pixels

MANIFEST_PATH = ROOT / "data" / "labeling" / "chip_manifest.csv"
MODEL_PATH = ROOT / "data" / "models" / "shasta_rf_weaklabels.joblib"
METRICS_PATH = ROOT / "data" / "processed" / "shasta_rf_weaklabel_metrics.json"
RANDOM_STATE = 20261202
MAX_SAMPLES_PER_CLASS_PER_CHIP = 2_000


def split_scene_groups(manifest):
    storage_groups = sorted(
        manifest.loc[
            manifest["sampling_group"] == "storage_stratified_holdout", "scene_group"
        ].unique()
    )
    positive_groups = sorted(
        manifest.loc[manifest["sampling_group"] == "positive_enrichment", "scene_group"].unique()
    )
    if len(storage_groups) < 5 or not positive_groups:
        raise ValueError("Expected storage-stratified and positive-enrichment scene groups.")

    train_groups, storage_validation_groups = train_test_split(
        storage_groups,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )
    train_groups = set(train_groups)
    validation_groups = set(storage_validation_groups) | set(positive_groups)
    if train_groups & validation_groups:
        raise RuntimeError("Scene-group split contains leakage.")
    return train_groups, validation_groups


def read_weak_labeled_chip(row):
    radar_path = ROOT / Path(row["radar_chip"])
    weak_label_path = ROOT / Path(row["s2_weak_label_suggestion"])
    with rasterio.open(radar_path) as source:
        radar = source.read()
        nodata = source.nodata
    with rasterio.open(weak_label_path) as source:
        labels = source.read(1).ravel()

    features, valid_radar = radar_feature_matrix(radar, nodata=nodata or -9999.0)
    valid = valid_radar & np.isin(labels, (0, 1))
    return features[valid], labels[valid].astype(np.uint8)


def collect_training_samples(rows):
    random = np.random.default_rng(RANDOM_STATE)
    features_by_chip = []
    labels_by_chip = []
    for row in rows:
        features, labels = read_weak_labeled_chip(row)
        sampled_features, sampled_labels = sample_weak_label_pixels(
            features,
            labels,
            MAX_SAMPLES_PER_CLASS_PER_CHIP,
            random,
        )
        if sampled_labels.size:
            features_by_chip.append(sampled_features)
            labels_by_chip.append(sampled_labels)

    if not labels_by_chip:
        raise ValueError("No valid weak-labeled pixels were found in the training split.")
    return np.concatenate(features_by_chip), np.concatenate(labels_by_chip)


def collect_evaluation_samples(rows):
    features_by_site = {}
    labels_by_site = {}
    for row in rows:
        features, labels = read_weak_labeled_chip(row)
        site = row["site"]
        features_by_site.setdefault(site, []).append(features)
        labels_by_site.setdefault(site, []).append(labels)
    return {
        site: (np.concatenate(features), np.concatenate(labels_by_site[site]))
        for site, features in features_by_site.items()
    }


def score_predictions(labels, predictions):
    matrix = confusion_matrix(labels, predictions, labels=(0, 1))
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    target_water_fraction = float(np.mean(labels == 1))
    predicted_water_fraction = float(np.mean(predictions == 1))
    return {
        "pixels": int(labels.size),
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_positive": int(true_positive),
        "accuracy_vs_weak_labels": float(accuracy_score(labels, predictions)),
        "precision_vs_weak_labels": float(precision_score(labels, predictions, zero_division=0)),
        "recall_vs_weak_labels": float(recall_score(labels, predictions, zero_division=0)),
        "f1_vs_weak_labels": float(f1_score(labels, predictions, zero_division=0)),
        "iou_vs_weak_labels": float(jaccard_score(labels, predictions, zero_division=0)),
        "weak_label_water_fraction": target_water_fraction,
        "predicted_water_fraction": predicted_water_fraction,
        "water_fraction_absolute_difference": abs(predicted_water_fraction - target_water_fraction),
    }


def main():
    manifest = pd.read_csv(MANIFEST_PATH)
    if manifest.empty or (manifest["label_status"] != "unreviewed").any():
        raise ValueError("Expected the complete, unreviewed chip manifest.")
    if manifest["chip_id"].duplicated().any():
        raise ValueError("Chip manifest contains duplicate chip IDs.")

    train_groups, validation_groups = split_scene_groups(manifest)
    training_rows = manifest.loc[manifest["scene_group"].isin(train_groups)].to_dict("records")
    validation_rows = manifest.loc[manifest["scene_group"].isin(validation_groups)].to_dict(
        "records"
    )
    if not training_rows or not validation_rows:
        raise ValueError("Scene-group split produced an empty partition.")

    train_features, train_labels = collect_training_samples(training_rows)
    if set(np.unique(train_labels)) != {0, 1}:
        raise ValueError("Training split must contain weak-label land and water examples.")

    model = RandomForestClassifier(
        n_estimators=120,
        max_depth=18,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    model.fit(train_features, train_labels)

    evaluation = collect_evaluation_samples(validation_rows)
    overall_labels = np.concatenate([labels for _, labels in evaluation.values()])
    overall_features = np.concatenate([features for features, _ in evaluation.values()])
    overall_predictions = model.predict(overall_features)
    by_site = {}
    cursor = 0
    for site, (features, labels) in evaluation.items():
        predictions = overall_predictions[cursor : cursor + len(labels)]
        by_site[site] = score_predictions(labels, predictions)
        cursor += len(labels)

    summary = {
        "status": "exploratory_weak_label_baseline_not_ground_truth_validation",
        "label_source": "Sentinel-2 SCL/MNDWI heuristic suggestions",
        "label_status": "unreviewed",
        "split_method": "scene-grouped; positive-enrichment scenes reserved for development validation",
        "random_state": RANDOM_STATE,
        "training_scene_groups": sorted(train_groups),
        "validation_scene_groups": sorted(validation_groups),
        "training_chips": len(training_rows),
        "validation_chips": len(validation_rows),
        "training_pixels_sampled": int(train_labels.size),
        "training_land_pixels": int(np.count_nonzero(train_labels == 0)),
        "training_water_pixels": int(np.count_nonzero(train_labels == 1)),
        "overall_validation_vs_weak_labels": score_predictions(overall_labels, overall_predictions),
        "validation_by_site_vs_weak_labels": by_site,
        "model": {
            "type": "RandomForestClassifier",
            "n_estimators": 120,
            "max_depth": 18,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "class_weight": "balanced_subsample",
            "features": ["VV_dB", "VH_dB", "VV_minus_VH_dB"],
        },
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Training scenes: {len(train_groups)}; validation scenes: {len(validation_groups)}")
    print(f"Sampled training pixels: {train_labels.size:,}")
    print(json.dumps(summary["overall_validation_vs_weak_labels"], indent=2))
    print(f"Saved exploratory model to {MODEL_PATH.relative_to(ROOT)}")
    print(f"Saved weak-label agreement metrics to {METRICS_PATH.relative_to(ROOT)}")
    print(
        "These metrics measure agreement with unreviewed S2 suggestions, not true water accuracy."
    )


if __name__ == "__main__":
    main()
