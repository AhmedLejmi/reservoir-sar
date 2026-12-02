import numpy as np


def radar_feature_matrix(radar_bands, nodata: float = -9999.0):
    radar = np.asarray(radar_bands, dtype=np.float32)
    if radar.ndim != 3 or radar.shape[0] != 2:
        raise ValueError("Radar input must have shape (2, height, width) for VV and VH.")

    vv, vh = radar
    valid = np.isfinite(vv) & np.isfinite(vh) & (vv != nodata) & (vh != nodata)
    features = np.stack((vv, vh, vv - vh), axis=-1).reshape(-1, 3)
    return features, valid.ravel()


def sample_weak_label_pixels(features, labels, maximum_per_class: int, rng):
    feature_matrix = np.asarray(features, dtype=np.float32)
    targets = np.asarray(labels).reshape(-1)
    if feature_matrix.ndim != 2 or feature_matrix.shape[0] != targets.size:
        raise ValueError("Feature rows and label pixels must have matching lengths.")
    if maximum_per_class < 1:
        raise ValueError("Maximum samples per class must be positive.")

    selected = []
    for class_value in (0, 1):
        indices = np.flatnonzero(targets == class_value)
        if indices.size > maximum_per_class:
            indices = rng.choice(indices, size=maximum_per_class, replace=False)
        selected.append(indices)
    selected_indices = np.concatenate(selected)
    if selected_indices.size:
        rng.shuffle(selected_indices)
    return feature_matrix[selected_indices], targets[selected_indices].astype(np.uint8)
