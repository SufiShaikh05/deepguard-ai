"""M1.3: do real and fake images differ in simple image-quality properties?"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.transforms import resize_image

SHORTCUT_SPLITS = ("train", "val")  # the test split is never measured here

# Features computed from pixels/bytes. JPEG header fields come from the manifest.
PIXEL_FEATURES = ["width", "height", "aspect_ratio", "file_size", "bytes_per_pixel",
                  "laplacian_var_native", "laplacian_var_model_input", "entropy",
                  "high_freq_energy_ratio", "blockiness", "saturation_mean",
                  "mean_r", "mean_g", "mean_b", "contrast_std"]
JPEG_FEATURES = ["jpeg_qtable_mean", "jpeg_subsampling", "jpeg_progressive"]
FEATURES = PIXEL_FEATURES + JPEG_FEATURES


def _laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _high_frequency_ratio(gray224: np.ndarray) -> float:
    coefficients = cv2.dct(gray224.astype(np.float32)) ** 2
    u, v = np.indices(coefficients.shape)
    radius = np.hypot(u, v)
    coefficients[0, 0] = 0.0
    total = float(coefficients.sum())
    return float(coefficients[radius > 112].sum()) / total if total > 0 else 0.0


def _blockiness(gray: np.ndarray) -> float:
    """Mean step across 8-pixel JPEG block edges divided by the mean step elsewhere."""
    ratios = []
    for axis in (0, 1):
        steps = np.abs(np.diff(gray.astype(np.float32), axis=axis))
        edge = (np.arange(steps.shape[axis]) % 8) == 7
        if edge.any() and (~edge).any():
            on = np.compress(edge, steps, axis=axis).mean()
            off = np.compress(~edge, steps, axis=axis).mean()
            ratios.append(float(on) / (float(off) + 1e-6))
    return float(np.mean(ratios)) if ratios else 1.0


def image_features(record: dict, data_dir: Path) -> dict:
    with Image.open(Path(data_dir) / record["relative_path"]) as image:
        rgb_image = image.convert("RGB")
    rgb = np.asarray(rgb_image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray224 = cv2.cvtColor(np.asarray(resize_image(rgb_image, 224)), cv2.COLOR_RGB2GRAY)
    histogram = np.bincount(gray.ravel(), minlength=256) / gray.size
    nonzero = histogram[histogram > 0]
    height, width = gray.shape
    size = int(record["file_size"])
    values = {
        "width": width, "height": height, "aspect_ratio": width / height,
        "file_size": size, "bytes_per_pixel": size / (width * height),
        "laplacian_var_native": _laplacian_variance(gray),
        "laplacian_var_model_input": _laplacian_variance(gray224),
        "entropy": float(-(nonzero * np.log2(nonzero)).sum()),
        "high_freq_energy_ratio": _high_frequency_ratio(gray224),
        "blockiness": _blockiness(gray),
        "saturation_mean": float(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1].mean()),
        "mean_r": float(rgb[:, :, 0].mean()), "mean_g": float(rgb[:, :, 1].mean()),
        "mean_b": float(rgb[:, :, 2].mean()), "contrast_std": float(gray.std()),
    }
    for name in JPEG_FEATURES:
        raw = record.get(name, "")
        values[name] = float(raw) if raw not in ("", None) else -1.0
    return {"relative_path": record["relative_path"], "split": record["split"],
            "label": record["label"], "pair_id": record["pair_id"],
            "component_id": record["component_id"], **values}


def extract_features(records: list[dict], data_dir: Path, workers: int = 4) -> list[dict]:
    records = [r for r in records if r["split"] in SHORTCUT_SPLITS]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(lambda r: image_features(r, data_dir), records))


def cluster_ci(differences: np.ndarray, clusters: list, resamples: int, seed: int):
    """95% CI of the mean paired difference, resampling whole graph components."""
    _, codes = np.unique(np.asarray(clusters), return_inverse=True)
    sums = np.bincount(codes, weights=differences)
    sizes = np.bincount(codes).astype(float)
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for i in range(resamples):
        pick = rng.integers(0, len(sums), len(sums))
        means[i] = sums[pick].sum() / sizes[pick].sum()
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _paired(rows: list[dict]):
    by_pair: dict[str, dict] = {}
    for row in rows:
        by_pair.setdefault(row["pair_id"], {})[row["label"]] = row
    keys = sorted(k for k, v in by_pair.items() if len(v) == 2)
    return ([by_pair[k]["real"] for k in keys], [by_pair[k]["fake"] for k in keys])


def analyse_shortcuts(features: list[dict], resamples: int, seed: int):
    table, per_split = [], {}
    for split in SHORTCUT_SPLITS:
        real, fake = _paired([f for f in features if f["split"] == split])
        if not real:
            continue
        clusters = [r["component_id"] for r in real]
        per_split[split] = {"pairs": len(real)}
        for name in FEATURES:
            a = np.array([r[name] for r in real], dtype=float)
            b = np.array([r[name] for r in fake], dtype=float)
            diff = b - a
            spread = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
            low, high = cluster_ci(diff, clusters, resamples, seed)
            auc = float(roc_auc_score([0] * len(a) + [1] * len(b), np.concatenate([a, b])))
            table.append({
                "split": split, "feature": name,
                "real_mean": float(a.mean()), "fake_mean": float(b.mean()),
                "real_median": float(np.median(a)), "fake_median": float(np.median(b)),
                "mean_paired_difference_fake_minus_real": float(diff.mean()),
                "ci95_low": low, "ci95_high": high,
                "cohens_dz": float(diff.mean()) / spread if spread > 0 else 0.0,
                "fraction_pairs_fake_greater": float((diff > 0).mean()),
                "single_feature_auc_fake_high": auc,
                "separability_auc": max(auc, 1 - auc)})

    return table, {"pairs_per_split": {k: v["pairs"] for k, v in per_split.items()},
                   "trivial_baseline": trivial_baseline(features),
                   "notes": [
                       "A class difference does not show that the CNN uses that property.",
                       "CIs are uncorrected for testing many features.",
                       "The test split is deliberately excluded from this analysis."]}


def trivial_baseline(features: list[dict]) -> dict:
    """Logistic regression on hand-made statistics: fit on train, score on val. No test data."""
    train = [f for f in features if f["split"] == "train"]
    val = [f for f in features if f["split"] == "val"]
    if not train or not val:
        return {"status": "skipped: train and val features are both required"}
    y_train = np.array([f["label"] == "fake" for f in train], dtype=int)
    y_val = np.array([f["label"] == "fake" for f in val], dtype=int)
    groups = {"all_features": FEATURES,
              "container_only": ["width", "height", "file_size", "bytes_per_pixel", *JPEG_FEATURES],
              "sharpness_only": ["laplacian_var_native", "laplacian_var_model_input",
                                 "high_freq_energy_ratio"]}
    result = {"fit_split": "train", "scored_split": "val"}
    for group, names in groups.items():
        x_train = np.array([[f[n] for n in names] for f in train], dtype=float)
        x_val = np.array([[f[n] for n in names] for f in val], dtype=float)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        model.fit(x_train, y_train)
        probability = model.predict_proba(x_val)[:, 1]
        result[group] = {"val_accuracy": float(((probability > 0.5) == y_val).mean()),
                         "val_roc_auc": float(roc_auc_score(y_val, probability))}
    return result
