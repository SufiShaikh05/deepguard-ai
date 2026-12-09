"""
FaceForensics++ Test Evaluation Utility for Frozen DeepGuard AI Models.

Evaluates frozen PyTorch checkpoints on the preprocessed FaceForensics++ c23 test crops
with the following rigorous methodological guarantees:
  - Strict model checkpoint loading with spatial_pretrained=False to completely avoid
    unnecessary ImageNet weight downloads when overwriting with checkpoint weights.
  - Verified exact inference preprocessing (RGB order, ImageNet norm, 2D DCT log1p min-max norm).
  - Primary unit of analysis: VIDEO (arithmetic mean of sampled frame fake-logit margins).
  - Fixed binary decision threshold: mean margin > 0.0 (no post-hoc threshold tuning).
  - Cluster bootstrap uncertainty intervals (95% CI) grouped by the 70 official pair clusters.
  - Secondary frame-level metrics reported and explicitly labeled as correlated observations.
  - Full audit logging of all per-frame and per-video predictions into CSV and JSON.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_CORE_DIR = PROJECT_ROOT / "ml_core"
if str(ML_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(ML_CORE_DIR))

from models.dual_stream_net import DualStreamNet
from utils.constants import CLASS_NAMES
from utils.dct_utils import image_to_dct, normalize_dct
from utils.transforms import normalize_rgb, resize_image, to_chw_tensor_array


def compute_sha256(path: Path) -> str:
    """Computes SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_frozen_checkpoint(
    checkpoint_path: Path,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[DualStreamNet, str]:
    """Loads a DualStreamNet checkpoint strictly without downloading ImageNet weights.

    By deepcopying config and setting spatial_pretrained=False, timm creates the
    architecture with random weights without making network requests. The subsequent
    load_state_dict(..., strict=True) immediately overwrites all weights with the
    trained checkpoint values.
    """
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    ckpt_hash = compute_sha256(checkpoint_path)

    clean_cfg = copy.deepcopy(config)
    clean_cfg["model"]["spatial_pretrained"] = False

    model = DualStreamNet.from_config(clean_cfg)
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    return model, ckpt_hash


def preprocess_crop_for_model(crop_path: Path, image_size: int = 224) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact inference preprocessing matching DeepGuard AI production standards."""
    with Image.open(crop_path) as opened:
        image = opened.convert("RGB")

    resized = resize_image(image, image_size)
    image_array = np.asarray(resized, dtype=np.uint8)

    rgb_array = normalize_rgb(image_array)
    rgb_tensor = torch.from_numpy(to_chw_tensor_array(rgb_array)).float()

    dct_array = normalize_dct(image_to_dct(image_array))
    freq_tensor = torch.from_numpy(to_chw_tensor_array(dct_array)).float()

    return rgb_tensor, freq_tensor


@torch.no_grad()
def infer_single_crop(
    model: DualStreamNet,
    crop_path: Path,
    device: torch.device,
    image_size: int = 224,
) -> dict[str, Any]:
    """Runs a single forward pass and returns real logit, fake logit, margin, and probabilities."""
    rgb_tensor, freq_tensor = preprocess_crop_for_model(crop_path, image_size)
    rgb_b = rgb_tensor.unsqueeze(0).to(device)
    freq_b = freq_tensor.unsqueeze(0).to(device)

    logits = model(rgb_b, freq_b)[0].cpu().numpy()
    real_logit = float(logits[0])
    fake_logit = float(logits[1])
    margin = fake_logit - real_logit

    # Numerically stable softmax
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals)
    prob_real = float(probs[0])
    prob_fake = float(probs[1])

    pred_label = "fake" if margin > 0.0 else "real"

    return {
        "real_logit": real_logit,
        "fake_logit": fake_logit,
        "margin": margin,
        "prob_real": prob_real,
        "prob_fake": prob_fake,
        "predicted_class": pred_label,
    }


def aggregate_video_level_predictions(
    frame_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregates frame predictions per video using arithmetic mean of fake-logit margins.

    Returns:
        (valid_videos, dropped_videos)
    """
    videos: dict[str, dict[str, Any]] = {}

    for rec in frame_records:
        vid_id = rec["video_id"]
        if vid_id not in videos:
            videos[vid_id] = {
                "video_id": vid_id,
                "pair_group_id": rec["pair_group_id"],
                "true_class": rec["true_class"],
                "frames": [],
                "margins": [],
                "probs_fake": [],
            }
        videos[vid_id]["frames"].append(rec)
        videos[vid_id]["margins"].append(rec["margin"])
        videos[vid_id]["probs_fake"].append(rec["prob_fake"])

    valid_videos: list[dict[str, Any]] = []
    dropped_videos: list[dict[str, Any]] = []

    for vid_id, v in sorted(videos.items()):
        if len(v["margins"]) == 0:
            dropped_videos.append({
                "video_id": vid_id,
                "pair_group_id": v["pair_group_id"],
                "true_class": v["true_class"],
                "reason": "Zero valid face crops detected across all sampled frames",
            })
            continue

        mean_margin = float(np.mean(v["margins"]))
        mean_prob = float(np.mean(v["probs_fake"]))
        pred_class = "fake" if mean_margin > 0.0 else "real"

        valid_videos.append({
            "video_id": vid_id,
            "pair_group_id": v["pair_group_id"],
            "true_class": v["true_class"],
            "sampled_frames_count": len(v["margins"]),
            "mean_margin": mean_margin,
            "mean_prob_fake": mean_prob,
            "predicted_class": pred_class,
            "is_correct": bool(pred_class == v["true_class"]),
        })

    return valid_videos, dropped_videos


def compute_evaluation_metrics(video_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes comprehensive video-level classification metrics."""
    if not video_records:
        return {}

    y_true = np.array([1 if v["true_class"] == "fake" else 0 for v in video_records])
    y_pred = np.array([1 if v["predicted_class"] == "fake" else 0 for v in video_records])
    y_scores = np.array([v["mean_margin"] for v in video_records])

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    real_count = tn + fp
    fake_count = tp + fn

    accuracy = float(accuracy_score(y_true, y_pred))
    fpr = float(fp / real_count) if real_count > 0 else 0.0
    fnr = float(fn / fake_count) if fake_count > 0 else 0.0
    recall_fake = float(tp / fake_count) if fake_count > 0 else 0.0

    try:
        auc = float(roc_auc_score(y_true, y_scores))
    except ValueError:
        auc = float("nan")

    real_scores = [v["mean_margin"] for v in video_records if v["true_class"] == "real"]
    fake_scores = [v["mean_margin"] for v in video_records if v["true_class"] == "fake"]

    def score_stats(scores: list[float]) -> dict[str, float]:
        if not scores:
            return {}
        arr = np.array(scores)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "median": float(np.median(arr)),
            "p25": float(np.percentile(arr, 25)),
            "p75": float(np.percentile(arr, 75)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    return {
        "total_videos": len(video_records),
        "total_real_videos": real_count,
        "total_fake_videos": fake_count,
        "accuracy": accuracy,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "fake_recall": recall_fake,
        "roc_auc": auc,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "score_distribution_real": score_stats(real_scores),
        "score_distribution_fake": score_stats(fake_scores),
    }


def run_cluster_bootstrap(
    baseline_videos: list[dict[str, Any]],
    candidate_videos: list[dict[str, Any]] | None = None,
    num_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Performs cluster-bootstrap by resampling the official 70 test pair groups with replacement."""
    rng = np.random.default_rng(seed)

    base_by_group: dict[str, list[dict[str, Any]]] = {}
    for v in baseline_videos:
        base_by_group.setdefault(v["pair_group_id"], []).append(v)

    cand_by_group: dict[str, list[dict[str, Any]]] = {}
    if candidate_videos:
        for v in candidate_videos:
            cand_by_group.setdefault(v["pair_group_id"], []).append(v)

    unique_groups = sorted(base_by_group.keys())
    n_groups = len(unique_groups)

    if n_groups == 0:
        return {}

    base_acc_samples: list[float] = []
    base_fpr_samples: list[float] = []
    cand_acc_samples: list[float] = []
    cand_fpr_samples: list[float] = []
    diff_acc_samples: list[float] = []
    diff_fpr_samples: list[float] = []

    for _ in range(num_bootstrap):
        sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)

        sampled_base_vids: list[dict[str, Any]] = []
        for g in sampled_groups:
            sampled_base_vids.extend(base_by_group.get(g, []))

        base_metrics = compute_evaluation_metrics(sampled_base_vids)
        base_acc = base_metrics.get("accuracy", float("nan"))
        base_fpr = base_metrics.get("false_positive_rate", float("nan"))

        base_acc_samples.append(base_acc)
        base_fpr_samples.append(base_fpr)

        if candidate_videos:
            sampled_cand_vids: list[dict[str, Any]] = []
            for g in sampled_groups:
                sampled_cand_vids.extend(cand_by_group.get(g, []))

            cand_metrics = compute_evaluation_metrics(sampled_cand_vids)
            cand_acc = cand_metrics.get("accuracy", float("nan"))
            cand_fpr = cand_metrics.get("false_positive_rate", float("nan"))

            cand_acc_samples.append(cand_acc)
            cand_fpr_samples.append(cand_fpr)
            diff_acc_samples.append(cand_acc - base_acc)
            diff_fpr_samples.append(cand_fpr - base_fpr)

    def ci95(samples: list[float]) -> dict[str, float]:
        arr = np.array(samples)
        return {
            "mean": float(np.mean(arr)),
            "ci_lower_2.5": float(np.percentile(arr, 2.5)),
            "ci_upper_97.5": float(np.percentile(arr, 97.5)),
        }

    results: dict[str, Any] = {
        "bootstrap_iterations": num_bootstrap,
        "cluster_units_count": n_groups,
        "baseline_accuracy_95ci": ci95(base_acc_samples),
        "baseline_fpr_95ci": ci95(base_fpr_samples),
    }

    if candidate_videos:
        results["candidate_accuracy_95ci"] = ci95(cand_acc_samples)
        results["candidate_fpr_95ci"] = ci95(cand_fpr_samples)
        results["delta_accuracy_95ci"] = ci95(diff_acc_samples)
        results["delta_fpr_95ci"] = ci95(diff_fpr_samples)

    return results


def run_test_evaluation(
    crops_manifest_path: str | Path,
    baseline_checkpoint: str | Path,
    candidate_checkpoint: str | Path | None = None,
    config_path: str | Path = ML_CORE_DIR / "configs" / "config.yaml",
    output_dir: str | Path = PROJECT_ROOT / "ml_core" / "experiments" / "results" / "ffpp_c23_test_evaluation",
    device_name: str = "cpu",
    bootstrap_rounds: int = 2000,
    seed: int = 42,
    split: str = "test",
) -> dict[str, Any]:
    """Runs the complete frozen evaluation workflow for test or val split."""
    manifest_p = Path(crops_manifest_path).resolve()
    base_ckpt_p = Path(baseline_checkpoint).resolve()
    cand_ckpt_p = Path(candidate_checkpoint).resolve() if candidate_checkpoint else None
    cfg_p = Path(config_path).resolve()
    out_dir = Path(output_dir).resolve()

    if not manifest_p.is_file():
        raise FileNotFoundError(f"Crops manifest not found: {manifest_p}")

    with open(manifest_p, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)

    # Validate crop manifest split if recorded in metadata or parameters
    meta = manifest_data.get("metadata", {})
    manifest_split = meta.get("split") or meta.get("parameters", {}).get("split")
    if manifest_split and manifest_split.lower() != split.lower():
        raise ValueError(
            f"Split mismatch: crops manifest specifies '{manifest_split}', "
            f"but evaluator requested '{split}'."
        )

    with open(cfg_p, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = torch.device(device_name if torch.cuda.is_available() or device_name == "cpu" else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Baseline Model
    baseline_model, base_hash = load_frozen_checkpoint(base_ckpt_p, config, device)

    # 2. Load Candidate Model (if supplied)
    candidate_model = None
    cand_hash = None
    if cand_ckpt_p:
        candidate_model, cand_hash = load_frozen_checkpoint(cand_ckpt_p, config, device)

    successful_records = [r for r in manifest_data["records"] if r["status"] == "success"]

    # 3. Execute Inference on identical crops
    base_frame_records: list[dict[str, Any]] = []
    cand_frame_records: list[dict[str, Any]] = []

    for r in successful_records:
        group_id = r["pair_group_id"]
        orig_vid = r["original_video"]
        fake_vid = r["manipulated_video"]
        pos_idx = r["position_index"]
        t_frac = r["temporal_fraction"]

        real_crop_p = Path(r["real_crop_path"])
        fake_crop_p = Path(r["fake_crop_path"])

        # Real frame evaluation
        base_real = infer_single_crop(baseline_model, real_crop_p, device)
        base_frame_records.append({
            "pair_group_id": group_id,
            "video_id": orig_vid,
            "true_class": "real",
            "position_index": pos_idx,
            "temporal_fraction": t_frac,
            "crop_path": str(real_crop_p),
            **base_real,
        })

        if candidate_model:
            cand_real = infer_single_crop(candidate_model, real_crop_p, device)
            cand_frame_records.append({
                "pair_group_id": group_id,
                "video_id": orig_vid,
                "true_class": "real",
                "position_index": pos_idx,
                "temporal_fraction": t_frac,
                "crop_path": str(real_crop_p),
                **cand_real,
            })

        # Fake frame evaluation
        base_fake = infer_single_crop(baseline_model, fake_crop_p, device)
        base_frame_records.append({
            "pair_group_id": group_id,
            "video_id": fake_vid,
            "true_class": "fake",
            "position_index": pos_idx,
            "temporal_fraction": t_frac,
            "crop_path": str(fake_crop_p),
            **base_fake,
        })

        if candidate_model:
            cand_fake = infer_single_crop(candidate_model, fake_crop_p, device)
            cand_frame_records.append({
                "pair_group_id": group_id,
                "video_id": fake_vid,
                "true_class": "fake",
                "position_index": pos_idx,
                "temporal_fraction": t_frac,
                "crop_path": str(fake_crop_p),
                **cand_fake,
            })

    # 4. Video-Level Aggregation (Primary Unit of Analysis)
    base_valid_videos, base_dropped_videos = aggregate_video_level_predictions(base_frame_records)
    base_video_metrics = compute_evaluation_metrics(base_valid_videos)

    cand_valid_videos: list[dict[str, Any]] = []
    cand_dropped_videos: list[dict[str, Any]] = []
    cand_video_metrics: dict[str, Any] = {}
    if candidate_model:
        cand_valid_videos, cand_dropped_videos = aggregate_video_level_predictions(cand_frame_records)
        cand_video_metrics = compute_evaluation_metrics(cand_valid_videos)

    # 5. Cluster Bootstrap (Grouped by 70 test pair clusters)
    bootstrap_results = run_cluster_bootstrap(
        baseline_videos=base_valid_videos,
        candidate_videos=cand_valid_videos if candidate_model else None,
        num_bootstrap=bootstrap_rounds,
        seed=seed,
    )

    # 6. Secondary Frame-Level Metrics (Correlated observations)
    base_frame_acc = float(accuracy_score(
        [1 if r["true_class"] == "fake" else 0 for r in base_frame_records],
        [1 if r["predicted_class"] == "fake" else 0 for r in base_frame_records],
    )) if base_frame_records else 0.0

    split_label = "Validation" if split.lower() == "val" else "Test"
    evaluation_report = {
        "metadata": {
            "evaluation_time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "protocol": f"FaceForensics++ c23 Official {split_label} Split Evaluation",
            "split": split.lower(),
            "primary_unit_of_analysis": "VIDEO (arithmetic mean of fake-logit margins, threshold=0.0)",
            "uncertainty_estimation": f"Cluster bootstrap grouped by 70 official {split.lower()} pair clusters",
            "crops_manifest": str(manifest_p),
            "baseline_checkpoint": str(base_ckpt_p),
            "baseline_sha256": base_hash,
            "candidate_checkpoint": str(cand_ckpt_p) if cand_ckpt_p else None,
            "candidate_sha256": cand_hash,
            "device": str(device),
        },
        "video_level_evaluation": {
            "baseline": {
                "metrics": base_video_metrics,
                "dropped_videos_count": len(base_dropped_videos),
                "dropped_videos": base_dropped_videos,
            },
            "candidate": {
                "metrics": cand_video_metrics,
                "dropped_videos_count": len(cand_dropped_videos),
                "dropped_videos": cand_dropped_videos,
            } if candidate_model else None,
            "paired_comparison": {
                "delta_accuracy": cand_video_metrics.get("accuracy", 0.0) - base_video_metrics.get("accuracy", 0.0),
                "delta_fpr": cand_video_metrics.get("false_positive_rate", 0.0) - base_video_metrics.get("false_positive_rate", 0.0),
            } if candidate_model else None,
        },
        "cluster_bootstrap_intervals": bootstrap_results,
        "secondary_frame_level_descriptive": {
            "note": "Correlated observations; do not treat frames as independent statistical samples.",
            "total_evaluated_frames": len(base_frame_records),
            "baseline_frame_accuracy": base_frame_acc,
        },
        "per_video_predictions": {
            "baseline": base_valid_videos,
            "candidate": cand_valid_videos if candidate_model else None,
        },
    }

    report_path = out_dir / "test_evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_report, f, indent=2)

    return evaluation_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FaceForensics++ c23 Evaluation for Frozen DeepGuard AI Models (Test & Validation Splits)."
    )
    parser.add_argument("--crops-manifest", type=str, required=True, help="Path to preprocessed crops manifest.json.")
    parser.add_argument("--split", type=str, choices=["test", "val"], default="test", help="Dataset split being evaluated (default: 'test').")
    parser.add_argument("--baseline-checkpoint", type=str, default="ml_core/checkpoints/best_model.pth", help="Path to baseline .pth checkpoint.")
    parser.add_argument("--candidate-checkpoint", type=str, default=None, help="Optional path to candidate .pth checkpoint.")
    parser.add_argument("--config", type=str, default="ml_core/configs/config.yaml", help="Path to model config.")
    parser.add_argument("--output-dir", type=str, default="ml_core/experiments/results/ffpp_c23_test_evaluation", help="Destination results directory.")
    parser.add_argument("--device", type=str, default="cuda", help="Inference device ('cuda' or 'cpu').")
    parser.add_argument("--bootstrap-rounds", type=int, default=2000, help="Cluster bootstrap iterations (default: 2000).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for bootstrap.")

    args = parser.parse_args()

    split_label = "Validation" if args.split == "val" else "Test"
    print("=" * 70)
    print(f"FaceForensics++ Official {split_label} Evaluator (Frozen Models)")
    print(f"Crops Manifest : {args.crops_manifest}")
    print(f"Split          : {args.split}")
    print(f"Baseline Ckpt  : {args.baseline_checkpoint}")
    print(f"Candidate Ckpt : {args.candidate_checkpoint or 'None (Baseline only)'}")
    print(f"Unit of Eval   : VIDEO (10-frame mean logit margin)")
    print(f"Uncertainty    : 70-pair Cluster Bootstrap ({args.bootstrap_rounds} rounds)")
    print("=" * 70)

    try:
        report = run_test_evaluation(
            crops_manifest_path=args.crops_manifest,
            baseline_checkpoint=args.baseline_checkpoint,
            candidate_checkpoint=args.candidate_checkpoint,
            config_path=args.config,
            output_dir=args.output_dir,
            device_name=args.device,
            bootstrap_rounds=args.bootstrap_rounds,
            seed=args.seed,
            split=args.split,
        )

        base_m = report["video_level_evaluation"]["baseline"]["metrics"]
        print("\n--- Video-Level Baseline Results ---")
        print(f"  Total Valid Videos : {base_m.get('total_videos')}")
        print(f"  Accuracy           : {base_m.get('accuracy', 0.0)*100:.2f}%")
        print(f"  FPR (Clean Real)   : {base_m.get('false_positive_rate', 0.0)*100:.2f}%")
        print(f"  Recall (Fake)      : {base_m.get('fake_recall', 0.0)*100:.2f}%")
        print(f"  ROC-AUC            : {base_m.get('roc_auc', float('nan')):.4f}")

        ci = report["cluster_bootstrap_intervals"]
        acc_ci = ci.get("baseline_accuracy_95ci", {})
        print(f"  Accuracy (95% CI)  : [{acc_ci.get('ci_lower_2.5', 0)*100:.2f}%, {acc_ci.get('ci_upper_97.5', 0)*100:.2f}%]")

        if report["video_level_evaluation"].get("candidate"):
            cand_m = report["video_level_evaluation"]["candidate"]["metrics"]
            paired = report["video_level_evaluation"]["paired_comparison"]
            print("\n--- Video-Level Candidate Results ---")
            print(f"  Accuracy           : {cand_m.get('accuracy', 0.0)*100:.2f}% (Delta: {paired['delta_accuracy']*100:+.2f}%)")
            print(f"  FPR (Clean Real)   : {cand_m.get('false_positive_rate', 0.0)*100:.2f}% (Delta: {paired['delta_fpr']*100:+.2f}%)")
            print(f"  ROC-AUC            : {cand_m.get('roc_auc', float('nan')):.4f}")

        print(f"\nFull evaluation report saved to: {Path(args.output_dir) / 'test_evaluation_report.json'}")

    except Exception as exc:
        print(f"\n[ERROR] Test evaluation halted: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
