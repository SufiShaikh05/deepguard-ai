"""
Comprehensive unit tests for FaceForensics++ Official Test Evaluation Pipeline:
  - Downloader manifest parsing, exact counts (70 pairs, 280 files), URL security, resume logic.
  - MP4 container header and decode validation.
  - Preprocessing deterministic sampling, 1.3x square crop padding, failure accounting.
  - Video-level mean-logit aggregation and thresholding at margin 0.
  - Cluster bootstrap uncertainty intervals grouped by the 70 official pair clusters.
  - Strict checkpoint loading without pretrained weight network downloads.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import torch
import yaml

from experiments.ffpp_test_downloader import (
    EXPECTED_COMPRESSION,
    EXPECTED_MANIPULATED_VIDEOS_COUNT,
    EXPECTED_ORIGINAL_VIDEOS_COUNT,
    EXPECTED_TEST_PAIRS_COUNT,
    EXPECTED_TOTAL_FILES_COUNT,
    construct_download_url,
    download_single_file,
    parse_and_validate_manifest,
    validate_mp4_file,
)
from experiments.ffpp_test_preprocess import (
    compute_square_crop_box,
    compute_uniform_temporal_fractions,
    crop_image_square_with_padding,
    fraction_to_frame_index,
    run_test_preprocessing,
    sample_frame_indices,
)
from experiments.ffpp_test_evaluate import (
    aggregate_video_level_predictions,
    compute_evaluation_metrics,
    load_frozen_checkpoint,
    run_cluster_bootstrap,
    run_test_evaluation,
)
from models.dual_stream_net import DualStreamNet


def _create_mock_manifest(tmp_path: Path, num_pairs: int = 70, split: str = "test", generic_metadata: bool = False) -> Path:
    """Creates a mock manifest matching the exact official FaceForensics++ c23 manifest schema."""
    filename = f"deepfakes_c23_{split}_manifest.json"
    manifest_path = tmp_path / filename
    orig_files = []
    manip_files = []

    for i in range(num_pairs):
        t1 = f"{i * 2:03d}"
        t2 = f"{i * 2 + 1:03d}"
        orig_files.append(f"original_sequences/youtube/c23/videos/{t1}.mp4")
        orig_files.append(f"original_sequences/youtube/c23/videos/{t2}.mp4")
        manip_files.append(f"manipulated_sequences/Deepfakes/c23/videos/{t1}_{t2}.mp4")
        manip_files.append(f"manipulated_sequences/Deepfakes/c23/videos/{t2}_{t1}.mp4")

    manifest_data = {
        "dataset": "FaceForensics++",
        "split": split,
        "manipulation": "Deepfakes",
        "compression": "c23",
        "split_metadata_source": f"official_splits/{split}.json",
        "official_split_pair_count": num_pairs,
        "original_video_files": orig_files,
        "manipulated_video_files": manip_files,
        "source_video_overlap_found": False,
        "note": f"Official FaceForensics++ {split} manifest for c23 Deepfakes.",
    }

    if generic_metadata or split != "test":
        manifest_data["unique_source_video_ids"] = num_pairs * 2
    else:
        manifest_data["unique_test_source_video_ids"] = num_pairs * 2

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)
    return manifest_path


def _create_synthetic_mp4(file_path: Path, num_frames: int = 15, width: int = 320, height: int = 240) -> None:
    """Generates a real, decodable MP4 container using cv2.VideoWriter."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(file_path), fourcc, 10.0, (width, height))
    for i in range(num_frames):
        frame = np.full((height, width, 3), fill_value=int((i / num_frames) * 255), dtype=np.uint8)
        # Draw a synthetic face rectangle
        cv2.rectangle(frame, (80, 60), (160, 140), (255, 200, 180), -1)
        writer.write(frame)
    writer.release()


# -------------------------------------------------------------------------
# Test A: Downloader and Manifest Validation
# -------------------------------------------------------------------------

def test_manifest_parsing_exact_counts(tmp_path: Path):
    manifest_p = _create_mock_manifest(tmp_path, num_pairs=70)
    parsed = parse_and_validate_manifest(manifest_p)

    assert parsed["pairs_count"] == EXPECTED_TEST_PAIRS_COUNT == 70
    assert parsed["total_files_count"] == EXPECTED_TOTAL_FILES_COUNT == 280

    orig_files = [f for f in parsed["files"] if f["type"] == "original"]
    fake_files = [f for f in parsed["files"] if f["type"] == "manipulated"]
    assert len(orig_files) == EXPECTED_ORIGINAL_VIDEOS_COUNT == 140
    assert len(fake_files) == EXPECTED_MANIPULATED_VIDEOS_COUNT == 140


def test_manifest_rejects_incorrect_pair_count(tmp_path: Path):
    # Only 69 pairs = 138 original videos, 138 manipulated videos
    manifest_p = _create_mock_manifest(tmp_path, num_pairs=69)
    with pytest.raises(ValueError, match="Original video count mismatch|Manipulated video count mismatch|Expected 70"):
        parse_and_validate_manifest(manifest_p)


def test_manifest_rejects_non_c23_compression(tmp_path: Path):
    manifest_p = _create_mock_manifest(tmp_path, num_pairs=70)
    with open(manifest_p, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["compression"] = "c40"
    with open(manifest_p, "w", encoding="utf-8") as f:
        json.dump(data, f)

    with pytest.raises(ValueError, match="Unexpected compression 'c40'"):
        parse_and_validate_manifest(manifest_p)


def test_manifest_rejects_wrong_split(tmp_path: Path):
    manifest_p = _create_mock_manifest(tmp_path, num_pairs=70)
    with open(manifest_p, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["split"] = "val"
    with open(manifest_p, "w", encoding="utf-8") as f:
        json.dump(data, f)

    with pytest.raises(ValueError, match="Unexpected split 'val'"):
        parse_and_validate_manifest(manifest_p)


def test_manifest_rejects_path_traversal(tmp_path: Path):
    manifest_p = _create_mock_manifest(tmp_path, num_pairs=70)
    with open(manifest_p, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["original_video_files"][0] = "original_sequences/youtube/c23/videos/../../etc/passwd.mp4"
    with open(manifest_p, "w", encoding="utf-8") as f:
        json.dump(data, f)

    with pytest.raises(ValueError, match="Path traversal detected"):
        parse_and_validate_manifest(manifest_p)


def test_manifest_rejects_duplicate_paths(tmp_path: Path):
    manifest_p = _create_mock_manifest(tmp_path, num_pairs=70)
    with open(manifest_p, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["original_video_files"][1] = data["original_video_files"][0]
    with open(manifest_p, "w", encoding="utf-8") as f:
        json.dump(data, f)

    with pytest.raises(ValueError, match="Duplicate original video ID"):
        parse_and_validate_manifest(manifest_p)


def test_manifest_rejects_missing_pair_direction(tmp_path: Path):
    manifest_p = _create_mock_manifest(tmp_path, num_pairs=70)
    with open(manifest_p, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Replace second direction (001_000.mp4) with duplicate of first direction (000_001.mp4)
    data["manipulated_video_files"][1] = data["manipulated_video_files"][0]
    with open(manifest_p, "w", encoding="utf-8") as f:
        json.dump(data, f)

    with pytest.raises(ValueError, match="Duplicate manipulated path found"):
        parse_and_validate_manifest(manifest_p)


def test_manifest_rejects_missing_matching_original_for_manipulated(tmp_path: Path):
    manifest_p = _create_mock_manifest(tmp_path, num_pairs=70)
    with open(manifest_p, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Point manipulated file to a video ID not in original_video_files (999)
    data["manipulated_video_files"][0] = "manipulated_sequences/Deepfakes/c23/videos/999_001.mp4"
    with open(manifest_p, "w", encoding="utf-8") as f:
        json.dump(data, f)

    with pytest.raises(ValueError, match="Target video '999'.*has no corresponding original video"):
        parse_and_validate_manifest(manifest_p)


def test_val_manifest_rejected_by_default_test_mode(tmp_path: Path):
    val_manifest = _create_mock_manifest(tmp_path, num_pairs=70, split="val", generic_metadata=True)
    with pytest.raises(ValueError, match="Unexpected split 'val': manifest must be for 'test'"):
        parse_and_validate_manifest(val_manifest, expected_split="test")


def test_val_manifest_accepted_in_val_mode(tmp_path: Path):
    val_manifest = _create_mock_manifest(tmp_path, num_pairs=70, split="val", generic_metadata=True)
    parsed = parse_and_validate_manifest(val_manifest, expected_split="val")
    assert parsed["split"] == "val"
    assert parsed["pairs_count"] == 70
    assert parsed["total_files_count"] == 280
    assert parsed["split_metadata_source"] == "official_splits/val.json"


def test_test_manifest_rejected_in_val_mode(tmp_path: Path):
    test_manifest = _create_mock_manifest(tmp_path, num_pairs=70, split="test")
    with pytest.raises(ValueError, match="Unexpected split 'test': manifest must be for 'val'"):
        parse_and_validate_manifest(test_manifest, expected_split="val")


def test_construct_download_url():
    base = "https://authorized-server.eu2.example.org/FaceForensics"
    rel = "original_sequences/youtube/c23/videos/585.mp4"
    url = construct_download_url(base, rel)
    assert url == "https://authorized-server.eu2.example.org/FaceForensics/original_sequences/youtube/c23/videos/585.mp4"

    # Traversal security check
    with pytest.raises(ValueError, match="Path traversal"):
        construct_download_url(base, "../../../etc/passwd")


def test_mp4_validation(tmp_path: Path):
    valid_mp4 = tmp_path / "valid.mp4"
    _create_synthetic_mp4(valid_mp4, num_frames=10)
    assert validate_mp4_file(valid_mp4) is True

    corrupt_mp4 = tmp_path / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"not an mp4 file content at all")
    assert validate_mp4_file(corrupt_mp4) is False

    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")
    assert validate_mp4_file(empty_mp4) is False


def test_downloader_resume_and_refusal_to_overwrite_corrupt(tmp_path: Path):
    out_root = tmp_path / "downloads"
    file_info = {
        "relative_path": "original_sequences/youtube/c23/videos/585.mp4",
        "type": "original",
        "video_id": "585",
        "pair_id": "p0",
    }
    target_p = out_root / file_info["relative_path"]

    # 1. Existing valid file is skipped without re-downloading
    _create_synthetic_mp4(target_p, num_frames=10)
    res = download_single_file(file_info, "https://mock.server", out_root)
    assert res["status"] == "verified_existing"

    # 2. Corrupt existing file causes downloader to HALT rather than overwrite
    target_p.write_bytes(b"truncated or corrupted mp4 header")
    with pytest.raises(RuntimeError, match="corrupted or not a decodable MP4"):
        download_single_file(file_info, "https://mock.server", out_root)


# -------------------------------------------------------------------------
# Test B: Deterministic Preprocessing and Bounding Box Padding
# -------------------------------------------------------------------------

def test_preprocessing_deterministic_sampling():
    fractions = compute_uniform_temporal_fractions(10)
    assert len(fractions) == 10
    assert fractions == [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]

    samples = sample_frame_indices(10, 500)
    indices = [s["frame_index"] for s in samples]
    assert len(set(indices)) == 10
    assert indices == sorted(indices)


def test_square_crop_padding_integrity():
    frame_w, frame_h = 1000, 800
    dummy_frame = np.full((frame_h, frame_w, 3), 150, dtype=np.uint8)

    # Face touching border: left=5, top=5, right=105, bottom=105 -> size 100
    # 1.3x size = 130
    face_box = (5, 5, 105, 105)
    crop_info = compute_square_crop_box(face_box, frame_w, frame_h, scale=1.3)

    assert crop_info["target_size"] == 130
    assert crop_info["is_padded"] is True
    assert crop_info["padding"]["top"] > 0
    assert crop_info["padding"]["left"] > 0

    crop = crop_image_square_with_padding(dummy_frame, crop_info)
    assert crop.shape == (130, 130, 3)
    assert crop.dtype == np.uint8


# -------------------------------------------------------------------------
# Test C & D: Video-Level Aggregation, Metrics, and Cluster Bootstrap
# -------------------------------------------------------------------------

def test_video_level_aggregation_and_margin_threshold():
    # Construct synthetic frame predictions for two videos
    # Video A (Real): 10 frames with mostly negative margins (fake - real < 0)
    # Video B (Fake): 10 frames with mostly positive margins (fake - real > 0)
    frames = []
    for i in range(10):
        frames.append({
            "video_id": "vid_real.mp4",
            "pair_group_id": "group_001",
            "true_class": "real",
            "margin": -2.0 + (i * 0.1),
            "prob_fake": 0.1,
        })
    for i in range(10):
        frames.append({
            "video_id": "vid_fake.mp4",
            "pair_group_id": "group_001",
            "true_class": "fake",
            "margin": 3.0 + (i * 0.1),
            "prob_fake": 0.95,
        })

    valid_vids, dropped_vids = aggregate_video_level_predictions(frames)
    assert len(valid_vids) == 2
    assert len(dropped_vids) == 0

    v_real = next(v for v in valid_vids if v["video_id"] == "vid_real.mp4")
    v_fake = next(v for v in valid_vids if v["video_id"] == "vid_fake.mp4")

    assert v_real["predicted_class"] == "real"
    assert v_real["mean_margin"] < 0.0
    assert v_real["is_correct"] is True

    assert v_fake["predicted_class"] == "fake"
    assert v_fake["mean_margin"] > 0.0
    assert v_fake["is_correct"] is True

    metrics = compute_evaluation_metrics(valid_vids)
    assert metrics["accuracy"] == 1.0
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["fake_recall"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_dropped_video_accounting():
    # Video with 0 valid frames
    frames = []  # empty
    valid_vids, dropped_vids = aggregate_video_level_predictions(frames)
    assert len(valid_vids) == 0


def test_cluster_bootstrap_reproducibility():
    # Create synthetic test videos across 70 pair groups
    baseline_vids = []
    candidate_vids = []

    for g_idx in range(70):
        gid = f"group_{g_idx:03d}"
        # 2 real videos, 2 fake videos per group
        for vid_type in ["real", "fake"]:
            is_fake = (vid_type == "fake")
            # Baseline makes 1 error in every 10 groups
            b_pred = "fake" if (is_fake or g_idx % 10 == 0) else "real"
            # Candidate makes fewer errors
            c_pred = "fake" if is_fake else "real"

            base_v = {
                "video_id": f"{gid}_{vid_type}",
                "pair_group_id": gid,
                "true_class": vid_type,
                "mean_margin": 1.5 if b_pred == "fake" else -1.5,
                "predicted_class": b_pred,
            }
            cand_v = {
                "video_id": f"{gid}_{vid_type}",
                "pair_group_id": gid,
                "true_class": vid_type,
                "mean_margin": 1.5 if c_pred == "fake" else -1.5,
                "predicted_class": c_pred,
            }
            baseline_vids.append(base_v)
            candidate_vids.append(cand_v)

    res1 = run_cluster_bootstrap(baseline_vids, candidate_vids, num_bootstrap=100, seed=123)
    res2 = run_cluster_bootstrap(baseline_vids, candidate_vids, num_bootstrap=100, seed=123)

    # Must be 100% deterministic
    assert res1["baseline_accuracy_95ci"]["mean"] == res2["baseline_accuracy_95ci"]["mean"]
    assert res1["delta_accuracy_95ci"]["ci_lower_2.5"] == res2["delta_accuracy_95ci"]["ci_lower_2.5"]
    assert res1["cluster_units_count"] == 70


# -------------------------------------------------------------------------
# Test E: Strict Checkpoint Loading without Pretrained Network Downloads
# -------------------------------------------------------------------------

def test_strict_checkpoint_loading_offline_compatible(tmp_path: Path):
    project_root = Path(__file__).resolve().parents[2]
    checkpoint_p = project_root / "ml_core" / "checkpoints" / "best_model.pth"
    config_p = project_root / "ml_core" / "configs" / "config.yaml"

    if not checkpoint_p.is_file() or not config_p.is_file():
        pytest.skip("Local best_model.pth or config.yaml not available.")

    with open(config_p, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Patch urllib to ensure zero network requests happen during model load
    with patch("urllib.request.urlopen") as mock_url:
        model, ckpt_hash = load_frozen_checkpoint(checkpoint_p, config, torch.device("cpu"))
        mock_url.assert_not_called()

    assert isinstance(model, DualStreamNet)
    assert len(ckpt_hash) == 64
    assert model.training is False  # verified in eval mode


# -------------------------------------------------------------------------
# Test F: CLI Argument Consistency Regression Tests
# -------------------------------------------------------------------------

def test_preprocessor_records_split_and_refuses_mismatch(tmp_path: Path):
    val_manifest = _create_mock_manifest(tmp_path, num_pairs=70, split="val", generic_metadata=True)
    videos_dir = tmp_path / "videos"
    output_dir = tmp_path / "crops_out"

    # Mock detector that finds a dummy face box
    mock_detector = MagicMock()
    mock_face = MagicMock()
    mock_face.left.return_value = 50
    mock_face.top.return_value = 50
    mock_face.right.return_value = 100
    mock_face.bottom.return_value = 100
    mock_face.width.return_value = 50
    mock_face.height.return_value = 50
    mock_detector.return_value = [mock_face]

    # Preprocessing with default split='test' must fail when manifest is 'val'
    with pytest.raises(ValueError, match="Unexpected split 'val': manifest must be for 'test'"):
        run_test_preprocessing(
            manifest_path=val_manifest,
            videos_dir=videos_dir,
            output_dir=output_dir,
            detector=mock_detector,
            split="test",
        )


def test_evaluator_report_metadata_and_split_validation(tmp_path: Path):
    # Test that evaluator refuses crop manifest whose recorded split doesn't match requested split
    crops_manifest_p = tmp_path / "manifest.json"
    manifest_data = {
        "metadata": {
            "split": "val",
            "parameters": {"split": "val"},
        },
        "records": [],
    }
    with open(crops_manifest_p, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f)

    # Calling run_test_evaluation with split='test' against a 'val' crop manifest must fail
    with pytest.raises(ValueError, match="Split mismatch: crops manifest specifies 'val', but evaluator requested 'test'"):
        run_test_evaluation(
            crops_manifest_path=crops_manifest_p,
            baseline_checkpoint=Path("dummy_ckpt.pth"),
            split="test",
        )


def test_downloader_cli_arguments():
    project_root = Path(__file__).resolve().parents[2]
    script_p = project_root / "ml_core" / "experiments" / "ffpp_test_downloader.py"
    cmd = [sys.executable, str(script_p), "--help"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = res.stdout
    assert "--manifest-path" in out
    assert "--output-dir" in out
    assert "--server-url" in out
    assert "--max-retries" in out
    assert "--timeout" in out
    assert "--dry-run" in out
    assert "--split" in out
    # Ensure invalid/invented arguments are not present
    assert "--base-url" not in out
    assert "--server-token" not in out


def test_preprocessor_cli_arguments():
    project_root = Path(__file__).resolve().parents[2]
    script_p = project_root / "ml_core" / "experiments" / "ffpp_test_preprocess.py"
    cmd = [sys.executable, str(script_p), "--help"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = res.stdout
    assert "--manifest-path" in out
    assert "--videos-dir" in out
    assert "--output-dir" in out
    assert "--num-frames" in out
    assert "--scale" in out
    assert "--force" in out
    assert "--split" in out
    # Ensure invalid/invented arguments are not present
    assert "--video-root" not in out


def test_evaluator_cli_arguments():
    project_root = Path(__file__).resolve().parents[2]
    script_p = project_root / "ml_core" / "experiments" / "ffpp_test_evaluate.py"
    cmd = [sys.executable, str(script_p), "--help"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = res.stdout
    assert "--crops-manifest" in out
    assert "--baseline-checkpoint" in out
    assert "--candidate-checkpoint" in out
    assert "--config" in out
    assert "--output-dir" in out
    assert "--device" in out
    assert "--bootstrap-rounds" in out
    assert "--seed" in out
    assert "--split" in out
    # Ensure invalid/invented arguments are not present
    assert "--checkpoint-path" not in out
    assert "--output-path" not in out
