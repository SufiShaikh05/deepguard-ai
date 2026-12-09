"""
Unit tests for FaceForensics++ Pilot Preprocessing Utility.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from experiments.ffpp_pilot_preprocess import (
    PILOT_PAIRS,
    REQUIRED_PILOT_FILENAMES,
    check_output_directory_guard,
    compute_square_crop_box,
    compute_uniform_temporal_fractions,
    crop_image_square_with_padding,
    fraction_to_frame_index,
    get_dlib_detector,
    locate_pilot_videos,
    run_pilot_preprocessing,
    sample_frame_indices,
)


def test_uniform_temporal_fractions():
    fractions_10 = compute_uniform_temporal_fractions(10)
    assert len(fractions_10) == 10
    assert fractions_10 == [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
    for i in range(len(fractions_10) - 1):
        assert fractions_10[i] < fractions_10[i + 1]
    assert all(0.0 < f < 1.0 for f in fractions_10)

    with pytest.raises(ValueError, match="positive integer"):
        compute_uniform_temporal_fractions(0)


def test_fraction_to_frame_index():
    total_frames = 100
    assert fraction_to_frame_index(0.0, total_frames) == 0
    assert fraction_to_frame_index(1.0, total_frames) == 99
    assert fraction_to_frame_index(0.5, total_frames) == 50

    with pytest.raises(ValueError):
        fraction_to_frame_index(-0.1, total_frames)
    with pytest.raises(ValueError):
        fraction_to_frame_index(1.1, total_frames)
    with pytest.raises(ValueError):
        fraction_to_frame_index(0.5, 0)


def test_sample_frame_indices_no_duplicates():
    samples = sample_frame_indices(num_frames=10, total_frames=300)
    assert len(samples) == 10
    indices = [s["frame_index"] for s in samples]
    assert len(set(indices)) == 10
    assert indices == sorted(indices)
    assert all(0 <= idx < 300 for idx in indices)

    # Edge case: video shorter than sample count
    with pytest.raises(ValueError, match="smaller than requested"):
        sample_frame_indices(num_frames=10, total_frames=5)


def test_compute_square_crop_box_interior():
    # Face in center of 1920x1080 frame
    # box: left=450, top=250, right=550, bottom=350 -> size 100x100
    # scale=1.3 -> size 130x130, center=(500, 300), half=65
    face_box = (450, 250, 550, 350)
    crop_info = compute_square_crop_box(face_box, frame_width=1920, frame_height=1080, scale=1.3)

    assert crop_info["target_size"] == 130
    assert crop_info["raw_box"] == [435, 235, 565, 365]
    assert crop_info["clipped_box"] == [435, 235, 565, 365]
    assert crop_info["padding"] == {"top": 0, "bottom": 0, "left": 0, "right": 0}
    assert crop_info["is_padded"] is False
    assert crop_info["is_clipped"] is False


def test_square_crop_and_padding_boundary_cases():
    frame_w, frame_h = 1000, 800
    dummy_frame = np.random.randint(0, 256, (frame_h, frame_w, 3), dtype=np.uint8)

    # Case 1: Top-left corner overflow
    face_top_left = (10, 10, 110, 110)  # size 100, scale 1.3 -> target_size 130
    info_tl = compute_square_crop_box(face_top_left, frame_w, frame_h, scale=1.3)
    assert info_tl["is_padded"] is True
    assert info_tl["padding"]["top"] > 0
    assert info_tl["padding"]["left"] > 0
    crop_tl = crop_image_square_with_padding(dummy_frame, info_tl)
    assert crop_tl.shape == (info_tl["target_size"], info_tl["target_size"], 3)
    assert crop_tl.dtype == np.uint8

    # Case 2: Bottom-right corner overflow
    face_br = (950, 750, 1050, 850)
    info_br = compute_square_crop_box(face_br, frame_w, frame_h, scale=1.3)
    assert info_br["is_padded"] is True
    assert info_br["padding"]["bottom"] > 0
    assert info_br["padding"]["right"] > 0
    crop_br = crop_image_square_with_padding(dummy_frame, info_br)
    assert crop_br.shape == (info_br["target_size"], info_br["target_size"], 3)
    assert crop_br.dtype == np.uint8

    # Case 3: Top edge overflow only
    face_top = (450, 10, 550, 110)
    info_top = compute_square_crop_box(face_top, frame_w, frame_h, scale=1.3)
    assert info_top["is_padded"] is True
    assert info_top["padding"]["top"] > 0
    assert info_top["padding"]["left"] == 0
    crop_top = crop_image_square_with_padding(dummy_frame, info_top)
    assert crop_top.shape == (info_top["target_size"], info_top["target_size"], 3)

    # Case 4: Bottom edge overflow only
    face_bottom = (450, 750, 550, 850)
    info_bottom = compute_square_crop_box(face_bottom, frame_w, frame_h, scale=1.3)
    assert info_bottom["is_padded"] is True
    assert info_bottom["padding"]["bottom"] > 0
    crop_bottom = crop_image_square_with_padding(dummy_frame, info_bottom)
    assert crop_bottom.shape == (info_bottom["target_size"], info_bottom["target_size"], 3)

    # Case 5: Left edge overflow only
    face_left = (10, 350, 110, 450)
    info_left = compute_square_crop_box(face_left, frame_w, frame_h, scale=1.3)
    assert info_left["is_padded"] is True
    assert info_left["padding"]["left"] > 0
    crop_left = crop_image_square_with_padding(dummy_frame, info_left)
    assert crop_left.shape == (info_left["target_size"], info_left["target_size"], 3)

    # Case 6: Right edge overflow only
    face_right = (950, 350, 1050, 450)
    info_right = compute_square_crop_box(face_right, frame_w, frame_h, scale=1.3)
    assert info_right["is_padded"] is True
    assert info_right["padding"]["right"] > 0
    crop_right = crop_image_square_with_padding(dummy_frame, info_right)
    assert crop_right.shape == (info_right["target_size"], info_right["target_size"], 3)


def test_paired_crops_use_identical_coordinates_and_valid_arrays():
    frame_w, frame_h = 640, 480
    real_frame = np.full((frame_h, frame_w, 3), 120, dtype=np.uint8)
    fake_frame = np.full((frame_h, frame_w, 3), 200, dtype=np.uint8)

    face_box = (20, 20, 120, 120)  # Near corner
    crop_info = compute_square_crop_box(face_box, frame_w, frame_h, scale=1.3)

    real_crop = crop_image_square_with_padding(real_frame, crop_info)
    fake_crop = crop_image_square_with_padding(fake_frame, crop_info)

    assert real_crop.shape == fake_crop.shape
    assert real_crop.shape[0] == real_crop.shape[1] == crop_info["target_size"]
    assert np.all(real_crop == 120)
    assert np.all(fake_crop == 200)


def test_locate_pilot_videos(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Missing required"):
        locate_pilot_videos(tmp_path)

    sub1 = tmp_path / "original"
    sub2 = tmp_path / "manipulated"
    sub1.mkdir()
    sub2.mkdir()

    for name in ["585.mp4", "599.mp4"]:
        (sub1 / name).write_text("fake video content")
    for name in ["585_599.mp4", "599_585.mp4"]:
        (sub2 / name).write_text("fake video content")

    found = locate_pilot_videos(tmp_path)
    assert set(found.keys()) == REQUIRED_PILOT_FILENAMES
    assert found["585.mp4"] == sub1 / "585.mp4"
    assert found["585_599.mp4"] == sub2 / "585_599.mp4"


def test_dlib_missing_raises_actionable_error():
    import sys
    orig = sys.modules.get("dlib")
    try:
        sys.modules["dlib"] = None  # simulate import failure
        with pytest.raises(ImportError, match="pip install dlib"):
            get_dlib_detector()
    finally:
        if orig is not None:
            sys.modules["dlib"] = orig
        else:
            sys.modules.pop("dlib", None)


def _create_synthetic_video(path: Path, num_frames: int = 15, width: int = 320, height: int = 240) -> None:
    """Creates a minimal valid MP4 video using cv2.VideoWriter."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    for i in range(num_frames):
        frame = np.full((height, width, 3), fill_value=int((i / num_frames) * 255), dtype=np.uint8)
        # Face rectangle placed touching boundary: top-left (10, 10, 90, 90)
        cv2.rectangle(frame, (10, 10), (90, 90), (255, 200, 180), -1)
        writer.write(frame)
    writer.release()


def test_output_overwrite_guard_protection(tmp_path: Path):
    out_dir = tmp_path / "protected_output"
    out_dir.mkdir()

    # Empty dir passes without force
    check_output_directory_guard(out_dir, force=False)

    # Place an existing conflicting file
    conflicting_file = out_dir / "existing_crop.png"
    conflicting_file.write_text("pre-existing content")

    # Guard refuses to write when directory contains files
    with pytest.raises(FileExistsError, match="already exists and contains files"):
        check_output_directory_guard(out_dir, force=False)

    # Force allows proceeding
    check_output_directory_guard(out_dir, force=True)

    # Unrelated files are preserved
    assert conflicting_file.exists()
    assert conflicting_file.read_text() == "pre-existing content"


def test_run_pilot_preprocessing_mocked_detector_and_manifest(tmp_path: Path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()

    for name in REQUIRED_PILOT_FILENAMES:
        _create_synthetic_video(input_dir / name, num_frames=15, width=320, height=240)

    # Mock face near top-left boundary: (10, 10, 90, 90) -> size 80x80 -> scale 1.3 = 104x104
    mock_rect = MagicMock()
    mock_rect.left.return_value = 10
    mock_rect.top.return_value = 10
    mock_rect.right.return_value = 90
    mock_rect.bottom.return_value = 90
    mock_rect.width.return_value = 80
    mock_rect.height.return_value = 80

    call_count = 0

    def mock_detect(gray, upsample):
        nonlocal call_count
        call_count += 1
        # Simulate detection failure on the 3rd sampled position
        if call_count == 3:
            return []
        return [mock_rect]

    mock_detector = mock_detect

    manifest = run_pilot_preprocessing(
        input_dir=input_dir,
        output_dir=output_dir,
        num_frames=3,
        scale=1.3,
        force=False,
        detector=mock_detector,
    )

    # 1. Output artifacts
    assert (output_dir / "manifest.json").exists()
    assert (output_dir / "contact_sheet.png").exists()
    assert (output_dir / "crops").is_dir()

    # 2. Check manifest schema & padding metadata
    with open(output_dir / "manifest.json", "r") as f:
        data = json.load(f)

    successful_records = [r for r in data["records"] if r["status"] == "success"]
    failed_records = [r for r in data["records"] if r["status"] == "detection_failed"]

    assert len(failed_records) == 1
    assert failed_records[0]["real_crop_path"] is None
    assert failed_records[0]["reason"] == "No face detected in original video frame"

    # Verify that successful crops are strictly square
    for rec in successful_records:
        assert rec["crop_dimensions"][0] == rec["crop_dimensions"][1]
        assert "padding" in rec
        assert "is_padded" in rec
        assert "crop_box_raw" in rec
        assert "crop_box_clipped" in rec

        # Verify disk crop is strictly square
        real_img = cv2.imread(rec["real_crop_path"])
        fake_img = cv2.imread(rec["fake_crop_path"])
        assert real_img.shape[0] == real_img.shape[1] == rec["crop_dimensions"][0]
        assert fake_img.shape[0] == fake_img.shape[1] == rec["crop_dimensions"][0]

    # 3. Test overwrite protection with pre-existing output
    with pytest.raises(FileExistsError, match="already exists and contains files"):
        run_pilot_preprocessing(
            input_dir=input_dir,
            output_dir=output_dir,
            num_frames=3,
            detector=mock_detector,
            force=False,
        )

    # 4. Add an unrelated file to output directory and run with force=True
    unrelated_file = output_dir / "research_notes.txt"
    unrelated_file.write_text("Do not delete this file.")

    manifest_forced = run_pilot_preprocessing(
        input_dir=input_dir,
        output_dir=output_dir,
        num_frames=3,
        detector=mock_detector,
        force=True,
    )
    assert manifest_forced["summary"]["total_target_positions"] == 6

    # Verify unrelated file was NOT deleted
    assert unrelated_file.exists()
    assert unrelated_file.read_text() == "Do not delete this file."
