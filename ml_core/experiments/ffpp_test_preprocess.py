"""
Generalized Manifest-Driven Preprocessing Utility for the Official FaceForensics++ Test Split.

Preprocesses the official 70-pair FaceForensics++ test subset based on:
  `deepfakes_c23_test_manifest.json`

Locked Protocol Rules:
  - 10 centered, uniformly spaced temporal fractions per video: [(i + 0.5)/10 for i in range(10)].
  - dlib frontal face detector (detector(gray, 1)).
  - 1.3x square crop multiplier around detected face.
  - Explicit deterministic boundary padding via cv2.BORDER_REPLICATE to guarantee strictly square crops.
  - Lossless PNG crop exports.
  - Primary face detected on the original target frame; exact same coordinates and padding applied
    to the matched manipulated frame at the same temporal fraction.
  - Explicit accounting of detection failures and alignment failures (zero full-frame fallback).
  - Zero model inference.
  - Isolated destination folder with overwrite protection.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any

import sys
# Ensure ml_core is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_CORE_DIR = PROJECT_ROOT / "ml_core"
if str(ML_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(ML_CORE_DIR))

import cv2
import numpy as np
from PIL import Image, ImageDraw

from experiments.ffpp_test_downloader import parse_and_validate_manifest


def get_dlib_detector():
    """Returns dlib's frontal face detector or raises an actionable ImportError."""
    try:
        import dlib
    except ImportError as error:
        raise ImportError(
            "dlib is required for deterministic FaceForensics++ face extraction, "
            "but it is not installed in the current environment.\n"
            "Action required:\n"
            "  - In Google Colab / Linux: '!pip install dlib' (cmake may be required: 'apt-get install cmake')\n"
            "  - In local Windows: install cmake and MSVC C++ Build Tools, then 'pip install dlib'\n"
            "DeepGuard AI strictly refuses to switch detectors silently."
        ) from error

    return dlib.get_frontal_face_detector()


def compute_uniform_temporal_fractions(num_frames: int = 10) -> list[float]:
    """Computes strictly increasing, non-duplicate temporal positions centered in each slice."""
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    return [(i + 0.5) / float(num_frames) for i in range(num_frames)]


def fraction_to_frame_index(fraction: float, total_frames: int) -> int:
    """Maps a continuous temporal fraction [0, 1] to a discrete frame index [0, total_frames - 1]."""
    if total_frames <= 0:
        raise ValueError(f"total_frames must be positive, got {total_frames}")
    if not (0.0 <= fraction <= 1.0):
        raise ValueError(f"fraction must be in [0.0, 1.0], got {fraction}")
    index = int(round(fraction * (total_frames - 1)))
    return max(0, min(index, total_frames - 1))


def sample_frame_indices(num_frames: int, total_frames: int) -> list[dict[str, Any]]:
    """Calculates deterministic frame positions ensuring no duplicate indices."""
    if total_frames < num_frames:
        raise ValueError(
            f"Video total frames ({total_frames}) is smaller than requested samples ({num_frames})."
        )
    fractions = compute_uniform_temporal_fractions(num_frames)
    indices = [fraction_to_frame_index(frac, total_frames) for frac in fractions]

    if len(set(indices)) != len(indices):
        raise ValueError(
            f"Duplicate frame indices generated: {indices} for total_frames={total_frames}."
        )

    return [
        {"position_index": i, "temporal_fraction": frac, "frame_index": idx}
        for i, (frac, idx) in enumerate(zip(fractions, indices))
    ]


def extract_frame_at_index(video_path: Path, frame_index: int) -> tuple[np.ndarray, float]:
    """Decodes a specific frame by index using cv2.VideoCapture in RGB format."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0

    if frame_index < 0 or frame_index >= total_frames:
        capture.release()
        raise IndexError(
            f"Requested frame index {frame_index} out of bounds for {video_path.name} (total: {total_frames})"
        )

    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    success, frame_bgr = capture.read()
    timestamp_sec = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    capture.release()

    if not success or frame_bgr is None:
        raise RuntimeError(f"Failed to read frame {frame_index} from video {video_path.name}")

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return frame_rgb, timestamp_sec


def get_video_metadata(video_path: Path) -> dict[str, Any]:
    """Retrieves basic video stream properties."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()

    return {
        "filename": video_path.name,
        "path": str(video_path.resolve()),
        "total_frames": total_frames,
        "fps": fps,
        "width": width,
        "height": height,
        "duration_sec": total_frames / fps if fps > 0 else 0.0,
    }


def detect_primary_face_dlib(image_rgb: np.ndarray, detector: Any) -> tuple[int, int, int, int] | None:
    """Detects frontal faces and returns (left, top, right, bottom) of the largest face."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    faces = detector(gray, 1)
    if not faces:
        return None
    largest_face = max(faces, key=lambda rect: rect.width() * rect.height())
    return (largest_face.left(), largest_face.top(), largest_face.right(), largest_face.bottom())


def compute_square_crop_box(
    face_box: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    scale: float = 1.3,
) -> dict[str, Any]:
    """Computes a square crop box centered on the face with explicit boundary padding metadata."""
    left, top, right, bottom = face_box
    width = right - left
    height = bottom - top

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid face bounding box dimensions: width={width}, height={height}")

    center_x = left + width / 2.0
    center_y = top + height / 2.0
    size = int(round(max(width, height) * scale))
    half_size = size / 2.0

    x1_raw = int(round(center_x - half_size))
    y1_raw = int(round(center_y - half_size))
    x2_raw = x1_raw + size
    y2_raw = y1_raw + size

    x1_clipped = max(0, min(x1_raw, frame_width))
    y1_clipped = max(0, min(y1_raw, frame_height))
    x2_clipped = max(0, min(x2_raw, frame_width))
    y2_clipped = max(0, min(y2_raw, frame_height))

    pad_left = max(0, -x1_raw)
    pad_top = max(0, -y1_raw)
    pad_right = max(0, x2_raw - frame_width)
    pad_bottom = max(0, y2_raw - frame_height)

    is_padded = bool(pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0)

    return {
        "raw_box": [x1_raw, y1_raw, x2_raw, y2_raw],
        "clipped_box": [x1_clipped, y1_clipped, x2_clipped, y2_clipped],
        "padding": {
            "top": pad_top,
            "bottom": pad_bottom,
            "left": pad_left,
            "right": pad_right,
        },
        "is_padded": is_padded,
        "is_clipped": is_padded,
        "target_size": size,
    }


def crop_image_square_with_padding(image_rgb: np.ndarray, crop_info: dict[str, Any]) -> np.ndarray:
    """Extracts the slice and pads with cv2.BORDER_REPLICATE to guarantee strictly square output."""
    x1_c, y1_c, x2_c, y2_c = crop_info["clipped_box"]
    target_size = crop_info["target_size"]
    padding = crop_info["padding"]

    if x2_c <= x1_c or y2_c <= y1_c:
        raise ValueError(f"No valid frame intersection for crop: {crop_info}")

    slice_img = image_rgb[y1_c:y2_c, x1_c:x2_c]

    if crop_info["is_padded"]:
        crop = cv2.copyMakeBorder(
            slice_img,
            top=padding["top"],
            bottom=padding["bottom"],
            left=padding["left"],
            right=padding["right"],
            borderType=cv2.BORDER_REPLICATE,
        )
    else:
        crop = slice_img.copy()

    if crop.shape[0] != target_size or crop.shape[1] != target_size:
        raise RuntimeError(
            f"Crop dimension mismatch: got ({crop.shape[0]}, {crop.shape[1]}), "
            f"expected ({target_size}, {target_size})"
        )

    return crop


def check_output_directory_guard(out_path: Path, force: bool) -> None:
    """Refuses to overwrite existing files unless force=True. Unrelated files are never deleted."""
    if out_path.exists() and any(out_path.iterdir()):
        if not force:
            existing_items = [p.name for p in out_path.iterdir()][:5]
            raise FileExistsError(
                f"Output directory '{out_path}' already exists and contains files/directories: "
                f"{existing_items}... Refusing to write to prevent accidental data loss.\n"
                "Action: Specify an empty/new --output-dir, or use --force to permit overwriting generated files.\n"
                "Note: With --force, only generated files (manifest.json, contact_sheet.png, crops/*.png) "
                "will be overwritten; unrelated files will not be deleted."
            )


def build_contact_sheet(sample_records: list[dict[str, Any]], output_path: Path, max_pairs: int = 20) -> None:
    """Renders a sample contact sheet of the first max_pairs successful directions."""
    valid_records = [r for r in sample_records if r["status"] == "success"][:max_pairs]
    if not valid_records:
        return

    display_size = 140
    margin = 8
    label_h = 32
    row_h = display_size + label_h + margin
    sheet_w = (display_size * 2) + (margin * 3)
    sheet_h = (row_h * len(valid_records)) + margin + 30

    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(24, 24, 27))
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 10), "FaceForensics++ Test Preprocessing Sample Verification", fill=(255, 255, 255))

    for idx, rec in enumerate(valid_records):
        real_p = Path(rec["real_crop_path"])
        fake_p = Path(rec["fake_crop_path"])
        if not real_p.exists() or not fake_p.exists():
            continue

        real_img = Image.open(real_p).resize((display_size, display_size))
        fake_img = Image.open(fake_p).resize((display_size, display_size))

        y_off = 30 + idx * row_h
        sheet.paste(real_img, (margin, y_off))
        draw.text(
            (margin, y_off + display_size + 2),
            f"Orig {rec['target_id']} (pos {rec['position_index']})",
            fill=(74, 222, 128),
        )

        sheet.paste(fake_img, (margin + display_size + margin, y_off))
        draw.text(
            (margin + display_size + margin, y_off + display_size + 2),
            f"Fake {rec['target_id']}_{rec['source_id']}",
            fill=(248, 113, 113),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, format="PNG")


def run_test_preprocessing(
    manifest_path: str | Path,
    videos_dir: str | Path,
    output_dir: str | Path,
    num_frames: int = 10,
    scale: float = 1.3,
    force: bool = False,
    detector: Any | None = None,
    split: str = "test",
) -> dict[str, Any]:
    """Executes the complete manifest-driven preprocessing for test or val split."""
    manifest_file = Path(manifest_path).resolve()
    videos_root = Path(videos_dir).resolve()
    out_root = Path(output_dir).resolve()
    crops_dir = out_root / "crops"
    manifest_out = out_root / "manifest.json"
    contact_sheet_path = out_root / "contact_sheet.png"

    # Enforce safe overwrite policy
    check_output_directory_guard(out_root, force=force)

    # Validate manifest against the requested split
    parsed_manifest = parse_and_validate_manifest(manifest_file, expected_split=split)
    pairs = parsed_manifest["pairs"]
    actual_split = parsed_manifest.get("split", split)
    split_meta_src = parsed_manifest.get("split_metadata_source") or f"official_splits/{actual_split}.json"

    if detector is None:
        detector = get_dlib_detector()

    crops_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    video_metadata_cache: dict[str, Any] = {}
    coverage_by_group: dict[str, Any] = {}

    for pair_idx, pair in enumerate(pairs):
        group_id = str(pair.get("pair_id") or f"pair_{pair_idx:03d}")
        t1, t2 = str(pair["target_1"]), str(pair["target_2"])

        # Each test pair contains two directions:
        # Direction 1: target=t1, source=t2 -> orig=t1.mp4, fake=t1_t2.mp4
        # Direction 2: target=t2, source=t1 -> orig=t2.mp4, fake=t2_t1.mp4
        directions = [
            {
                "direction_id": f"{t1}_{t2}",
                "target_id": t1,
                "source_id": t2,
                "orig_rel": pair.get("original_1_path") or f"original_sequences/youtube/c23/videos/{t1}.mp4",
                "fake_rel": pair.get("manipulated_1_path") or f"manipulated_sequences/Deepfakes/c23/videos/{t1}_{t2}.mp4",
            },
            {
                "direction_id": f"{t2}_{t1}",
                "target_id": t2,
                "source_id": t1,
                "orig_rel": pair.get("original_2_path") or f"original_sequences/youtube/c23/videos/{t2}.mp4",
                "fake_rel": pair.get("manipulated_2_path") or f"manipulated_sequences/Deepfakes/c23/videos/{t2}_{t1}.mp4",
            },
        ]

        group_successes = 0
        group_detection_failures = 0
        group_alignment_failures = 0

        for d in directions:
            orig_path = videos_root / d["orig_rel"]
            fake_path = videos_root / d["fake_rel"]

            # Fallback to flat directory search if nested relative paths are not directly found
            if not orig_path.exists():
                orig_candidates = list(videos_root.rglob(Path(d["orig_rel"]).name))
                if orig_candidates:
                    orig_path = orig_candidates[0]
                else:
                    raise FileNotFoundError(f"Original video not found: '{orig_path}' or '{d['orig_rel']}'")

            if not fake_path.exists():
                fake_candidates = list(videos_root.rglob(Path(d["fake_rel"]).name))
                if fake_candidates:
                    fake_path = fake_candidates[0]
                else:
                    raise FileNotFoundError(f"Manipulated video not found: '{fake_path}' or '{d['fake_rel']}'")

            if str(orig_path) not in video_metadata_cache:
                video_metadata_cache[str(orig_path)] = get_video_metadata(orig_path)
            if str(fake_path) not in video_metadata_cache:
                video_metadata_cache[str(fake_path)] = get_video_metadata(fake_path)

            orig_meta = video_metadata_cache[str(orig_path)]
            fake_meta = video_metadata_cache[str(fake_path)]

            orig_samples = sample_frame_indices(num_frames, orig_meta["total_frames"])
            fake_samples = sample_frame_indices(num_frames, fake_meta["total_frames"])

            for pos in range(num_frames):
                o_sample = orig_samples[pos]
                f_sample = fake_samples[pos]

                pos_idx = o_sample["position_index"]
                temp_frac = o_sample["temporal_fraction"]
                o_frame_idx = o_sample["frame_index"]
                f_frame_idx = f_sample["frame_index"]

                # 1. Decode original frame
                orig_frame, o_ts = extract_frame_at_index(orig_path, o_frame_idx)

                # 2. Detect primary face on the original target frame
                face_box = detect_primary_face_dlib(orig_frame, detector)

                if face_box is None:
                    group_detection_failures += 1
                    records.append({
                        "pair_group_id": group_id,
                        "direction_id": d["direction_id"],
                        "target_id": d["target_id"],
                        "source_id": d["source_id"],
                        "position_index": pos_idx,
                        "temporal_fraction": temp_frac,
                        "original_video": orig_meta["filename"],
                        "manipulated_video": fake_meta["filename"],
                        "original_frame_index": o_frame_idx,
                        "manipulated_frame_index": f_frame_idx,
                        "original_timestamp_sec": o_ts,
                        "manipulated_timestamp_sec": None,
                        "status": "detection_failed",
                        "reason": "No face detected in original video frame",
                        "real_crop_path": None,
                        "fake_crop_path": None,
                    })
                    continue

                # 3. Compute square crop box with boundary padding calculation
                crop_info = compute_square_crop_box(
                    face_box=face_box,
                    frame_width=orig_meta["width"],
                    frame_height=orig_meta["height"],
                    scale=scale,
                )

                # 4. Decode manipulated frame
                fake_frame, f_ts = extract_frame_at_index(fake_path, f_frame_idx)

                # 5. Verify dimensional alignment
                if fake_frame.shape != orig_frame.shape:
                    group_alignment_failures += 1
                    records.append({
                        "pair_group_id": group_id,
                        "direction_id": d["direction_id"],
                        "target_id": d["target_id"],
                        "source_id": d["source_id"],
                        "position_index": pos_idx,
                        "temporal_fraction": temp_frac,
                        "original_video": orig_meta["filename"],
                        "manipulated_video": fake_meta["filename"],
                        "status": "alignment_failed",
                        "reason": f"Dimension mismatch: orig={orig_frame.shape}, fake={fake_frame.shape}",
                        "real_crop_path": None,
                        "fake_crop_path": None,
                    })
                    continue

                # 6. Apply identical square crop and BORDER_REPLICATE padding to both frames
                real_crop = crop_image_square_with_padding(orig_frame, crop_info)
                fake_crop = crop_image_square_with_padding(fake_frame, crop_info)

                # 7. Write PNG crops
                real_crop_name = f"group{group_id}_target{d['target_id']}_pos{pos_idx:02d}_frame{o_frame_idx:04d}_real.png"
                fake_crop_name = f"group{group_id}_target{d['target_id']}_src{d['source_id']}_pos{pos_idx:02d}_frame{f_frame_idx:04d}_fake.png"

                real_crop_file = crops_dir / real_crop_name
                fake_crop_file = crops_dir / fake_crop_name

                Image.fromarray(real_crop).save(real_crop_file, format="PNG")
                Image.fromarray(fake_crop).save(fake_crop_file, format="PNG")

                group_successes += 1
                target_sz = crop_info["target_size"]
                records.append({
                    "pair_group_id": group_id,
                    "direction_id": d["direction_id"],
                    "target_id": d["target_id"],
                    "source_id": d["source_id"],
                    "position_index": pos_idx,
                    "temporal_fraction": temp_frac,
                    "original_video": orig_meta["filename"],
                    "manipulated_video": fake_meta["filename"],
                    "original_frame_index": o_frame_idx,
                    "manipulated_frame_index": f_frame_idx,
                    "original_timestamp_sec": o_ts,
                    "manipulated_timestamp_sec": f_ts,
                    "face_box_detected": list(face_box),
                    "crop_box_raw": crop_info["raw_box"],
                    "crop_box_clipped": crop_info["clipped_box"],
                    "padding": crop_info["padding"],
                    "is_padded": crop_info["is_padded"],
                    "is_clipped": crop_info["is_clipped"],
                    "crop_dimensions": [target_sz, target_sz],
                    "real_crop_filename": real_crop_name,
                    "fake_crop_filename": fake_crop_name,
                    "real_crop_path": str(real_crop_file.resolve()),
                    "fake_crop_path": str(fake_crop_file.resolve()),
                    "status": "success",
                })

        coverage_by_group[group_id] = {
            "target_positions": num_frames * len(directions),
            "successful_positions": group_successes,
            "detection_failures": group_detection_failures,
            "alignment_failures": group_alignment_failures,
            "coverage_percent": (group_successes / float(num_frames * len(directions))) * 100.0,
        }

    build_contact_sheet(records, contact_sheet_path)

    manifest_data = {
        "metadata": {
            "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "utility": f"FaceForensics++ {'Validation' if actual_split == 'val' else 'Test'} Preprocessing",
            "version": "1.0.0",
            "split": actual_split,
            "split_metadata_source": split_meta_src,
            "provenance_statement": (
                f"Evaluation preprocessing for official FaceForensics++ c23 {actual_split} split. "
                "dlib frontal face detector + 1.3x square crop + cv2.BORDER_REPLICATE boundary padding. "
                "Strictly isolated evaluation preprocessing."
            ),
            "parameters": {
                "manifest_source": str(manifest_file),
                "videos_root": str(videos_root),
                "output_dir": str(out_root),
                "split": actual_split,
                "num_frames_per_video": num_frames,
                "crop_scale_multiplier": scale,
                "padding_strategy": "cv2.BORDER_REPLICATE",
                "lossless_format": "PNG",
            },
        },
        "summary": {
            "total_pair_groups": len(pairs),
            "target_positions_total": len(pairs) * num_frames * 2,
            "successful_positions_total": sum(c["successful_positions"] for c in coverage_by_group.values()),
            "total_generated_crops": sum(c["successful_positions"] * 2 for c in coverage_by_group.values()),
            "detection_failures_total": sum(c["detection_failures"] for c in coverage_by_group.values()),
            "alignment_failures_total": sum(c["alignment_failures"] for c in coverage_by_group.values()),
        },
        "coverage_by_group": coverage_by_group,
        "records": records,
    }

    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    return manifest_data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FaceForensics++ Preprocessing Utility (Test and Validation Splits)."
    )
    parser.add_argument("--manifest-path", type=str, required=True, help="Path to manifest JSON file.")
    parser.add_argument("--videos-dir", type=str, required=True, help="Root directory containing downloaded videos.")
    parser.add_argument("--output-dir", type=str, required=True, help="Destination directory for crops and manifest.")
    parser.add_argument("--split", type=str, choices=["test", "val"], default="test", help="Dataset split to preprocess (default: 'test').")
    parser.add_argument("--num-frames", type=int, default=10, help="Frames to sample per video (default: 10).")
    parser.add_argument("--scale", type=float, default=1.3, help="Square crop size multiplier (default: 1.3).")
    parser.add_argument("--force", action="store_true", help="Permit overwriting generated files in non-empty output dir.")

    args = parser.parse_args()

    print("=" * 70)
    print("FaceForensics++ Preprocessing Utility")
    print(f"Manifest    : {args.manifest_path}")
    print(f"Split       : {args.split}")
    print(f"Videos Dir  : {args.videos_dir}")
    print(f"Output Dir  : {args.output_dir}")
    print(f"Scale       : {args.scale}x (strictly square via BORDER_REPLICATE)")
    print("=" * 70)

    try:
        manifest = run_test_preprocessing(
            manifest_path=args.manifest_path,
            videos_dir=args.videos_dir,
            output_dir=args.output_dir,
            num_frames=args.num_frames,
            scale=args.scale,
            force=args.force,
            split=args.split,
        )
        s = manifest["summary"]
        print(f"\nPreprocessing completed for split '{args.split}'.")
        print(f"Total Successful Positions : {s['successful_positions_total']} / {s['target_positions_total']}")
        print(f"Total Square PNG Crops     : {s['total_generated_crops']}")
        print(f"Manifest written to        : {Path(args.output_dir) / 'manifest.json'}")
    except Exception as exc:
        print(f"\n[ERROR] Test preprocessing halted: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
