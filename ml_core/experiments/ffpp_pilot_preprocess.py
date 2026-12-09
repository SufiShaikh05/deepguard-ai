"""
FaceForensics++ Pilot Preprocessing Utility for DeepGuard AI.

Deterministic face-cropping and frame-sampling utility for the four
FaceForensics++ validation pilot videos:
  - Original: 585.mp4 (Target 585, label: real)
  - Original: 599.mp4 (Target 599, label: real)
  - Manipulated: 585_599.mp4 (Target 585, source 599, label: fake)
  - Manipulated: 599_585.mp4 (Target 599, source 585, label: fake)

IMPORTANT PROVENANCE NOTE:
This utility implements the documented FaceForensics++ evaluation preprocessing
approach (dlib frontal face detector + 1.3x square bounding-box expansion).
It is strictly an evaluation utility and DOES NOT claim to reproduce the
unknown face detection/cropping method of the original DeepGuard training data.

OUTPUT OVERWRITE PROTECTION POLICY:
If the specified output directory already exists and contains any files or
subdirectories, execution halts with a FileExistsError unless --force is provided.
When --force is used, ONLY the following generated files will be overwritten:
  1. <output_dir>/manifest.json
  2. <output_dir>/contact_sheet.png
  3. <output_dir>/crops/pair{pair_id}_*.png
Unrelated files in the output directory are never deleted.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

# Pilot video specifications based on official FaceForensics++ naming conventions.
# In FF++, '585_599' denotes target sequence 585 with face swapped from sequence 599.
PILOT_PAIRS = {
    "585": {
        "target_id": "585",
        "real_filename": "585.mp4",
        "fake_filename": "585_599.mp4",
        "fake_source_id": "599",
    },
    "599": {
        "target_id": "599",
        "real_filename": "599.mp4",
        "fake_filename": "599_585.mp4",
        "fake_source_id": "585",
    },
}

REQUIRED_PILOT_FILENAMES = {
    "585.mp4",
    "599.mp4",
    "585_599.mp4",
    "599_585.mp4",
}


def get_dlib_detector():
    """Returns dlib's frontal face detector or raises an actionable ImportError."""
    try:
        import dlib
    except ImportError as error:
        raise ImportError(
            "dlib is required for deterministic FaceForensics++ face extraction, "
            "but it is not installed in the current environment.\n"
            "Action required:\n"
            "  - In Google Colab or Linux: run '!pip install dlib' (cmake may be required: 'apt-get install cmake')\n"
            "  - In local Windows: install cmake, Visual Studio C++ Build Tools, then 'pip install dlib'\n"
            "DeepGuard AI strictly refuses to switch detectors silently."
        ) from error

    return dlib.get_frontal_face_detector()


def compute_uniform_temporal_fractions(num_frames: int) -> list[float]:
    """Computes strictly increasing, non-duplicate temporal positions centered in each slice.

    For num_frames=10, yields [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95].
    Centered slicing avoids edge artifacts (black opening/closing frames or GOP transitions).
    """
    if num_frames <= 0:
        raise ValueError(f"num_frames must be a positive integer, got {num_frames}")

    return [(i + 0.5) / float(num_frames) for i in range(num_frames)]


def fraction_to_frame_index(fraction: float, total_frames: int) -> int:
    """Converts a continuous temporal fraction [0, 1] into a valid frame index [0, total_frames - 1]."""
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


def locate_pilot_videos(input_root: Path) -> dict[str, Path]:
    """Finds the 4 required pilot videos within input_root (flat or nested structure)."""
    if not input_root.exists() or not input_root.is_dir():
        raise FileNotFoundError(f"Input directory does not exist or is not a directory: {input_root}")

    found: dict[str, Path] = {}
    for path in input_root.rglob("*.mp4"):
        name = path.name
        if name in REQUIRED_PILOT_FILENAMES:
            found[name] = path

    missing = REQUIRED_PILOT_FILENAMES - set(found.keys())
    if missing:
        raise FileNotFoundError(
            f"Missing required FaceForensics++ pilot video(s) under '{input_root}': "
            f"{sorted(list(missing))}.\n"
            f"Found: {list(found.keys())}.\n"
            f"Expected filenames: {sorted(list(REQUIRED_PILOT_FILENAMES))}."
        )

    return found


def extract_frame_at_index(video_path: Path, frame_index: int) -> tuple[np.ndarray, float]:
    """Decodes a specific frame by index using cv2.VideoCapture.

    Returns:
        (frame_rgb, timestamp_sec)
    """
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
        raise RuntimeError(
            f"Failed to read frame {frame_index} from video {video_path.name}"
        )

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return frame_rgb, timestamp_sec


def get_video_metadata(video_path: Path) -> dict[str, Any]:
    """Retrieves basic video stream metadata."""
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


def detect_primary_face_dlib(
    image_rgb: np.ndarray, detector: Any
) -> tuple[int, int, int, int] | None:
    """Detects frontal faces and returns the bounding box of the largest face.

    Coordinates returned: (left, top, right, bottom).
    Returns None if no face is detected.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    faces = detector(gray, 1)

    if not faces:
        return None

    # If multiple faces detected, select the one with largest area
    largest_face = max(faces, key=lambda rect: rect.width() * rect.height())
    return (largest_face.left(), largest_face.top(), largest_face.right(), largest_face.bottom())


def compute_square_crop_box(
    face_box: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    scale: float = 1.3,
) -> dict[str, Any]:
    """Computes a square crop box centered on the face with a size multiplier.

    Calculates raw square bounds, clipped intersection with the frame, and
    explicit directional padding amounts needed to preserve a perfectly square crop
    even when extending beyond frame boundaries.
    """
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
    is_clipped = is_padded  # raw box exceeded frame boundaries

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
        "is_clipped": is_clipped,
        "target_size": size,
    }


def crop_image_square_with_padding(
    image_rgb: np.ndarray,
    crop_info: dict[str, Any],
) -> np.ndarray:
    """Extracts the slice defined by clipped_box and pads with cv2.BORDER_REPLICATE.

    Guarantees the returned array is strictly square with dimensions
    (target_size, target_size, 3).
    """
    x1_c, y1_c, x2_c, y2_c = crop_info["clipped_box"]
    target_size = crop_info["target_size"]
    padding = crop_info["padding"]

    # Extract valid intersection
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

    # Integrity verification: must be strictly square of size target_size
    if crop.shape[0] != target_size or crop.shape[1] != target_size:
        raise RuntimeError(
            f"Crop dimension mismatch: got ({crop.shape[0]}, {crop.shape[1]}), "
            f"expected ({target_size}, {target_size})"
        )

    return crop


def crop_image(image_rgb: np.ndarray, clipped_box: list[int]) -> np.ndarray:
    """Extracts the raw unpadded slice defined by [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = clipped_box
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid crop bounds: {clipped_box}")
    return image_rgb[y1:y2, x1:x2].copy()


def check_output_directory_guard(out_path: Path, force: bool) -> None:
    """Verifies that out_path does not contain existing files or conflicts unless force=True.

    If out_path exists and contains any files or subdirectories:
      - When force is False: raises FileExistsError explaining the conflict and requiring --force.
      - When force is True: permits overwriting, but NEVER deletes unrelated files.

    Files subject to overwrite when --force is used:
      1. <output_dir>/manifest.json
      2. <output_dir>/contact_sheet.png
      3. <output_dir>/crops/pair{pair_id}_*.png
    """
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


def build_contact_sheet(
    sample_records: list[dict[str, Any]],
    output_path: Path,
    crop_display_size: int = 160,
) -> None:
    """Builds a side-by-side visual contact sheet of real vs fake pilot crops."""
    valid_pairs = [r for r in sample_records if r["status"] == "success"]
    if not valid_pairs:
        return

    # Two columns per pair: Real and Fake
    # Each row is a sampled position
    num_rows = len(valid_pairs)
    margin = 10
    label_height = 36
    row_height = crop_display_size + label_height + margin
    sheet_width = (crop_display_size * 2) + (margin * 3)
    sheet_height = (row_height * num_rows) + margin + 40

    sheet = Image.new("RGB", (sheet_width, sheet_height), color=(24, 24, 27))
    draw = ImageDraw.Draw(sheet)

    draw.text((margin, 12), "FaceForensics++ Pilot Crop Verification (Real vs Fake)", fill=(255, 255, 255))

    for idx, record in enumerate(valid_pairs):
        real_img_path = Path(record["real_crop_path"])
        fake_img_path = Path(record["fake_crop_path"])

        if not real_img_path.exists() or not fake_img_path.exists():
            continue

        real_img = Image.open(real_img_path).resize((crop_display_size, crop_display_size))
        fake_img = Image.open(fake_img_path).resize((crop_display_size, crop_display_size))

        y_offset = 40 + idx * row_height

        # Real column
        x_real = margin
        sheet.paste(real_img, (x_real, y_offset))
        pad_tag = " (padded)" if record.get("is_padded") else ""
        draw.text(
            (x_real, y_offset + crop_display_size + 4),
            f"Pair {record['pair_id']} (Real){pad_tag}\nPos {record['position_index']} f:{record['real_frame_index']}",
            fill=(74, 222, 128),
        )

        # Fake column
        x_fake = margin + crop_display_size + margin
        sheet.paste(fake_img, (x_fake, y_offset))
        draw.text(
            (x_fake, y_offset + crop_display_size + 4),
            f"Pair {record['pair_id']} (Fake){pad_tag}\nPos {record['position_index']} f:{record['fake_frame_index']}",
            fill=(248, 113, 113),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, format="PNG")


def run_pilot_preprocessing(
    input_dir: str | Path,
    output_dir: str | Path,
    num_frames: int = 10,
    scale: float = 1.3,
    force: bool = False,
    detector: Any | None = None,
) -> dict[str, Any]:
    """Executes the deterministic pilot preprocessing workflow.

    Args:
        input_dir: Directory containing pilot MP4 files (585, 599, 585_599, 599_585).
        output_dir: Isolated destination directory for crops and manifest.
        num_frames: Uniform sample count per video (default: 10).
        scale: Bounding box square crop multiplier (default: 1.3).
        force: Overwrite existing outputs if True.
        detector: Optional injected face detector for testing.

    Returns:
        Manifest dictionary summarizing results.
    """
    input_path = Path(input_dir).resolve()
    out_path = Path(output_dir).resolve()
    crops_dir = out_path / "crops"
    manifest_path = out_path / "manifest.json"
    contact_sheet_path = out_path / "contact_sheet.png"

    # Conflicting output guard: verifies out_path does not contain existing files unless force=True
    check_output_directory_guard(out_path, force=force)

    # Resolve detector
    if detector is None:
        detector = get_dlib_detector()

    # Discover the four pilot videos
    video_map = locate_pilot_videos(input_path)

    # Prepare isolated output structure
    crops_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    video_summaries: dict[str, Any] = {}
    coverage_by_pair: dict[str, Any] = {}

    for pair_id, pair_cfg in PILOT_PAIRS.items():
        real_video_path = video_map[pair_cfg["real_filename"]]
        fake_video_path = video_map[pair_cfg["fake_filename"]]

        real_meta = get_video_metadata(real_video_path)
        fake_meta = get_video_metadata(fake_video_path)

        video_summaries[pair_cfg["real_filename"]] = real_meta
        video_summaries[pair_cfg["fake_filename"]] = fake_meta

        # Sample frame positions
        real_samples = sample_frame_indices(num_frames, real_meta["total_frames"])
        fake_samples = sample_frame_indices(num_frames, fake_meta["total_frames"])

        pair_successes = 0
        pair_detection_failures = 0
        pair_alignment_failures = 0

        for sample_idx in range(num_frames):
            r_sample = real_samples[sample_idx]
            f_sample = fake_samples[sample_idx]

            pos_idx = r_sample["position_index"]
            temp_frac = r_sample["temporal_fraction"]
            r_frame_idx = r_sample["frame_index"]
            f_frame_idx = f_sample["frame_index"]

            # 1. Decode original frame
            real_frame, r_timestamp = extract_frame_at_index(real_video_path, r_frame_idx)

            # 2. Detect primary face from the original frame
            face_box = detect_primary_face_dlib(real_frame, detector)

            if face_box is None:
                pair_detection_failures += 1
                records.append({
                    "pair_id": pair_id,
                    "position_index": pos_idx,
                    "temporal_fraction": temp_frac,
                    "real_video": real_meta["filename"],
                    "fake_video": fake_meta["filename"],
                    "real_frame_index": r_frame_idx,
                    "fake_frame_index": f_frame_idx,
                    "real_timestamp_sec": r_timestamp,
                    "fake_timestamp_sec": None,
                    "status": "detection_failed",
                    "reason": "No face detected in original video frame",
                    "real_crop_path": None,
                    "fake_crop_path": None,
                })
                continue

            # 3. Compute 1.3x square crop box with boundary padding calculation
            crop_box_info = compute_square_crop_box(
                face_box=face_box,
                frame_width=real_meta["width"],
                frame_height=real_meta["height"],
                scale=scale,
            )

            # 4. Decode manipulated frame
            fake_frame, f_timestamp = extract_frame_at_index(fake_video_path, f_frame_idx)

            # 5. Verify dimensional alignment
            if fake_frame.shape != real_frame.shape:
                pair_alignment_failures += 1
                records.append({
                    "pair_id": pair_id,
                    "position_index": pos_idx,
                    "temporal_fraction": temp_frac,
                    "real_video": real_meta["filename"],
                    "fake_video": fake_meta["filename"],
                    "real_frame_index": r_frame_idx,
                    "fake_frame_index": f_frame_idx,
                    "status": "alignment_failed",
                    "reason": f"Mismatched frame shapes: real={real_frame.shape}, fake={fake_frame.shape}",
                    "real_crop_path": None,
                    "fake_crop_path": None,
                })
                continue

            # 6. Apply identical square crop coordinates and BORDER_REPLICATE padding to both frames
            real_crop = crop_image_square_with_padding(real_frame, crop_box_info)
            fake_crop = crop_image_square_with_padding(fake_frame, crop_box_info)

            # 7. Write PNG crops
            real_crop_name = f"pair{pair_id}_{Path(real_meta['filename']).stem}_pos{pos_idx:02d}_frame{r_frame_idx:04d}_real.png"
            fake_crop_name = f"pair{pair_id}_{Path(fake_meta['filename']).stem}_pos{pos_idx:02d}_frame{f_frame_idx:04d}_fake.png"

            real_crop_file = crops_dir / real_crop_name
            fake_crop_file = crops_dir / fake_crop_name

            Image.fromarray(real_crop).save(real_crop_file, format="PNG")
            Image.fromarray(fake_crop).save(fake_crop_file, format="PNG")

            pair_successes += 1
            target_size = crop_box_info["target_size"]
            records.append({
                "pair_id": pair_id,
                "position_index": pos_idx,
                "temporal_fraction": temp_frac,
                "real_video": real_meta["filename"],
                "fake_video": fake_meta["filename"],
                "real_frame_index": r_frame_idx,
                "fake_frame_index": f_frame_idx,
                "real_timestamp_sec": r_timestamp,
                "fake_timestamp_sec": f_timestamp,
                "face_box_detected": list(face_box),
                "crop_box_raw": crop_box_info["raw_box"],
                "crop_box_clipped": crop_box_info["clipped_box"],
                "padding": crop_box_info["padding"],
                "is_padded": crop_box_info["is_padded"],
                "is_clipped": crop_box_info["is_clipped"],
                "crop_dimensions": [target_size, target_size],
                "real_crop_filename": real_crop_name,
                "fake_crop_filename": fake_crop_name,
                "real_crop_path": str(real_crop_file.resolve()),
                "fake_crop_path": str(fake_crop_file.resolve()),
                "status": "success",
            })

        coverage_by_pair[pair_id] = {
            "target_positions": num_frames,
            "successful_positions": pair_successes,
            "detection_failures": pair_detection_failures,
            "alignment_failures": pair_alignment_failures,
            "coverage_percent": (pair_successes / float(num_frames)) * 100.0,
        }

    # 8. Render visual contact sheet
    build_contact_sheet(records, contact_sheet_path)

    # 9. Write JSON manifest
    manifest: dict[str, Any] = {
        "metadata": {
            "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "utility": "FaceForensics++ Pilot Preprocessing",
            "version": "1.1.0",
            "provenance_statement": (
                "Evaluation preprocessing using dlib frontal face detector with 1.3x square crop "
                "and cv2.BORDER_REPLICATE boundary padding to preserve strictly square crops. "
                "This pipeline is strictly for FaceForensics++ benchmark reproduction and does not "
                "reproduce or claim to reproduce DeepGuard's original training data cropping."
            ),
            "overwrite_policy": {
                "guard": "Requires --force if output directory exists and is non-empty",
                "overwritable_files": [
                    "manifest.json",
                    "contact_sheet.png",
                    "crops/pair{pair_id}_*.png",
                ],
                "unrelated_files_preserved": True,
            },
            "parameters": {
                "input_dir": str(input_path),
                "output_dir": str(out_path),
                "num_frames_per_video": num_frames,
                "crop_scale_multiplier": scale,
                "boundary_padding_strategy": "cv2.BORDER_REPLICATE",
                "sampling_strategy": "centered_uniform_temporal_fraction",
                "lossless_format": "PNG",
            },
            "video_metadata": video_summaries,
        },
        "summary": {
            "total_pairs": len(PILOT_PAIRS),
            "target_samples_per_pair": num_frames,
            "total_target_positions": len(PILOT_PAIRS) * num_frames,
            "total_successful_positions": sum(c["successful_positions"] for c in coverage_by_pair.values()),
            "total_generated_crops": sum(c["successful_positions"] * 2 for c in coverage_by_pair.values()),
            "coverage_by_pair": coverage_by_pair,
        },
        "records": records,
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FaceForensics++ Pilot Preprocessing Utility for DeepGuard AI."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Root directory containing the 4 FaceForensics++ pilot videos (585, 599, 585_599, 599_585).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Destination directory for extracted crops, manifest, and contact sheet.",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=10,
        help="Number of uniformly spaced frames to sample per video (default: 10).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.3,
        help="Square crop size multiplier around face bounding box (default: 1.3).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Permit overwriting generated files (manifest.json, contact_sheet.png, crops/*.png) if output directory is non-empty. Unrelated files are never deleted.",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("FaceForensics++ Pilot Preprocessing Utility (v1.1.0)")
    print(f"Input Directory  : {args.input_dir}")
    print(f"Output Directory : {args.output_dir}")
    print(f"Samples / Video  : {args.num_frames}")
    print(f"Crop Multiplier  : {args.scale}x (strictly square via BORDER_REPLICATE)")
    print(f"Force Overwrite  : {args.force}")
    print("=" * 70)

    try:
        manifest = run_pilot_preprocessing(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            num_frames=args.num_frames,
            scale=args.scale,
            force=args.force,
        )
        summary = manifest["summary"]
        print("\nPreprocessing completed successfully.")
        print(f"Total Successful Positions: {summary['total_successful_positions']} / {summary['total_target_positions']}")
        print(f"Total Model-Ready Crops   : {summary['total_generated_crops']} strictly square PNG images")
        for pair_id, cov in summary["coverage_by_pair"].items():
            print(f"  Pair {pair_id}: {cov['successful_positions']}/{cov['target_positions']} ({cov['coverage_percent']:.1f}%)")
        print(f"Manifest written to: {Path(args.output_dir) / 'manifest.json'}")
        print(f"Contact sheet saved: {Path(args.output_dir) / 'contact_sheet.png'}")
    except Exception as exc:
        print(f"\n[ERROR] Pilot preprocessing halted: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
