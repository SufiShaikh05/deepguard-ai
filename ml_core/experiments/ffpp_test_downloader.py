"""
Manifest-Driven Test-Set Downloader for FaceForensics++ (Deepfakes c23).

Downloads the exact official 70-pair (280 video) FaceForensics++ c23 test subset
from the authorized EU2 dataset server based on the official test manifest:
  `deepfakes_c23_test_manifest.json`

Key Safety & Reproducibility Guarantees:
  - Downloads ONLY files explicitly specified in the verified 70-pair manifest.
  - Never downloads arbitrary subsets or substitutions.
  - Preserves FaceForensics++ relative directory structure.
  - Validates container headers and frame decodeability before accepting downloads.
  - Uses atomic temporary files (.tmp) during transfer.
  - Resumes safely: skips verified existing files; halts on corrupted existing files.
  - Never prints or exposes private credentials or access tokens.
  - Read-only audit trail saved as download_audit_manifest.json.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
from typing import Any
import urllib.parse
import urllib.request
import urllib.error

import sys
# Ensure ml_core is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_CORE_DIR = PROJECT_ROOT / "ml_core"
if str(ML_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(ML_CORE_DIR))

import cv2

EXPECTED_TEST_PAIRS_COUNT = 70
EXPECTED_ORIGINAL_VIDEOS_COUNT = 140
EXPECTED_MANIPULATED_VIDEOS_COUNT = 140
EXPECTED_TOTAL_FILES_COUNT = 280
EXPECTED_COMPRESSION = "c23"
EXPECTED_SPLIT = "test"
SUPPORTED_SPLITS = ("test", "val")
EXPECTED_MANIPULATION = "Deepfakes"
EXPECTED_DATASET = "FaceForensics++"

# Official EU2 server base endpoint (Kaldir / TUM)
OFFICIAL_EU2_BASE_URL = "http://kaldir.vc.in.tum.de/faceforensics/v3/"


def construct_download_url(base_url: str, relative_path: str) -> str:
    """Constructs a clean download URL from an authorized base URL and relative path.

    Prevents directory traversal attacks and normalizes URL separators.
    """
    clean_rel = relative_path.replace("\\", "/").lstrip("/")
    # Guard against path traversal
    if ".." in clean_rel.split("/"):
        raise ValueError(f"Path traversal detected in relative path: '{relative_path}'")

    parsed_base = urllib.parse.urlparse(base_url)
    if not parsed_base.scheme or not parsed_base.netloc:
        raise ValueError(f"Invalid base server URL: '{base_url}'. Expected http:// or https://")

    base_path = parsed_base.path.rstrip("/")
    full_path = f"{base_path}/{clean_rel}" if base_path else f"/{clean_rel}"
    return urllib.parse.urlunparse((
        parsed_base.scheme,
        parsed_base.netloc,
        full_path,
        parsed_base.params,
        parsed_base.query,
        parsed_base.fragment,
    ))


def validate_mp4_file(file_path: Path) -> bool:
    """Verifies that an MP4 file exists, has a valid container header, and is decodable."""
    if not file_path.is_file() or file_path.stat().st_size < 128:
        return False

    try:
        with open(file_path, "rb") as f:
            header = f.read(64)
            # Standard MP4 container signature box
            if b"ftyp" not in header:
                return False
    except OSError:
        return False

    capture = cv2.VideoCapture(str(file_path))
    if not capture.isOpened():
        return False

    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if frame_count <= 0 or width <= 0 or height <= 0:
            return False

        success, frame = capture.read()
        return bool(success and frame is not None and frame.size > 0)
    except Exception:
        return False
    finally:
        capture.release()


def compute_file_sha256(file_path: Path) -> str:
    """Computes SHA-256 hash in 1MB chunks."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_and_validate_manifest(manifest_path: Path, expected_split: str = "test") -> dict[str, Any]:
    """Loads and validates an official FaceForensics++ c23 manifest (test or val split).

    Supports the official manifest schema:
      - dataset: "FaceForensics++"
      - split: "test" or "val" (enforced against expected_split)
      - manipulation: "Deepfakes"
      - compression: "c23"
      - split_metadata_source
      - official_split_pair_count: 70
      - unique_source_video_ids or unique_test_source_video_ids: 140
      - original_video_files: list of 140 relative paths
      - manipulated_video_files: list of 140 relative paths
      - source_video_overlap_found
      - note

    Enforces:
      - Validates metadata keys, split (expected_split), manipulation ("Deepfakes"), compression ("c23").
      - Exactly 140 unique original paths and 140 unique manipulated paths (280 distinct total paths).
      - Reconstructs and validates exactly 70 unique unordered pair groups.
      - Each unordered pair {A, B} must have both directions: A_B.mp4 and B_A.mp4, and corresponding original videos A.mp4 and B.mp4.
      - Rejects path traversal, unexpected directories, wrong extensions, and malformed filenames.
    """
    if expected_split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split '{expected_split}'. Must be one of {SUPPORTED_SPLITS}.")

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Test manifest not found at: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Manifest at '{manifest_path}' must be a JSON object.")

    # Validate top-level metadata if present
    if "split" in data and str(data["split"]).lower() != expected_split.lower():
        raise ValueError(f"Unexpected split '{data['split']}': manifest must be for '{expected_split}'.")
    if "compression" in data and str(data["compression"]).lower() != EXPECTED_COMPRESSION:
        raise ValueError(f"Unexpected compression '{data['compression']}': expected '{EXPECTED_COMPRESSION}'.")
    if "manipulation" in data and str(data["manipulation"]).lower() != EXPECTED_MANIPULATION.lower():
        raise ValueError(f"Unexpected manipulation '{data['manipulation']}': expected '{EXPECTED_MANIPULATION}'.")

    # If already formatted with 'pairs', check if original_video_files is present
    orig_files_raw = data.get("original_video_files")
    manip_files_raw = data.get("manipulated_video_files")

    if orig_files_raw is None or manip_files_raw is None:
        # Fallback to legacy pairs key if someone passed a custom pairs wrapper
        pairs_list = data.get("pairs") or data.get("test_pairs")
        if not pairs_list:
            raise ValueError(
                f"Manifest at '{manifest_path}' does not contain 'original_video_files' / 'manipulated_video_files' "
                "nor a valid 'pairs' list."
            )
        # Extract files from legacy pairs
        orig_files_raw = []
        manip_files_raw = []
        for p in pairs_list:
            t1, t2 = str(p["target_1"]), str(p["target_2"])
            orig_files_raw.extend([
                p.get("original_1_path") or f"original_sequences/youtube/c23/videos/{t1}.mp4",
                p.get("original_2_path") or f"original_sequences/youtube/c23/videos/{t2}.mp4",
            ])
            manip_files_raw.extend([
                p.get("manipulated_1_path") or f"manipulated_sequences/Deepfakes/c23/videos/{t1}_{t2}.mp4",
                p.get("manipulated_2_path") or f"manipulated_sequences/Deepfakes/c23/videos/{t2}_{t1}.mp4",
            ])

    if not isinstance(orig_files_raw, list) or not isinstance(manip_files_raw, list):
        raise ValueError("'original_video_files' and 'manipulated_video_files' must be lists.")

    if len(orig_files_raw) != EXPECTED_ORIGINAL_VIDEOS_COUNT:
        raise ValueError(
            f"Original video count mismatch: expected {EXPECTED_ORIGINAL_VIDEOS_COUNT}, found {len(orig_files_raw)}."
        )
    if len(manip_files_raw) != EXPECTED_MANIPULATED_VIDEOS_COUNT:
        raise ValueError(
            f"Manipulated video count mismatch: expected {EXPECTED_MANIPULATED_VIDEOS_COUNT}, found {len(manip_files_raw)}."
        )

    # Validate path formatting and collect unique original videos
    original_videos_by_id: dict[str, str] = {}
    for rel_path in orig_files_raw:
        if not isinstance(rel_path, str):
            raise ValueError(f"Invalid original path entry: {rel_path}")
        clean_rel = rel_path.replace("\\", "/").lstrip("/")
        if ".." in clean_rel.split("/"):
            raise ValueError(f"Path traversal detected in original path: '{rel_path}'")
        if not clean_rel.endswith(".mp4"):
            raise ValueError(f"Original path '{rel_path}' must have .mp4 extension.")

        parts = clean_rel.split("/")
        # Expected: original_sequences/youtube/c23/videos/<id>.mp4
        if len(parts) != 5 or parts[0] != "original_sequences" or parts[1] != "youtube" or parts[2] != EXPECTED_COMPRESSION or parts[3] != "videos":
            raise ValueError(f"Unexpected original video directory structure: '{rel_path}'")

        vid_id = Path(parts[4]).stem
        if not vid_id:
            raise ValueError(f"Malformed video ID in '{rel_path}'")
        if vid_id in original_videos_by_id:
            raise ValueError(f"Duplicate original video ID found: '{vid_id}'")
        original_videos_by_id[vid_id] = clean_rel

    if len(original_videos_by_id) != EXPECTED_ORIGINAL_VIDEOS_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_ORIGINAL_VIDEOS_COUNT} unique original video IDs, found {len(original_videos_by_id)}."
        )

    # Parse manipulated paths: manipulated_sequences/Deepfakes/c23/videos/<target>_<source>.mp4
    # Reconstruct pairs and verify bidirectional symmetry
    # Map pair_key (tuple of sorted video IDs) -> dict of directions and paths
    reconstructed_pairs: dict[tuple[str, str], dict[str, Any]] = {}
    seen_manipulated_paths: set[str] = set()

    for rel_path in manip_files_raw:
        if not isinstance(rel_path, str):
            raise ValueError(f"Invalid manipulated path entry: {rel_path}")
        clean_rel = rel_path.replace("\\", "/").lstrip("/")
        if ".." in clean_rel.split("/"):
            raise ValueError(f"Path traversal detected in manipulated path: '{rel_path}'")
        if not clean_rel.endswith(".mp4"):
            raise ValueError(f"Manipulated path '{rel_path}' must have .mp4 extension.")

        parts = clean_rel.split("/")
        # Expected: manipulated_sequences/Deepfakes/c23/videos/<target>_<source>.mp4
        if len(parts) != 5 or parts[0] != "manipulated_sequences" or parts[1] != EXPECTED_MANIPULATION or parts[2] != EXPECTED_COMPRESSION or parts[3] != "videos":
            raise ValueError(f"Unexpected manipulated video directory structure: '{rel_path}'")

        if clean_rel in seen_manipulated_paths:
            raise ValueError(f"Duplicate manipulated path found: '{clean_rel}'")
        seen_manipulated_paths.add(clean_rel)

        stem = Path(parts[4]).stem
        if "_" not in stem:
            raise ValueError(f"Manipulated filename '{parts[4]}' does not follow '<target>_<source>.mp4' convention.")

        target_source = stem.split("_")
        if len(target_source) != 2 or not target_source[0] or not target_source[1]:
            raise ValueError(f"Malformed target_source in manipulated filename: '{parts[4]}'")

        target_id, source_id = target_source[0], target_source[1]
        if target_id == source_id:
            raise ValueError(f"Self-manipulation is invalid: target and source are identical in '{parts[4]}'")

        # Ensure both target and source exist in original videos
        if target_id not in original_videos_by_id:
            raise ValueError(f"Target video '{target_id}' in '{parts[4]}' has no corresponding original video.")
        if source_id not in original_videos_by_id:
            raise ValueError(f"Source video '{source_id}' in '{parts[4]}' has no corresponding original video.")

        pair_key = tuple(sorted([target_id, source_id]))
        if pair_key not in reconstructed_pairs:
            reconstructed_pairs[pair_key] = {
                "t1": pair_key[0],
                "t2": pair_key[1],
                "directions": {},
            }

        dir_key = f"{target_id}_{source_id}"
        if dir_key in reconstructed_pairs[pair_key]["directions"]:
            raise ValueError(f"Duplicate manipulated direction '{dir_key}' found.")
        reconstructed_pairs[pair_key]["directions"][dir_key] = clean_rel

    # Verify that we have exactly 70 pair groups
    if len(reconstructed_pairs) != EXPECTED_TEST_PAIRS_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_TEST_PAIRS_COUNT} unique pair groups, but reconstructed {len(reconstructed_pairs)}."
        )

    # Verify that each pair group has exactly 2 directions: t1_t2 and t2_t1
    pairs_list: list[dict[str, Any]] = []
    all_files: list[dict[str, Any]] = []
    seen_all_paths: set[str] = set()

    for pair_idx, (pair_key, pair_info) in enumerate(sorted(reconstructed_pairs.items())):
        t1, t2 = pair_info["t1"], pair_info["t2"]
        dirs = pair_info["directions"]
        dir_1 = f"{t1}_{t2}"
        dir_2 = f"{t2}_{t1}"

        if dir_1 not in dirs or dir_2 not in dirs:
            missing = [d for d in (dir_1, dir_2) if d not in dirs]
            raise ValueError(f"Pair group ({t1}, {t2}) is missing required direction(s): {missing}")

        pair_id = f"pair_{pair_idx:03d}"
        orig_1_rel = original_videos_by_id[t1]
        orig_2_rel = original_videos_by_id[t2]
        fake_1_rel = dirs[dir_1]
        fake_2_rel = dirs[dir_2]

        pair_entry = {
            "pair_id": pair_id,
            "target_1": t1,
            "target_2": t2,
            "original_1_path": orig_1_rel,
            "original_2_path": orig_2_rel,
            "manipulated_1_path": fake_1_rel,
            "manipulated_2_path": fake_2_rel,
        }
        pairs_list.append(pair_entry)

        items = [
            {"relative_path": orig_1_rel, "type": "original", "video_id": t1, "pair_id": pair_id},
            {"relative_path": orig_2_rel, "type": "original", "video_id": t2, "pair_id": pair_id},
            {"relative_path": fake_1_rel, "type": "manipulated", "video_id": dir_1, "pair_id": pair_id, "target_id": t1, "source_id": t2},
            {"relative_path": fake_2_rel, "type": "manipulated", "video_id": dir_2, "pair_id": pair_id, "target_id": t2, "source_id": t1},
        ]

        for it in items:
            p = it["relative_path"]
            if p not in seen_all_paths:
                seen_all_paths.add(p)
                all_files.append(it)

    # 140 original + 140 manipulated = 280 distinct paths
    if len(seen_all_paths) != EXPECTED_TOTAL_FILES_COUNT:
        raise ValueError(
            f"Total distinct files count mismatch: expected {EXPECTED_TOTAL_FILES_COUNT}, found {len(seen_all_paths)}."
        )

    if len(all_files) != EXPECTED_TOTAL_FILES_COUNT:
        raise ValueError(
            f"Total files entries mismatch: expected {EXPECTED_TOTAL_FILES_COUNT}, found {len(all_files)}."
        )

    split_meta_src = data.get("split_metadata_source") or f"official_splits/{expected_split}.json"

    return {
        "manifest_path": str(manifest_path.resolve()),
        "split": expected_split,
        "split_metadata_source": split_meta_src,
        "pairs_count": len(pairs_list),
        "total_files_count": len(all_files),
        "pairs": pairs_list,
        "files": all_files,
        "original_files_count": len(original_videos_by_id),
        "manipulated_files_count": len(seen_manipulated_paths),
    }


def download_single_file(
    file_info: dict[str, Any],
    base_url: str,
    output_root: Path,
    timeout_sec: int = 60,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Downloads a single file safely using temporary staging, hash calculation, and MP4 validation."""
    rel_path = file_info["relative_path"]
    target_path = output_root / rel_path
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Safe resume check
    if target_path.exists():
        if validate_mp4_file(target_path):
            return {
                "relative_path": rel_path,
                "target_path": str(target_path.resolve()),
                "status": "verified_existing",
                "bytes": target_path.stat().st_size,
                "sha256": compute_file_sha256(target_path),
                "retries": 0,
                "error": None,
            }
        else:
            # STOP on corrupted existing files instead of silently overwriting
            raise RuntimeError(
                f"Existing file '{target_path}' is corrupted or not a decodable MP4. "
                "Halting download to prevent silent corruption. Please inspect or remove this file manually."
            )

    url = construct_download_url(base_url, rel_path)
    temp_path = target_path.with_suffix(".mp4.tmp")

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            if temp_path.exists():
                temp_path.unlink()

            hasher = hashlib.sha256()
            bytes_received = 0

            req = urllib.request.Request(
                url,
                headers={"User-Agent": "DeepGuard-AI-FFpp-Downloader/1.0"},
            )

            with urllib.request.urlopen(req, timeout=timeout_sec) as response, open(temp_path, "wb") as out_f:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    hasher.update(chunk)
                    bytes_received += len(chunk)

            # Validate the downloaded temporary file before promoting to final target
            if not validate_mp4_file(temp_path):
                raise ValueError(f"Downloaded temporary file '{temp_path}' failed MP4 validation.")

            # Atomic move
            temp_path.replace(target_path)

            return {
                "relative_path": rel_path,
                "target_path": str(target_path.resolve()),
                "status": "downloaded",
                "bytes": bytes_received,
                "sha256": hasher.hexdigest(),
                "retries": attempt - 1,
                "error": None,
            }

        except Exception as exc:
            last_error = exc
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

    return {
        "relative_path": rel_path,
        "target_path": str(target_path.resolve()),
        "status": "failed",
        "bytes": 0,
        "sha256": None,
        "retries": max_retries,
        "error": str(last_error),
    }


def run_downloader(
    manifest_path: str | Path,
    output_dir: str | Path,
    server_url: str,
    max_retries: int = 3,
    timeout_sec: int = 60,
    dry_run: bool = False,
    split: str = "test",
) -> dict[str, Any]:
    """Runs the verified manifest-driven dataset download for test or val split."""
    manifest_file = Path(manifest_path).resolve()
    out_root = Path(output_dir).resolve()
    audit_file = out_root / "download_audit_manifest.json"

    # Redact sensitive parameters from logging
    parsed_server = urllib.parse.urlparse(server_url)
    redacted_server = f"{parsed_server.scheme}://{parsed_server.netloc}{parsed_server.path}"

    validated_manifest = parse_and_validate_manifest(manifest_file, expected_split=split)
    files_to_process = validated_manifest["files"]

    out_root.mkdir(parents=True, exist_ok=True)

    if dry_run:
        return {
            "dry_run": True,
            "manifest": str(manifest_file),
            "output_dir": str(out_root),
            "server": redacted_server,
            "split": split,
            "total_files": len(files_to_process),
            "status": "plan_validated",
        }

    results: list[dict[str, Any]] = []
    downloaded_count = 0
    verified_existing_count = 0
    failed_count = 0

    for file_info in files_to_process:
        res = download_single_file(
            file_info=file_info,
            base_url=server_url,
            output_root=out_root,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
        )
        results.append(res)
        if res["status"] == "downloaded":
            downloaded_count += 1
        elif res["status"] == "verified_existing":
            verified_existing_count += 1
        else:
            failed_count += 1

    audit_summary = {
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "manifest_path": str(manifest_file),
        "split": split,
        "output_directory": str(out_root),
        "server_base": redacted_server,
        "total_manifest_files": len(files_to_process),
        "verified_existing": verified_existing_count,
        "newly_downloaded": downloaded_count,
        "failed": failed_count,
        "is_complete": (verified_existing_count + downloaded_count == len(files_to_process)) and failed_count == 0,
        "files": results,
    }

    with open(audit_file, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    return audit_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Manifest-Driven Downloader for FaceForensics++ (Deepfakes c23)."
    )
    parser.add_argument(
        "--manifest-path",
        type=str,
        required=True,
        help="Path to manifest JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Root destination directory for downloaded videos.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["test", "val"],
        default="test",
        help="Dataset split to download (default: 'test').",
    )
    parser.add_argument(
        "--server-url",
        type=str,
        default=OFFICIAL_EU2_BASE_URL,
        help=f"Authorized dataset server base URL (default: official EU2 TUM endpoint '{OFFICIAL_EU2_BASE_URL}').",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum download retry attempts per file (default: 3).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Download socket timeout in seconds (default: 60).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest and test plan without executing downloads.",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("FaceForensics++ Downloader (c23)")
    print(f"Manifest    : {args.manifest_path}")
    print(f"Split       : {args.split}")
    print(f"Destination : {args.output_dir}")
    print(f"Dry Run     : {args.dry_run}")
    print("=" * 70)

    try:
        summary = run_downloader(
            manifest_path=args.manifest_path,
            output_dir=args.output_dir,
            server_url=args.server_url,
            max_retries=args.max_retries,
            timeout_sec=args.timeout,
            dry_run=args.dry_run,
            split=args.split,
        )
        if args.dry_run:
            print(f"\n[OK] Manifest validated successfully! Split: {summary['split']}, total files in plan: {summary['total_files']}")
        else:
            print("\nDownload process completed.")
            print(f"  Verified Existing : {summary['verified_existing']}")
            print(f"  Newly Downloaded  : {summary['newly_downloaded']}")
            print(f"  Failed            : {summary['failed']}")
            print(f"  Dataset Complete  : {summary['is_complete']}")
            print(f"Audit log saved to: {Path(args.output_dir) / 'download_audit_manifest.json'}")
            if not summary["is_complete"]:
                raise SystemExit(1)
    except Exception as exc:
        print(f"\n[ERROR] Downloader halted: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
