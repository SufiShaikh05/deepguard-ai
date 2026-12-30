"""M1.2: exact (SHA-256) and candidate near-duplicate (perceptual hash) analysis."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .common import write_csv

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
CANDIDATE_FIELDS = ["tier", "phash_distance", "dhash_distance", "correlation", "cross_split",
                    "cross_label", "split_a", "path_a", "split_b", "path_b"]
REVIEW_FIELDS = ["candidate_id", "tier", "phash_distance", "correlation", "byte_identical",
                 "split_a", "path_a", "sha256_a", "split_b", "path_b", "sha256_b",
                 "review_sheet", "decision", "reviewer_note"]


def perceptual_hashes(path: Path):
    """Return (pHash bytes, dHash bytes, 64x64 standardised thumbnail)."""
    with Image.open(path) as image:
        gray = image.convert("L")
        p32 = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
        d9 = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
        thumb = np.asarray(gray.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
    low = cv2.dct(p32)[:8, :8].flatten()
    phash = np.packbits(low > np.median(low[1:]))
    dhash = np.packbits((d9[:, 1:] > d9[:, :-1]).flatten())
    thumb = thumb.ravel() - thumb.mean()
    norm = float(np.linalg.norm(thumb))
    return phash, dhash, (thumb / norm if norm > 0 else thumb)


def analyse_duplicates(records: list[dict], data_dir: Path, settings: dict, workers: int = 4):
    by_sha = defaultdict(list)
    for r in records:
        by_sha[r["sha256"]].append(r)
    exact = [{"sha256": sha, "paths": [r["relative_path"] for r in group],
              "splits": sorted({r["split"] for r in group}),
              "labels": sorted({r["label"] for r in group})}
             for sha, group in sorted(by_sha.items()) if len(group) > 1]

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        hashed = list(pool.map(lambda r: perceptual_hashes(Path(data_dir) / r["relative_path"]), records))
    phash = np.stack([h[0] for h in hashed])
    dhash = np.stack([h[1] for h in hashed])
    thumbs = np.stack([h[2] for h in hashed])
    index = {r["relative_path"]: i for i, r in enumerate(records)}

    limit = settings["phash_candidate_max_distance"]
    candidates = []
    for start in range(0, len(records), 256):
        block = phash[start:start + 256]
        distance = _POPCOUNT[block[:, None, :] ^ phash[None, :, :]].sum(axis=2, dtype=np.int16)
        for a, b in zip(*np.nonzero(distance <= limit)):
            i, j = start + int(a), int(b)
            first, second = records[i], records[j]
            # Each unordered pair once; the designed real/fake pairing is reported separately.
            if j <= i or first["counterpart_path"] == second["relative_path"]:
                continue
            corr = float(thumbs[i] @ thumbs[j])
            strong = (distance[a, b] <= settings["strong_max_distance"]
                      and corr >= settings["strong_min_correlation"])
            candidates.append({
                "tier": "strong_candidate" if strong else "review",
                "phash_distance": int(distance[a, b]),
                "dhash_distance": int(_POPCOUNT[dhash[i] ^ dhash[j]].sum()),
                "correlation": f"{corr:.5f}",
                "cross_split": int(first["split"] != second["split"]),
                "cross_label": int(first["label"] != second["label"]),
                "split_a": first["split"], "path_a": first["relative_path"],
                "split_b": second["split"], "path_b": second["relative_path"]})
    candidates.sort(key=lambda c: (-c["cross_split"], c["tier"] != "strong_candidate",
                                   c["phash_distance"], -float(c["correlation"]),
                                   c["path_a"], c["path_b"]))

    paired = [int(_POPCOUNT[phash[i] ^ phash[index[r["counterpart_path"]]]].sum())
              for i, r in enumerate(records) if r["label"] == "real"]
    summary = {
        "images": len(records),
        "exact_duplicate_groups": len(exact),
        "exact_duplicate_groups_cross_split": sum(len(g["splits"]) > 1 for g in exact),
        "near_candidates": len(candidates),
        "near_candidates_cross_split": sum(c["cross_split"] for c in candidates),
        "strong_candidates_cross_split": sum(
            c["cross_split"] and c["tier"] == "strong_candidate" for c in candidates),
        "designed_real_fake_pair_phash_distance": {
            "median": float(np.median(paired)) if paired else None,
            "max": max(paired) if paired else None},
        "method": "64-bit DCT pHash all-pairs; correlation of 64x64 grayscale thumbnails; dHash reported",
        "thresholds": settings,
        "limitations": [
            "Candidates are NOT confirmed duplicates; review them by eye.",
            "Aligned portrait crops can collide in perceptual hashes without being duplicates.",
            "Flipped, cropped, rotated or heavily edited copies can be missed.",
            "This does not detect the same person in different photographs."],
    }
    return exact, candidates, summary


def candidate_id(sha_a: str, path_a: str, sha_b: str, path_b: str) -> str:
    """Stable across runs; the leading C stops spreadsheets reading it as a number."""
    return "C" + hashlib.sha256("|".join((sha_a, path_a, sha_b, path_b)).encode()).hexdigest()[:16]


def ids_digest(ids) -> str:
    """Identifies the candidate list, so rows cannot be dropped from the review unnoticed."""
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def write_review_files(candidates: list[dict], records: list[dict], data_dir: Path,
                       run_dir: Path, per_sheet: int = 30) -> dict:
    """Blank review CSV plus picture sheets for EVERY cross-split candidate."""
    sha = {r["relative_path"]: r["sha256"] for r in records}
    rows = []
    for number, item in enumerate(c for c in candidates if c["cross_split"]):
        a, b = item["path_a"], item["path_b"]
        rows.append({
            "candidate_id": candidate_id(sha[a], a, sha[b], b), "tier": item["tier"],
            "phash_distance": item["phash_distance"], "correlation": item["correlation"],
            "byte_identical": int(sha[a] == sha[b]),
            "split_a": item["split_a"], "path_a": a, "sha256_a": sha[a],
            "split_b": item["split_b"], "path_b": b, "sha256_b": sha[b],
            "review_sheet": f"duplicates_review_{number // per_sheet + 1:03d}.png",
            "decision": "", "reviewer_note": ""})
    write_csv(Path(run_dir) / "duplicate_review.csv", rows, REVIEW_FIELDS)
    for start in range(0, len(rows), per_sheet):
        _sheet(rows[start:start + per_sheet], data_dir, Path(run_dir) / rows[start]["review_sheet"])
    return {"cross_split_candidates": len(rows), "reviewed": 0, "pending": len(rows),
            "review_file": "duplicate_review.csv",
            "candidate_ids_sha256": ids_digest(r["candidate_id"] for r in rows),
            "review_sheets": -(-len(rows) // per_sheet)}


def _sheet(chosen: list[dict], data_dir: Path, output: Path) -> None:
    sheet = Image.new("RGB", (520, 200 * len(chosen)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, item in enumerate(chosen):
        top = row * 200
        for column, key in enumerate(("path_a", "path_b")):
            with Image.open(Path(data_dir) / item[key]) as image:
                thumb = image.convert("RGB")
                thumb.thumbnail((250, 175))
                sheet.paste(thumb, (column * 260, top + 22))
            draw.text((column * 260 + 2, top + 2), item[key], fill="black")
        draw.text((2, top + 12), f"{item['candidate_id']} {item['tier']} "
                                 f"phash={item['phash_distance']} corr={item['correlation']}",
                  fill="black")
    sheet.save(output)
