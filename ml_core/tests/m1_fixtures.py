"""Synthetic dataset in the same shape as the real one. No real faces, no personal data."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

PAIRS = {"train": 8, "val": 6, "test": 4}


def build_dataset(root: Path, seed: int = 0) -> dict:
    """Each pair is its own component except the first two val pairs, which share a source."""
    rng = np.random.default_rng(seed)
    rows, splits, number = [], {}, 0
    for split, count in PAIRS.items():
        split_rows = []
        for index in range(count):
            number += 1
            source = f"{number:05d}.jpg"
            if split == "val" and index == 1:
                source = split_rows[0]["source_identity"]
            row = {"id": str(number), "fake_file": f"fake/fake_{number:05d}.jpg",
                   "real_file": f"real/real_{number:05d}.jpg", "method": "inswapper_128",
                   "source_identity": source, "target_face": f"t{number:05d}.jpg",
                   "label_fake": "1", "label_real": "0"}
            split_rows.append(row)
            base = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
            smooth = Image.fromarray(base).resize((64, 64), Image.Resampling.BICUBIC)
            noise = rng.normal(0, 14, (64, 64, 3))
            sharp = Image.fromarray(np.clip(np.asarray(smooth) + noise, 0, 255).astype(np.uint8))
            for label, image in (("real", sharp), ("fake", smooth)):
                folder = root / "data" / split / label
                folder.mkdir(parents=True, exist_ok=True)
                image.save(folder / Path(row[f"{label}_file"]).name, quality=95)
        rows += split_rows
        components = sorted({r["source_identity"] for r in split_rows})
        splits[split] = {
            "rows": count, "components": len(components),
            "identities": len({r[k] for r in split_rows for k in ("source_identity", "target_face")}),
            "component_ids": [f"{split}-{i}" for i in range(len(components))], "pairs": split_rows}

    metadata = root / "metadata.csv"
    with metadata.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    total = sum(s["components"] for s in splits.values())
    manifest = root / "split.json"
    manifest.write_text(json.dumps({
        "dataset": "synthetic", "seed": 20260920, "source_metadata_rows": len(rows),
        "connected_components": total, "split_rule": "test", "excluded_unmatched_files": [],
        "splits": splits}), encoding="utf-8")

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    expected = {
        "metadata_sha256": digest(metadata), "split_manifest_sha256": digest(manifest),
        "checkpoint_sha256": "", "onnx_sha256": "", "metadata_rows": len(rows),
        "method": "inswapper_128", "split_seed": 20260920, "pairs": dict(PAIRS),
        "components": {k: v["components"] for k, v in splits.items()}, "total_components": total}
    return {"data": root / "data", "metadata": metadata, "manifest": manifest, "expected": expected}
