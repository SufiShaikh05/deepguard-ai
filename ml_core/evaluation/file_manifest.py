"""M1.1: verify metadata + original split manifest, then hash every processed image."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, JpegImagePlugin

from .common import LABELS, SPLITS, M1Error, read_csv, sha256_file

PAIR_FIELDS = ("id", "fake_file", "real_file", "method",
               "source_identity", "target_face", "label_fake", "label_real")
IGNORED_NAMES = {".gitkeep", "desktop.ini", "thumbs.db", ".ds_store"}
FILE_FIELDS = ["relative_path", "split", "label", "label_id", "pair_id", "counterpart_path",
               "component_id", "source_identity", "target_face", "file_size", "sha256",
               "width", "height", "format", "mode", "jpeg_subsampling", "jpeg_progressive",
               "jpeg_qtable_mean", "has_exif"]


class _UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Smallest name is the root, so component ids are stable across runs.
            keep, drop = sorted((ra, rb))
            self.parent[drop] = keep


def verify_inputs(metadata_path: Path, split_path: Path, expected: dict) -> dict:
    """Cross-check the metadata and the original split manifest.

    Returns {"checks", "pairs", "hashes"}; each pair carries its split and component.
    """
    hashes = {"metadata_sha256": sha256_file(metadata_path),
              "split_manifest_sha256": sha256_file(split_path)}
    rows = read_csv(metadata_path)
    manifest = json.loads(Path(split_path).read_text(encoding="utf-8-sig"))
    checks: dict[str, bool] = {}
    checks["metadata_sha256_matches"] = hashes["metadata_sha256"] == expected["metadata_sha256"].lower()
    checks["split_manifest_sha256_matches"] = (
        hashes["split_manifest_sha256"] == expected["split_manifest_sha256"].lower())

    by_id = {r["id"]: r for r in rows}
    checks["metadata_row_count"] = len(rows) == expected["metadata_rows"]
    checks["metadata_ids_unique"] = len(by_id) == len(rows)
    checks["metadata_method"] = {r["method"] for r in rows} == {expected["method"]}
    checks["metadata_labels"] = all(r["label_fake"] == "1" and r["label_real"] == "0" for r in rows)
    for key in ("fake_file", "real_file"):
        names = [Path(r[key]).name.lower() for r in rows]
        checks[f"unique_{key}_names"] = len(set(names)) == len(names)
    checks["split_seed"] = str(manifest.get("seed")) == str(expected["split_seed"])

    pairs, seen = [], []
    for split in SPLITS:
        block = manifest["splits"][split]
        for pair in block["pairs"]:
            seen.append(str(pair["id"]))
            pairs.append({**{k: str(pair[k]) for k in PAIR_FIELDS}, "split": split})
        checks[f"{split}_pair_count"] = len(block["pairs"]) == expected["pairs"][split]
    checks["every_metadata_row_in_exactly_one_split"] = sorted(seen) == sorted(by_id)
    checks["manifest_records_equal_metadata"] = all(
        p["id"] in by_id and all(p[k] == str(by_id[p["id"]][k]) for k in PAIR_FIELDS) for p in pairs)

    uf = _UnionFind()
    for row in rows:
        uf.union(row["source_identity"].strip(), row["target_face"].strip())
    comp_splits, split_nodes, split_comps = defaultdict(set), defaultdict(set), defaultdict(set)
    for pair in pairs:
        pair["component_id"] = uf.find(pair["source_identity"].strip())
        comp_splits[pair["component_id"]].add(pair["split"])
        split_comps[pair["split"]].add(pair["component_id"])
        split_nodes[pair["split"]].update(
            (pair["source_identity"].strip(), pair["target_face"].strip()))
    total = len({uf.find(x) for x in list(uf.parent)})
    checks["total_components"] = total == expected["total_components"] == int(manifest["connected_components"])
    checks["no_component_crosses_splits"] = all(len(v) == 1 for v in comp_splits.values())

    declared_ids = []
    for split in SPLITS:
        block = manifest["splits"][split]
        checks[f"{split}_component_count"] = (
            len(split_comps[split]) == expected["components"][split] == int(block["components"]))
        checks[f"{split}_node_count"] = len(split_nodes[split]) == int(block["identities"])
        checks[f"{split}_component_ids_length"] = len(block["component_ids"]) == int(block["components"])
        declared_ids += [json.dumps(c, sort_keys=True) for c in block["component_ids"]]
    checks["declared_component_ids_unique"] = len(declared_ids) == len(set(declared_ids))

    return {"checks": checks, "pairs": pairs, "hashes": hashes}


def _describe(path: Path) -> dict:
    with Image.open(path) as image:
        info = {"width": image.width, "height": image.height, "format": image.format,
                "mode": image.mode, "jpeg_subsampling": "", "jpeg_progressive": "",
                "jpeg_qtable_mean": "", "has_exif": int(bool(image.getexif()))}
        if image.format == "JPEG":
            info["jpeg_subsampling"] = JpegImagePlugin.get_sampling(image)
            info["jpeg_progressive"] = int(bool(image.info.get("progressive")))
            tables = list(getattr(image, "quantization", {}).values())
            if tables:
                info["jpeg_qtable_mean"] = f"{sum(map(sum, tables)) / sum(map(len, tables)):.4f}"
        image.load()  # a truncated or corrupt file fails here
    return info


def build_file_manifest(data_dir: Path, pairs: list[dict], workers: int = 4):
    """One record per expected image, sorted by relative path. Never writes to data_dir."""
    data_dir = Path(data_dir)
    expected: dict[str, dict] = {}
    for pair in pairs:
        paths = {label: f"{pair['split']}/{label}/{Path(pair[label + '_file']).name}" for label in LABELS}
        for label_id, label in enumerate(LABELS):
            expected[paths[label]] = {
                "relative_path": paths[label], "split": pair["split"], "label": label,
                "label_id": label_id, "pair_id": pair["id"],
                "counterpart_path": paths[LABELS[1 - label_id]],
                "component_id": pair["component_id"],
                "source_identity": pair["source_identity"], "target_face": pair["target_face"]}

    present = {p.relative_to(data_dir).as_posix() for p in data_dir.rglob("*")
               if p.is_file() and p.name.lower() not in IGNORED_NAMES}
    missing = sorted(set(expected) - present)
    unexpected = sorted(present - set(expected))

    def build(rel: str):
        path = data_dir / rel
        try:
            return {**expected[rel], "file_size": path.stat().st_size,
                    "sha256": sha256_file(path), **_describe(path)}, None
        except Exception as error:  # noqa: BLE001 - reported, then the run stops
            return None, f"{rel}: {type(error).__name__}: {error}"

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(build, sorted(set(expected) & present)))
    records = [r for r, _ in results if r]
    unreadable = [e for _, e in results if e]
    checks = {"no_missing_images": not missing, "no_unexpected_files": not unexpected,
              "all_images_decode": not unreadable,
              "image_count": len(records) == 2 * len(pairs)}
    detail = {"missing": missing, "unexpected": unexpected, "unreadable": unreadable,
              "counts": dict(sorted(Counter(f"{r['split']}/{r['label']}" for r in records).items()))}
    return records, checks, detail


def require(checks: dict[str, bool], stage: str) -> None:
    failed = sorted(name for name, ok in checks.items() if not ok)
    if failed:
        raise M1Error(f"{stage} failed: {', '.join(failed)}")
