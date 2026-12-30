"""What must be identical for a second run to count as a reproduction of the first."""

from __future__ import annotations

import hashlib
from importlib import metadata
from pathlib import Path

from .common import read_csv, sha256_file
from .environment import LOCK_FILE, locked_versions

REPO_ROOT = Path(__file__).resolve().parents[2]
# Every source file that can change a number in a run.
CODE_PATTERNS = ("ml_core/evaluation/*.py", "ml_core/utils/*.py", "ml_core/models/*.py",
                 "ml_core/data/dataset.py", "ml_core/experiments/severity_sweep.py",
                 "ml_core/experiments/robustness_benchmark.py",
                 "ml_core/requirements-eval.lock.txt",
                 "backend/app/services/image_service.py", "backend/app/utils/exceptions.py")
INPUT_HASHES = ("metadata_sha256", "split_manifest_sha256", "m1_config_sha256",
                "dataset_manifest_sha256")
MODEL_HASHES = ("ml_config_sha256", "checkpoint_sha256", "onnx_sha256")


def code_fingerprint(root: Path = REPO_ROOT) -> str:
    """SHA-256 over the source files. Line endings are normalised (Git on Windows)."""
    digest = hashlib.sha256()
    for pattern in CODE_PATTERNS:
        files = sorted(root.glob(pattern))
        if not files:
            raise FileNotFoundError(f"No source file matches {pattern}")
        for path in files:
            content = path.read_bytes().replace(b"\r\n", b"\n")
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(content).digest())
    return digest.hexdigest()


def package_versions() -> dict[str, str | None]:
    """Installed version of every package the lock applies to on this machine."""
    versions = {}
    for name in sorted(locked_versions(LOCK_FILE)):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def compare_identity(new: dict, old: dict, with_model: bool) -> dict:
    """Item-by-item comparison of two report.json payloads. Absent never counts as identical."""
    def items(report):
        return {**report.get("hashes", {}),
                **{k: report.get(k) for k in ("code_sha256", "python_version", "package_versions")}}

    a, b = items(new), items(old)
    names = [*INPUT_HASHES, "code_sha256", "python_version", "package_versions"]
    if with_model:
        names += [n for n in MODEL_HASHES if n != "onnx_sha256" or n in a or n in b]
    return {name: "identical" if a.get(name) and a.get(name) == b.get(name) else "DIFFERENT"
            for name in names}


def compare_outputs(current: Path, previous: Path, tolerance: float = 1e-3) -> dict:
    """Did the manifest and the predictions come out the same?"""
    result = {}
    for name in ("dataset_manifest.csv", "predictions.csv"):
        a, b = current / name, previous / name
        if not (a.is_file() and b.is_file()):
            result[name] = "not present in both runs"
        elif name == "dataset_manifest.csv":
            result[name] = "identical" if sha256_file(a) == sha256_file(b) else "DIFFERENT"
        else:
            def index(path):
                return {(r["condition"], r["relative_path"]): r for r in read_csv(path)}
            new, old = index(a), index(b)
            if set(new) != set(old) or not new:
                result[name] = "DIFFERENT set of predictions"
                continue
            flips = sum(new[k]["predicted_label"] != old[k]["predicted_label"] for k in new)
            drift = max(abs(float(new[k]["logit_margin"]) - float(old[k]["logit_margin"])) for k in new)
            result[name] = {"decision_changes": flips, "max_margin_difference": drift,
                            "reproduced": flips == 0 and drift <= tolerance}
    return result
