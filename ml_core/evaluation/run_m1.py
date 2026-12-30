"""One command for M1. Run from ml_core:  python -m evaluation.run_m1 --help"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata as package_metadata
from pathlib import Path

ML_CORE = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_CORE.parent
if str(ML_CORE) not in sys.path:
    sys.path.insert(0, str(ML_CORE))

import numpy as np  # noqa: E402

from evaluation import HARNESS_VERSION  # noqa: E402
from evaluation.environment import LOCK_FILE, check_lock  # noqa: E402
from evaluation.reproducibility import (code_fingerprint, compare_identity,  # noqa: E402
                                        compare_outputs, package_versions)
from evaluation.common import LABELS, M1Error, sha256_file, write_csv, write_json  # noqa: E402
from evaluation.file_manifest import (FILE_FIELDS, build_file_manifest, require,  # noqa: E402
                                      verify_inputs)

STAGES = ("manifest", "duplicates", "shortcuts", "baseline")
PACKAGES = ("torch", "timm", "numpy", "pillow", "opencv-python", "opencv-python-headless",
            "scikit-learn", "matplotlib", "onnxruntime", "PyYAML")
PREDICTION_FIELDS = ["condition", "relative_path", "pair_id", "component_id", "true_label",
                     "predicted_label", "correct", "logit_real", "logit_fake", "logit_margin",
                     "p_fake"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="DeepGuard M1 reproducible evaluation (read-only).")
    p.add_argument("--metadata", required=True, type=Path, help="original metadata.csv")
    p.add_argument("--split-manifest", required=True, type=Path, help="identity_safe_split.json")
    p.add_argument("--data-dir", type=Path, default=ML_CORE / "data" / "processed")
    p.add_argument("--checkpoint", type=Path, default=ML_CORE / "checkpoints" / "best_model.pth")
    p.add_argument("--onnx", type=Path, default=REPO_ROOT / "backend/app/ml_assets/model.onnx")
    p.add_argument("--skip-onnx", action="store_true")
    p.add_argument("--ml-config", type=Path, default=ML_CORE / "configs" / "config.yaml")
    p.add_argument("--m1-config", type=Path, default=Path(__file__).with_name("m1_config.json"))
    p.add_argument("--output-root", type=Path, default=ML_CORE / "evaluation_runs")
    p.add_argument("--run-name", help="default: m1_<UTC timestamp>")
    p.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    p.add_argument("--smoke-pairs", type=int,
                   help="model stage only: use N val pairs; result is marked not final")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, help="torch CPU threads (default: torch's choice)")
    p.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    p.add_argument("--compare-with", type=Path, help="an earlier run directory to reproduce")
    return p.parse_args(argv)


def make_run_dir(args) -> Path:
    name = args.run_name or "m1_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = args.output_root.resolve()
    run_dir = (root / name).resolve()
    for protected in (args.data_dir, args.checkpoint.parent, args.onnx.parent,
                      ML_CORE / "experiments"):
        if run_dir.is_relative_to(protected.resolve()):
            raise M1Error(f"Output may not be written inside {protected}")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise M1Error(f"Refusing to overwrite an existing run: {run_dir}")
    created_root = not root.exists()
    run_dir.mkdir(parents=True, exist_ok=True)
    if created_root:
        (root / ".gitignore").write_text("*\n", encoding="utf-8")  # keep outputs out of Git
    return run_dir


def environment() -> dict:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = package_metadata.version(package)
        except package_metadata.PackageNotFoundError:
            pass

    def git(*command):
        try:
            return subprocess.run(["git", *command], cwd=REPO_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain")
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": versions, "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": None if status is None else bool(status)}


def run_baseline(args, config, records, run_dir, summary) -> None:
    import torch

    from evaluation import baseline, metrics, report

    expected = config["expected"]
    checkpoint_hash = sha256_file(args.checkpoint)
    summary["checks"]["checkpoint_sha256_matches"] = checkpoint_hash == expected["checkpoint_sha256"].lower()
    require(summary["checks"], "Checkpoint verification")
    use_onnx = not args.skip_onnx
    if use_onnx:
        if not args.onnx.is_file():
            raise M1Error(f"ONNX model not found: {args.onnx} (use --skip-onnx to omit parity)")
        summary["checks"]["onnx_sha256_matches"] = sha256_file(args.onnx) == expected["onnx_sha256"].lower()
        require(summary["checks"], "ONNX verification")

    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True, warn_only=True)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    ml_config = baseline.load_ml_config(args.ml_config)
    image_size = int(ml_config["data"]["image_size"])

    val = [r for r in records if r["split"] == baseline.EVALUATION_SPLIT]
    if args.smoke_pairs:
        keep = set(sorted({r["pair_id"] for r in val})[: args.smoke_pairs])
        val = [r for r in val if r["pair_id"] in keep]
        summary["final"] = False
    parity = baseline.check_preprocessing_parity(
        args.data_dir, val, config["parity_images_per_class"], image_size, REPO_ROOT)
    summary["preprocessing_parity"] = parity
    summary["checks"]["preprocessing_parity"] = (
        all(parity[k]["status"] == "identical" for k in ("training_dataset", "backend"))
        and all(parity["checked_per_class"].values()))
    require(summary["checks"], "Preprocessing parity")

    model = baseline.load_model(args.checkpoint, ml_config, device)
    labels = np.array([r["label_id"] for r in val])
    clusters = [r["component_id"] for r in val]
    predictions, results, sweeps = [], {}, {}
    for condition in config["conditions"]:
        logits = baseline.predict(model, args.data_dir, val, condition, image_size,
                                  args.batch_size, device)
        if condition["type"] == "none" and use_onnx:
            summary["onnx_parity"] = baseline.onnx_parity(args.onnx, args.data_dir, val, logits,
                                                          image_size)
            parity = summary["onnx_parity"]
            summary["checks"]["onnx_parity"] = (
                parity["decision_disagreements"] == 0
                and parity["max_abs_logit_difference"] <= config["onnx_max_logit_difference"])
        margin = logits[:, 1] - logits[:, 0]
        name = condition["name"]
        results[name] = metrics.evaluate_scores(labels, margin)
        results[name]["ci95"] = metrics.bootstrap_ci(
            labels, margin, clusters, config["metric_bootstrap_resamples"], config["seed"])
        sweeps[name] = metrics.threshold_sweep(labels, margin)
        for record, (real, fake), m, predicted in zip(val, logits, margin, metrics.decide(margin)):
            predictions.append({
                "condition": name, "relative_path": record["relative_path"],
                "pair_id": record["pair_id"], "component_id": record["component_id"],
                "true_label": record["label"], "predicted_label": LABELS[predicted],
                "correct": int(predicted == record["label_id"]),
                "logit_real": f"{real:.6f}", "logit_fake": f"{fake:.6f}",
                "logit_margin": f"{m:.6f}",
                "p_fake": f"{1 / (1 + np.exp(-m)):.8f}"})
        write_csv(run_dir / "predictions.csv", predictions, PREDICTION_FIELDS)

    if "original" in results:
        base = {p["relative_path"]: p["predicted_label"] for p in predictions
                if p["condition"] == "original"}
        for name in results:
            rows = [p for p in predictions if p["condition"] == name]
            results[name]["prediction_flip_rate_vs_original"] = float(np.mean(
                [p["predicted_label"] != base[p["relative_path"]] for p in rows]))

    history = []
    for name, reference in config.get("historical_reference", {}).items():
        if isinstance(reference, dict) and name in results and not args.smoke_pairs:
            for key, value in reference.items():
                history.append({"condition": name, "metric": key, "reported": value,
                                "measured": results[name][key],
                                "difference": results[name][key] - value})
    summary.update({
        "metrics": results, "historical_comparison": history,
        "decision_rule": "fake iff logit_fake > logit_real (argmax over classes "
                         f"{list(LABELS)}); same as inference_service and gradcam_engine",
        "evaluated_images": len(val), "ml_config": ml_config,
        "checks": {**summary["checks"],
                   "checkpoint_unchanged": sha256_file(args.checkpoint) == checkpoint_hash}})
    summary["hashes"].update({"checkpoint_sha256": checkpoint_hash,
                              "ml_config_sha256": sha256_file(args.ml_config)})
    if use_onnx:
        summary["hashes"]["onnx_sha256"] = sha256_file(args.onnx)
    write_json(run_dir / "metrics.json", results)
    write_json(run_dir / "threshold_sweep.json", sweeps)
    report.plot_metrics(results, run_dir / "plot_metrics.png")
    report.plot_margins(predictions, run_dir / "plot_margins.png")


def skipped_verifications(args, summary) -> list[str]:
    skipped = [f"stage:{stage}" for stage in STAGES if stage not in args.stages]
    if "preprocessing_parity" not in summary["checks"]:
        skipped.append("preprocessing_parity")
    if "onnx_parity" not in summary["checks"]:
        skipped.append("onnx_parity")
    return skipped


def open_items(summary) -> list[str]:
    """What still stands between this run and M1 acceptance. A run alone never accepts M1."""
    items = []
    if summary["status"] != "COMPUTATIONAL_COMPLETE":
        items.append(f"run status is {summary['status']}, not COMPUTATIONAL_COMPLETE")
    pending = summary.get("duplicates", {}).get("review", {}).get("cross_split_candidates")
    if pending is None:
        items.append("duplicate analysis not run")
    elif pending:
        items.append(f"manual review pending for {pending} cross-split candidates")
    if not summary["environment_lock"]["matches"]:
        items.append("installed packages do not match requirements-eval.lock.txt")
    items.append("reproduction by a second run not yet confirmed (evaluation.review)")
    return items


def run(args) -> Path:
    for path in (args.metadata, args.split_manifest, args.m1_config, args.data_dir):
        if not path.exists():
            raise M1Error(f"Not found: {path}")
    if "baseline" in args.stages:
        for path in (args.checkpoint, args.ml_config):
            if not path.is_file():
                raise M1Error(f"Not found: {path}")
    if args.compare_with and not all((args.compare_with / n).is_file()
                                     for n in ("dataset_manifest.csv", "report.json")):
        raise M1Error(f"--compare-with is not an earlier run folder: {args.compare_with}")
    if args.compare_with and "baseline" in args.stages and not (args.compare_with / "predictions.csv").is_file():
        raise M1Error(f"--compare-with run has no predictions.csv: {args.compare_with}")
    config = json.loads(args.m1_config.read_text(encoding="utf-8"))
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    run_dir = make_run_dir(args)
    started = datetime.now(timezone.utc)
    summary = {"harness_version": HARNESS_VERSION, "status": "FAILED", "final": True,
               "checks": {}, "skipped_verifications": [], "hashes": {"m1_config_sha256": sha256_file(args.m1_config)},
               "seed": config["seed"], "config": config}
    try:
        print("[1/4] Verifying metadata and split manifest, hashing images...", flush=True)
        inputs = verify_inputs(args.metadata, args.split_manifest, config["expected"])
        summary["checks"].update(inputs["checks"])
        summary["hashes"].update(inputs["hashes"])
        require(summary["checks"], "Input verification")
        records, checks, detail = build_file_manifest(args.data_dir, inputs["pairs"], args.workers)
        summary["checks"].update(checks)
        summary["dataset"] = detail
        write_csv(run_dir / "dataset_manifest.csv", records, FILE_FIELDS)
        summary["hashes"]["dataset_manifest_sha256"] = sha256_file(run_dir / "dataset_manifest.csv")
        require(summary["checks"], "Dataset verification")

        if "duplicates" in args.stages:
            from evaluation import duplicates

            print("[2/4] Duplicate analysis...", flush=True)
            exact, candidates, dup = duplicates.analyse_duplicates(
                records, args.data_dir, config["duplicates"], args.workers)
            summary["duplicates"] = dup
            write_json(run_dir / "duplicates_exact.json", {"summary": dup, "exact_groups": exact})
            write_csv(run_dir / "duplicates_near_candidates.csv", candidates,
                      duplicates.CANDIDATE_FIELDS)
            dup["review"] = duplicates.write_review_files(candidates, records, args.data_dir, run_dir)
            write_json(run_dir / "duplicates_exact.json", {"summary": dup, "exact_groups": exact})

        if "shortcuts" in args.stages:
            from evaluation import report, shortcuts

            print("[3/4] Shortcut audit...", flush=True)
            features = shortcuts.extract_features(records, args.data_dir, args.workers)
            table, shortcut_summary = shortcuts.analyse_shortcuts(
                features, config["bootstrap_resamples"], config["seed"])
            summary["shortcuts"] = shortcut_summary
            write_csv(run_dir / "shortcut_features.csv", features,
                      ["relative_path", "split", "label", "pair_id", "component_id",
                       *shortcuts.FEATURES])
            write_csv(run_dir / "shortcut_comparison.csv", table, list(table[0]) if table else ["split"])
            write_json(run_dir / "shortcut_summary.json", {**shortcut_summary, "comparisons": table})
            report.plot_shortcuts(table, run_dir / "plot_shortcuts.png")

        if "baseline" in args.stages:
            print("[4/4] Frozen baseline on internal validation...", flush=True)
            run_baseline(args, config, records, run_dir, summary)
            require(summary["checks"], "Post-run verification")

        summary["checks"]["source_images_unchanged"] = all(
            sha256_file(args.data_dir / r["relative_path"]) == r["sha256"] for r in records)
        require(summary["checks"], "Read-only verification")
        summary["skipped_verifications"] = skipped_verifications(args, summary)
        summary.update({"code_sha256": code_fingerprint(), "package_versions": package_versions(),
                        "python_version": platform.python_version()})
        if args.compare_with:
            reproduce(args, run_dir, summary)
        summary["environment_lock"] = check_lock(LOCK_FILE)
        # The status is decided last. Until this line it is FAILED.
        summary["status"] = ("PARTIAL" if summary["skipped_verifications"] or not summary["final"]
                             else "COMPUTATIONAL_COMPLETE")
        write_reports(args, run_dir, summary, started, None)
    except BaseException as error:  # includes Ctrl+C: an interrupted run is never complete
        summary["status"] = "FAILED"
        summary["error"] = f"{type(error).__name__}: {error}"
        write_reports(args, run_dir, summary, started, summary["error"])
        raise
    finally:
        print(f"Output: {run_dir}")
    return run_dir


def reproduce(args, run_dir: Path, summary: dict) -> None:
    previous = json.loads((args.compare_with / "report.json").read_text(encoding="utf-8"))
    identity = compare_identity(summary, previous, with_model="baseline" in args.stages)
    outputs = compare_outputs(run_dir, args.compare_with)
    summary["reproduction"] = {"previous_run": args.compare_with.resolve().name,
                               "identity": identity, **outputs}
    checks = summary["checks"]
    checks["reproduces_inputs_code_and_packages"] = set(identity.values()) == {"identical"}
    checks["reproduces_dataset_manifest"] = outputs["dataset_manifest.csv"] == "identical"
    if "baseline" in args.stages:
        predictions = outputs["predictions.csv"]
        checks["reproduces_predictions"] = isinstance(predictions, dict) and predictions["reproduced"]
    require(checks, "Reproduction")


def write_reports(args, run_dir: Path, summary: dict, started, error: str | None) -> None:
    """report.json is written last and atomically: it is what marks a run as finished."""
    from evaluation import report

    summary.setdefault("environment_lock", {"matches": False, "packages_checked": 0,
                                            "mismatches": {"run": "stopped before the check"}})
    summary["m1_acceptance"] = {"status": "PENDING", "open_items": open_items(summary)}
    write_json(run_dir / "run_info.json", {
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
        "arguments": {k: (v.name if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "error": error, **environment()})
    (run_dir / "REPORT.md").write_text(report.markdown_summary(summary), encoding="utf-8")
    write_json(run_dir / "report.json.tmp", summary)
    os.replace(run_dir / "report.json.tmp", run_dir / "report.json")


def main(argv=None) -> int:
    try:
        run_dir = run(parse_args(argv))
    except M1Error as error:
        print(f"\nM1 STOPPED: {error}", file=sys.stderr)
        return 1
    print((run_dir / "REPORT.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
