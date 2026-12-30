import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from evaluation import baseline, environment, metrics, reproducibility, review, run_m1
from evaluation.common import M1Error, read_csv, sha256_file, write_csv
from evaluation.file_manifest import build_file_manifest, verify_inputs
from tests.m1_fixtures import build_dataset

M1_CONFIG = Path(run_m1.__file__).with_name("m1_config.json")


@pytest.fixture()
def world(tmp_path):
    return build_dataset(tmp_path)


def inputs_of(world):
    return verify_inputs(world["metadata"], world["manifest"], world["expected"])


def tiny_model_files(tmp_path):
    """A small random-weight model in the real architecture, so no download is needed."""
    config = yaml.safe_load((run_m1.ML_CORE / "configs" / "config.yaml").read_text())
    config["model"].update(spatial_backbone="resnet10t", spatial_pretrained=False)
    config["data"]["image_size"] = 64
    config_path = tmp_path / "ml.yaml"
    config_path.write_text(yaml.safe_dump(config))
    torch.manual_seed(0)
    model = baseline.DualStreamNet.from_config(config)
    checkpoint = tmp_path / "ckpt" / "model.pth"
    checkpoint.parent.mkdir()
    torch.save(model.state_dict(), checkpoint)
    return config_path, checkpoint


def cli(world, tmp_path, name, *extra):
    ml_config, checkpoint = tiny_model_files_cached(tmp_path)
    config = json.loads(M1_CONFIG.read_text())
    config["expected"] = {**world["expected"], "checkpoint_sha256": sha256_file(checkpoint)}
    config["bootstrap_resamples"] = config["metric_bootstrap_resamples"] = 50
    m1 = tmp_path / "m1.json"
    m1.write_text(json.dumps(config))
    return ["--metadata", str(world["metadata"]), "--split-manifest", str(world["manifest"]),
            "--data-dir", str(world["data"]), "--checkpoint", str(checkpoint),
            "--ml-config", str(ml_config), "--m1-config", str(m1), "--skip-onnx",
            "--output-root", str(tmp_path / "runs"), "--run-name", name, *extra]


def tiny_model_files_cached(tmp_path):
    if not (tmp_path / "ml.yaml").exists():
        tiny_model_files(tmp_path)
    return tmp_path / "ml.yaml", tmp_path / "ckpt" / "model.pth"


def test_inputs_and_manifest_pass(world):
    result = inputs_of(world)
    assert all(result["checks"].values()), result["checks"]
    records, checks, _ = build_file_manifest(world["data"], result["pairs"])
    assert all(checks.values()) and len(records) == 36
    assert [r["relative_path"] for r in records] == sorted(r["relative_path"] for r in records)


def test_wrong_manifest_hash_fails(world):
    world["expected"]["split_manifest_sha256"] = "0" * 64
    assert not inputs_of(world)["checks"]["split_manifest_sha256_matches"]


def test_component_leak_is_detected(world):
    manifest = json.loads(world["manifest"].read_text())
    moved = manifest["splits"]["val"]["pairs"].pop(1)  # shares a source with val pair 0
    manifest["splits"]["train"]["pairs"].append(moved)
    world["manifest"].write_text(json.dumps(manifest))
    assert not inputs_of(world)["checks"]["no_component_crosses_splits"]


@pytest.mark.parametrize("damage, failed", [
    ("missing", "no_missing_images"), ("extra", "no_unexpected_files"),
    ("corrupt", "all_images_decode")])
def test_damaged_dataset_is_detected(world, damage, failed):
    pairs = inputs_of(world)["pairs"]
    target = sorted((world["data"] / "val" / "real").iterdir())[0]
    if damage == "missing":
        target.unlink()
    elif damage == "extra":
        (target.parent / "stray.jpg").write_bytes(target.read_bytes())
    else:
        target.write_bytes(target.read_bytes()[:200])
    _, checks, _ = build_file_manifest(world["data"], pairs)
    assert not checks[failed]


def test_metrics_known_values():
    labels = np.array([0, 0, 1, 1])
    margin = np.array([-2.0, 1.0, 0.5, 3.0])
    result = metrics.evaluate_scores(labels, margin)
    assert result["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 0, "tp": 2}
    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["false_positive_rate"] == 0.5
    assert metrics.decide(np.array([0.0]))[0] == 0  # argmax tie resolves to "real"
    shifted = metrics.evaluate_scores(labels, np.array([1.0, 2.0, 3.0, 4.0]))
    assert shifted["accuracy"] == 0.5 and shifted["roc_auc"] == 1.0
    assert shifted["oracle_threshold_diagnostic_only"]["balanced_accuracy"] == 1.0


def test_model_refuses_non_validation_images():
    with pytest.raises(M1Error):
        baseline.predict(None, Path("."), [{"split": "test"}], {"type": "none"}, 64, 1, None)


def test_full_run_is_read_only_and_reproducible(world, tmp_path):
    before = {p: sha256_file(p) for p in world["data"].rglob("*.jpg")}
    first = run_m1.run(run_m1.parse_args(cli(world, tmp_path, "a")))
    second = run_m1.run(run_m1.parse_args(cli(world, tmp_path, "b", "--compare-with", str(first))))
    assert before == {p: sha256_file(p) for p in world["data"].rglob("*.jpg")}
    report = json.loads((second / "report.json").read_text())
    assert report["status"] == "PARTIAL" and all(report["checks"].values())  # ONNX skipped
    assert report["skipped_verifications"] == ["onnx_parity"]
    assert "SKIPPED: onnx_parity" in (second / "REPORT.md").read_text()
    assert report["m1_acceptance"]["status"] == "PENDING"
    assert report["reproduction"]["dataset_manifest.csv"] == "identical"
    assert report["reproduction"]["predictions.csv"]["reproduced"]
    predictions = read_csv(second / "predictions.csv")
    assert len(predictions) == 12 * 5
    assert all(p["relative_path"].startswith("val/") for p in predictions)
    for name in ("dataset_manifest.csv", "duplicates_exact.json", "duplicates_near_candidates.csv", "duplicate_review.csv",
                 "shortcut_comparison.csv", "metrics.json", "REPORT.md", "run_info.json",
                 "plot_metrics.png", "plot_margins.png", "plot_shortcuts.png"):
        assert (second / name).is_file(), name


def test_existing_run_is_never_overwritten(world, tmp_path):
    args = cli(world, tmp_path, "same", "--stages", "manifest")
    run_m1.run(run_m1.parse_args(args))
    with pytest.raises(M1Error):
        run_m1.run(run_m1.parse_args(args))


def test_exact_duplicate_across_splits_is_reported(world, tmp_path):
    source = sorted((world["data"] / "train" / "real").iterdir())[0]
    target = sorted((world["data"] / "val" / "real").iterdir())[0]
    target.write_bytes(source.read_bytes())
    run = run_m1.run(run_m1.parse_args(
        cli(world, tmp_path, "dup", "--stages", "manifest", "duplicates")))
    report = json.loads((run / "report.json").read_text())
    assert report["duplicates"]["exact_duplicate_groups_cross_split"] == 1
    assert report["duplicates"]["strong_candidates_cross_split"] >= 1
    assert report["status"] == "PARTIAL"


def with_onnx(world, tmp_path, name, *extra, swap=False):
    """CLI arguments for a run that exports and verifies an ONNX copy of the tiny model."""
    from export.export_onnx import export_to_onnx

    args = cli(world, tmp_path, name, *extra)
    ml_config, checkpoint = tiny_model_files_cached(tmp_path)
    onnx_path = tmp_path / "onnx" / f"swap_{swap}.onnx"
    if not onnx_path.exists():
        model = baseline.load_model(checkpoint, yaml.safe_load(ml_config.read_text()),
                                    torch.device("cpu"))
        if swap:  # a deployed model that disagrees with the checkpoint
            last = model.fusion.classifier[-1]
            with torch.no_grad():
                last.weight.copy_(last.weight.flip(0))
                last.bias.copy_(last.bias.flip(0))
        onnx_path.parent.mkdir(exist_ok=True)
        export_to_onnx(model, onnx_path, 64)
    m1_path = Path(args[args.index("--m1-config") + 1])
    config = json.loads(m1_path.read_text())
    config["expected"]["onnx_sha256"] = sha256_file(onnx_path)
    m1_path.write_text(json.dumps(config))
    args.remove("--skip-onnx")
    return args + ["--onnx", str(onnx_path)]


def load_report(run):
    return json.loads((run / "report.json").read_text())


def test_onnx_disagreement_fails_the_run(world, tmp_path):
    args = with_onnx(world, tmp_path, "bad", "--stages", "manifest", "baseline", swap=True)
    with pytest.raises(M1Error, match="onnx_parity"):
        run_m1.run(run_m1.parse_args(args))


def fill(template, target, decision, rows=None):
    data = read_csv(template)
    for row in data[:rows]:
        row["decision"], row["reviewer_note"] = decision, "checked by eye"
    write_csv(target, data, list(data[0]))
    return target


def plant_candidate(world, identical):
    """Copy a train image into val: byte-for-byte, or re-encoded so only the look matches."""
    source = sorted((world["data"] / "train" / "real").iterdir())[0]
    target = sorted((world["data"] / "val" / "real").iterdir())[0]
    if identical:
        target.write_bytes(source.read_bytes())
    else:
        with Image.open(source) as image:
            image.save(target, quality=90)


def two_runs(world, tmp_path, monkeypatch):
    monkeypatch.setattr(run_m1, "check_lock", lambda _: {"matches": True})
    first = run_m1.run(run_m1.parse_args(with_onnx(world, tmp_path, "a")))
    second = run_m1.run(run_m1.parse_args(
        with_onnx(world, tmp_path, "b", "--compare-with", str(first))))
    return first, second


@pytest.mark.parametrize("decision, status", [
    ("not_duplicate", "ACCEPTED_NO_DUPLICATE_FINDINGS"),
    ("confirmed_duplicate", "REVIEW_COMPLETE_WITH_LEAKAGE"),
    ("uncertain", "REVIEW_COMPLETE_WITH_UNCERTAINTIES")])
def test_review_outcomes(world, tmp_path, monkeypatch, decision, status):
    plant_candidate(world, identical=False)
    first, second = two_runs(world, tmp_path, monkeypatch)
    report = load_report(first)
    assert report["status"] == "COMPUTATIONAL_COMPLETE" and not report["skipped_verifications"]
    assert report["preprocessing_parity"]["backend"]["status"] == "identical"
    assert report["m1_acceptance"]["status"] == "PENDING"
    assert set(load_report(second)["reproduction"]["identity"].values()) == {"identical"}
    assert review.assess(first, None, second)["status"] == "PENDING"

    filled = fill(first / "duplicate_review.csv", tmp_path / "filled.csv", decision)
    result = review.assess(first, filled, second)
    assert result["status"] == status and not result["open_items"]
    assert bool(result["confirmed_duplicates"]) == (decision == "confirmed_duplicate")
    assert bool(result["uncertain_candidates"]) == (decision == "uncertain")
    assert review.assess(first, filled, None)["status"] == "PENDING"
    assert review.assess(first, filled, first)["status"] == "PENDING"
    with pytest.raises(M1Error):
        review.assess(first, fill(first / "duplicate_review.csv", tmp_path / "x.csv", "maybe"), second)

    # A second report that drifted in any identity item blocks acceptance.
    original = (second / "report.json").read_text()
    for name in ("checkpoint_sha256", "ml_config_sha256", "onnx_sha256", "m1_config_sha256"):
        changed = json.loads(original)
        changed["hashes"][name] = "0" * 64
        (second / "report.json").write_text(json.dumps(changed))
        assert review.assess(first, filled, second)["status"] == "PENDING", name
    for name, value in (("code_sha256", "0"), ("package_versions", {"torch": "0"})):
        (second / "report.json").write_text(json.dumps({**json.loads(original), name: value}))
        assert review.assess(first, filled, second)["status"] == "PENDING", name


def test_byte_identical_copy_cannot_be_dismissed(world, tmp_path, monkeypatch):
    plant_candidate(world, identical=True)
    first, second = two_runs(world, tmp_path, monkeypatch)
    for decision in ("not_duplicate", "uncertain"):
        with pytest.raises(M1Error, match="byte-identical"):
            review.assess(first, fill(first / "duplicate_review.csv", tmp_path / "f.csv", decision),
                          second)
    template = first / "duplicate_review.csv"
    template.write_text(template.read_text().splitlines()[0] + "\n")  # rows dropped
    with pytest.raises(M1Error, match="no longer lists"):
        review.assess(first, None, second)


@pytest.mark.parametrize("name", ["code_sha256", "package_versions", "m1_config_sha256"])
def test_identity_mismatch_fails_reproduction(world, tmp_path, name):
    first = run_m1.run(run_m1.parse_args(cli(world, tmp_path, "a", "--stages", "manifest")))
    report = load_report(first)
    (report["hashes"] if name in report["hashes"] else report)[name] = "changed"
    (first / "report.json").write_text(json.dumps(report))
    with pytest.raises(M1Error, match="reproduces_inputs_code_and_packages"):
        run_m1.run(run_m1.parse_args(
            cli(world, tmp_path, "b", "--stages", "manifest", "--compare-with", str(first))))
    assert load_report(tmp_path / "runs" / "b")["status"] == "FAILED"


@pytest.mark.parametrize("target", ["check_lock", "reproduce", "environment"])
def test_late_error_never_leaves_a_complete_status(world, tmp_path, monkeypatch, target):
    first = run_m1.run(run_m1.parse_args(with_onnx(world, tmp_path, "a")))
    real = getattr(run_m1, target)
    calls = []

    def explode(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:  # fail once, so the failure report can still be written
            raise KeyboardInterrupt if target == "check_lock" else OSError("late failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(run_m1, target, explode)
    with pytest.raises((OSError, KeyboardInterrupt)):
        run_m1.run(run_m1.parse_args(
            with_onnx(world, tmp_path, "late", "--compare-with", str(first))))
    assert load_report(tmp_path / "runs" / "late")["status"] == "FAILED"
    assert "COMPUTATIONAL_COMPLETE**" not in (tmp_path / "runs" / "late" / "REPORT.md").read_text()


def test_failure_while_saving_the_report_leaves_no_complete_status(world, tmp_path, monkeypatch):
    def broken(*_):
        raise OSError("disk full")

    monkeypatch.setattr(run_m1.os, "replace", broken)
    with pytest.raises(OSError):
        run_m1.run(run_m1.parse_args(with_onnx(world, tmp_path, "full")))
    assert not (tmp_path / "runs" / "full" / "report.json").exists()


def test_defaults_point_at_real_files_and_the_strict_tolerance():
    args = run_m1.parse_args(["--metadata", "m", "--split-manifest", "s"])
    assert args.ml_config.is_file() and args.m1_config.is_file()
    assert json.loads(args.m1_config.read_text())["onnx_max_logit_difference"] == 0.0001


def test_code_fingerprint_ignores_line_endings_only(tmp_path):
    for pattern in reproducibility.CODE_PATTERNS:
        path = tmp_path / pattern.replace("*", "x")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"a = 1\nb = 2\n")
    before = reproducibility.code_fingerprint(tmp_path)
    changed = tmp_path / "ml_core" / "utils" / "x.py"
    changed.write_bytes(b"a = 1\r\nb = 2\r\n")
    assert reproducibility.code_fingerprint(tmp_path) == before
    changed.write_bytes(b"a = 1\nb = 3\n")
    assert reproducibility.code_fingerprint(tmp_path) != before


def test_smoke_run_is_partial(world, tmp_path):
    run = run_m1.run(run_m1.parse_args(with_onnx(world, tmp_path, "smoke", "--smoke-pairs", "2")))
    assert load_report(run)["status"] == "PARTIAL"


def test_shortcut_audit_never_touches_test(world, tmp_path):
    run = run_m1.run(run_m1.parse_args(
        cli(world, tmp_path, "s", "--stages", "manifest", "shortcuts")))
    for name in ("shortcut_features.csv", "shortcut_comparison.csv"):
        assert {r["split"] for r in read_csv(run / name)} == {"train", "val"}


def test_parity_sample_covers_both_classes_deterministically():
    records = [{"label": label, "relative_path": f"val/{label}/{i:03d}.jpg"}
               for label in ("real", "fake") for i in range(50)]
    sample = baseline.select_parity_records(records, 5)
    assert sample == baseline.select_parity_records(records[::-1], 5)
    assert [r["label"] for r in sample] == ["real"] * 5 + ["fake"] * 5


def test_preprocessing_difference_is_measured(world, tmp_path, monkeypatch):
    original = baseline.preprocess
    monkeypatch.setattr(baseline, "preprocess",
                        lambda *a: tuple(x + 0.5 for x in original(*a)))
    records, _, _ = build_file_manifest(world["data"], inputs_of(world)["pairs"])
    val = [r for r in records if r["split"] == "val"]
    result = baseline.check_preprocessing_parity(world["data"], val, 2, 64, run_m1.REPO_ROOT)
    assert result["images_checked"] == 4 and result["training_dataset"]["status"] == "different"
    assert result["training_dataset"]["max_abs_difference"] == pytest.approx(0.5, abs=1e-5)


def test_lock_check_detects_wrong_and_matching_versions(tmp_path):
    lock = tmp_path / "lock.txt"
    lock.write_text(f"numpy=={np.__version__} \\\n    --hash=sha256:00\n"
                    "nothing==1.0 ; sys_platform == 'no-such-os'\n")
    assert environment.check_lock(lock)["matches"]
    lock.write_text("numpy==0.0.1\n")
    assert not environment.check_lock(lock)["matches"]


def test_bad_or_changed_reference_run_fails(world, tmp_path):
    with pytest.raises(M1Error):
        run_m1.run(run_m1.parse_args(cli(world, tmp_path, "x", "--stages", "manifest",
                                         "--compare-with", str(tmp_path / "nowhere"))))
    first = run_m1.run(run_m1.parse_args(cli(world, tmp_path, "a", "--stages", "manifest")))
    (first / "dataset_manifest.csv").write_text("changed\n")
    with pytest.raises(M1Error):
        run_m1.run(run_m1.parse_args(cli(world, tmp_path, "b", "--stages", "manifest",
                                         "--compare-with", str(first))))
    assert json.loads((tmp_path / "runs" / "b" / "report.json").read_text())["status"] == "FAILED"


def test_wrong_checkpoint_stops_the_run(world, tmp_path):
    args = cli(world, tmp_path, "bad", "--stages", "manifest", "baseline")
    (tmp_path / "ckpt" / "model.pth").write_bytes(b"not the frozen checkpoint")
    with pytest.raises(M1Error):
        run_m1.run(run_m1.parse_args(args))
    assert json.loads((tmp_path / "runs" / "bad" / "report.json").read_text())["status"] == "FAILED"
