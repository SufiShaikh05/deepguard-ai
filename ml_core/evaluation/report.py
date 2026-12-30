"""Plots and a human-readable summary built from the machine-readable results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_metrics(metrics: dict, output: Path) -> None:
    names = list(metrics)
    x = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(10, 4.5))
    for offset, key in zip((-0.27, 0.0, 0.27), ("accuracy", "roc_auc", "false_positive_rate")):
        axis.bar(x + offset, [metrics[n][key] or 0 for n in names], 0.27, label=key)
    axis.set_xticks(x, names, rotation=20, ha="right")
    axis.set_ylim(0, 1.05)
    axis.set_title("Frozen baseline on internal validation")
    axis.legend(loc="lower left")
    figure.tight_layout()
    figure.savefig(output, dpi=130)
    plt.close(figure)


def plot_margins(predictions: list[dict], output: Path) -> None:
    names = list(dict.fromkeys(p["condition"] for p in predictions))
    figure, axes = plt.subplots(len(names), 1, figsize=(8, 2.2 * len(names)), sharex=True,
                                squeeze=False)
    for axis, name in zip(axes[:, 0], names):
        for label in ("real", "fake"):
            values = [float(p["logit_margin"]) for p in predictions
                      if p["condition"] == name and p["true_label"] == label]
            axis.hist(values, bins=60, alpha=0.6, label=label)
        axis.axvline(0, color="black", linewidth=1)
        axis.set_title(name)
    axes[0, 0].legend()
    axes[-1, 0].set_xlabel("logit margin (fake - real); right of the line is called fake")
    figure.tight_layout()
    figure.savefig(output, dpi=130)
    plt.close(figure)


def plot_shortcuts(table: list[dict], output: Path) -> None:
    rows = sorted((r for r in table if r["split"] == "val"), key=lambda r: r["separability_auc"])
    if not rows:
        return
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.barh([r["feature"] for r in rows], [r["separability_auc"] for r in rows])
    axis.axvline(0.5, color="black", linewidth=1)
    axis.set_xlim(0.4, 1.0)
    axis.set_title("Real vs fake separability by one property (val; 0.5 = none)")
    figure.tight_layout()
    figure.savefig(output, dpi=130)
    plt.close(figure)


def markdown_summary(summary: dict) -> str:
    lines = ["# M1 evaluation summary", "",
             f"Status: **{summary['status']}**", ""]
    if summary.get("final") is False:
        lines += ["> SMOKE RUN on a subset. Do not quote these numbers.", ""]
    failed = [k for k, v in summary.get("checks", {}).items() if not v]
    lines += [f"Integrity checks passed: {len(summary.get('checks', {})) - len(failed)}"
              f"/{len(summary.get('checks', {}))}"]
    lines += [f"- FAILED: {name}" for name in failed]
    if summary.get("error"):
        lines += ["", f"Error: {summary['error']}"]
    if summary.get("skipped_verifications"):
        lines += ["", "## Skipped verification", ""]
        lines += [f"- SKIPPED: {name}" for name in summary["skipped_verifications"]]
    if "m1_acceptance" in summary:
        lines += ["", f"## M1 acceptance: {summary['m1_acceptance']['status']}", ""]
        lines += [f"- {item}" for item in summary["m1_acceptance"]["open_items"]]
    if "preprocessing_parity" in summary:
        parity = summary["preprocessing_parity"]
        per_class = parity["checked_per_class"]
        lines += ["", "## Parity with the application", "",
                  f"- Preprocessing, on a SAMPLE of {parity['images_checked']} of "
                  f"{parity['images_available']} validation images ({per_class['real']} real, "
                  f"{per_class['fake']} fake; paths in report.json)"]
        for key in ("training_dataset", "backend"):
            lines.append(f"  - {key}: {parity[key]['status']}, "
                         f"max difference {parity[key]['max_abs_difference']}")
        if "onnx_parity" in summary:
            onnx = summary["onnx_parity"]
            lines.append(f"- ONNX vs PyTorch on {onnx['images']} images: "
                         f"{onnx['decision_disagreements']} decision disagreements, "
                         f"max logit difference {onnx['max_abs_logit_difference']:.2e}")
        else:
            lines.append("- ONNX vs PyTorch: SKIPPED")
    if "reproduction" in summary:
        lines += ["", "## Reproduction of an earlier run", ""]
        for key, value in summary["reproduction"].items():
            if key == "identity":
                lines += [f"- {name}: {result}" for name, result in value.items()]
            else:
                lines.append(f"- {key}: {value}")
    if "duplicates" in summary:
        d = summary["duplicates"]
        lines += ["", "## Duplicates", "",
                  f"- Exact groups: {d['exact_duplicate_groups']} "
                  f"(cross-split: {d['exact_duplicate_groups_cross_split']})",
                  f"- Near-duplicate candidates: {d['near_candidates']} "
                  f"(cross-split: {d['near_candidates_cross_split']}, "
                  f"of which strong: {d['strong_candidates_cross_split']}). Candidates are not "
                  "confirmed duplicates.",
                  f"- Manual review: {d['review']['reviewed']} reviewed, "
                  f"{d['review']['pending']} pending (duplicate_review.csv)."]
    baseline = summary.get("shortcuts", {}).get("trivial_baseline", {})
    if "all_features" in baseline:
        lines += ["", "## Trivial-rule baseline (no CNN; fit on train, scored on val)", "",
                  "| Features | Accuracy | ROC-AUC |", "|---|---|---|"]
        lines += [f"| {k} | {v['val_accuracy']:.4f} | {v['val_roc_auc']:.4f} |"
                  for k, v in baseline.items() if isinstance(v, dict)]
    if "metrics" in summary:
        lines += ["", "## Frozen baseline, internal validation, threshold = argmax", "",
                  "| Condition | Acc | Bal. acc | FPR | FNR | ROC-AUC | PR-AUC | Oracle bal. acc* |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, m in summary["metrics"].items():
            oracle = m["oracle_threshold_diagnostic_only"]["balanced_accuracy"]
            lines.append(
                f"| {name} | {m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | "
                f"{m['false_positive_rate']:.4f} | {m['false_negative_rate']:.4f} | "
                f"{m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {oracle:.4f} |")
        lines += ["", "*Oracle threshold is chosen on these same images. It only shows how much of a "
                      "drop is threshold shift; it is not an achievable or reportable accuracy."]
    if summary.get("historical_comparison"):
        lines += ["", "## Against previously reported values", "",
                  "| Condition | Metric | Reported | This run | Difference |", "|---|---|---|---|---|"]
        lines += [f"| {r['condition']} | {r['metric']} | {r['reported']:.4f} | {r['measured']:.4f} "
                  f"| {r['difference']:+.4f} |" for r in summary["historical_comparison"]]
    lines += ["", "The internal test split was not given to the model or to the shortcut audit.",
              "Earlier test-set results (internal and FaceForensics++) were already inspected: "
              "treat them as descriptive history, not as inputs to design decisions.", ""]
    return "\n".join(lines)
