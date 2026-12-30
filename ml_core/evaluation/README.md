# M1 evaluation harness

Read-only, reproducible evaluation of the frozen baseline. It never trains, never writes to the
dataset or model files, and never gives internal **test** images to a model.

## Environment

`requirements-eval.lock.txt` pins every package, direct and transitive, with file hashes.
`requirements-eval.txt` lists the direct pins it was built from.

| Tested | Result |
|---|---|
| Linux, Python 3.11, 3.12, 3.13: clean install from the lock, harness tests | passed |
| Windows, Python 3.11, 3.12, 3.13: every locked package has an installable wheel | resolved only, not installed or run |

## Setup (PowerShell, from the repository root)

    py -0p                              # lists installed Python versions; use 3.11, 3.12 or 3.13
    py -3.13 -m venv ml_core\.venv       # must be a new, empty environment
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
    .\ml_core\.venv\Scripts\Activate.ps1
    python -m pip install --require-hashes -r ml_core\requirements-eval.lock.txt
    cd ml_core

## Run

    # 1. Tests on synthetic data (no downloads)
    python -m pytest tests\test_m1_harness.py -q

    # 2. Smoke run: model and ONNX on 16 validation pairs (status PARTIAL)
    python -m evaluation.run_m1 --metadata <metadata.csv> --split-manifest <identity_safe_split.json> `
        --stages manifest baseline --smoke-pairs 16

    # 3. Full run (status COMPUTATIONAL_COMPLETE)
    python -m evaluation.run_m1 --metadata <metadata.csv> --split-manifest <identity_safe_split.json>

    # 4. Reproduce it
    python -m evaluation.run_m1 --metadata <metadata.csv> --split-manifest <identity_safe_split.json> `
        --compare-with evaluation_runs\<first run>

    # 5. After filling in the review file (keep your copy outside the run folder)
    python -m evaluation.review --run-dir evaluation_runs\<first run> `
        --reproduction-run evaluation_runs\<second run> --review <filled duplicate_review.csv>

Defaults: `data\processed`, `checkpoints\best_model.pth`, `..\backend\app\ml_assets\model.onnx`,
`configs\config.yaml`, output in `evaluation_runs\m1_<UTC time>` (ignored by Git, never overwritten).
The model stage prints its own time estimate.

## Outputs

| File | Content |
|---|---|
| `REPORT.md`, `report.json` | Status, integrity checks, hashes, all summaries |
| `run_info.json` | Times, versions, Git commit, arguments |
| `dataset_manifest.csv` | One row per image with SHA-256 |
| `duplicates_exact.json`, `duplicates_near_candidates.csv` | Duplicate audit |
| `duplicate_review.csv`, `duplicates_review_NNN.png` | Manual review form and pictures, all cross-split candidates |
| `shortcut_features.csv`, `shortcut_comparison.csv`, `shortcut_summary.json` | Shortcut audit |
| `predictions.csv`, `metrics.json`, `threshold_sweep.json` | Baseline on validation |
| `plot_*.png` | Plots |

## Run status and M1 acceptance

These are separate. A run never accepts M1 by itself.

| Run status | Meaning |
|---|---|
| `FAILED` | A check failed; exit code 1; `report.json` names it. Do not edit expected hashes to get past one. |
| `PARTIAL` | A stage or a verification was skipped (including `--skip-onnx`), or it was a smoke run |
| `COMPUTATIONAL_COMPLETE` | All four stages ran, ONNX and preprocessing parity were verified, all checks passed |

`evaluation.review` writes `acceptance.json` in the first run folder, with confirmed duplicates and
uncertain candidates listed separately.

| Acceptance status | Meaning |
|---|---|
| `PENDING` | Something is still open; the open items are listed |
| `ACCEPTED_NO_DUPLICATE_FINDINGS` | Audit complete; every candidate judged `not_duplicate` |
| `REVIEW_COMPLETE_WITH_LEAKAGE` | Audit complete, **dataset not clean**: at least one confirmed cross-split duplicate |
| `REVIEW_COMPLETE_WITH_UNCERTAINTIES` | Audit complete, no confirmed duplicate, some candidates unresolved |

Leakage takes precedence over uncertainty. No status proves the split is free of leakage: the search
covers perceptual-hash candidates only. Byte-identical candidates can only be confirmed.

To leave `PENDING`, all of these must hold:

1. Both runs are `COMPUTATIONAL_COMPLETE`, which includes zero PyTorch/ONNX decision disagreements
   and a maximum logit difference of at most `onnx_max_logit_difference` (0.0001).
2. Installed packages matched the lock in both runs.
3. Every cross-split candidate has a decision: `confirmed_duplicate`, `not_duplicate` or `uncertain`.
4. The second run has identical metadata, split manifest, dataset manifest, M1 config, ML config,
   checkpoint, ONNX, source code, Python and package versions, and reproduces the predictions
   (same decisions, logit margins within 0.001).

Also check yourself that the tests passed on your machine. If you edit the review in Excel, save it
as "CSV UTF-8" and do not change the other columns. Do not change code or configs between the two runs.

If ONNX parity fails, the run is `FAILED`. The measured difference is in `report.json`. Investigate
it; do not raise the tolerance to get a pass.

## Reading the results

- The decision rule is the application's: fake if `logit_fake > logit_real`. No threshold is tuned.
- AUC measures ranking. Accuracy, FPR and FNR also depend on the threshold.
- "Oracle" balanced accuracy picks its threshold on the images it scores. It is a diagnostic only.
- The trivial-rule baseline is fitted on train and scored on validation. A high score means the
  dataset has an easy shortcut; it does not prove the CNN uses it.
- Preprocessing parity is checked on a deterministic sample (16 real, 16 fake validation images by
  default), not on every image. ONNX parity runs on every validation image.

## Test split

Test images are hashed and searched for duplicates, and listed in the manifest and review files.
They are not given to the model or to the shortcut audit. Earlier test-set results (internal and
FaceForensics++) were already inspected: treat them as descriptive history only.

## Limitations

- Per-image hashes are first recorded by this harness. They cannot prove that the local files are
  byte-identical to those used in the original training run.
- Near-duplicate search misses flipped, cropped or rotated copies and cannot match people.
- Degradations are applied in memory to the native-resolution image, using the functions from
  `experiments/severity_sweep.py`. Results can differ slightly between Pillow versions.
- Validation was already used for checkpoint selection, so validation scores are optimistic.
