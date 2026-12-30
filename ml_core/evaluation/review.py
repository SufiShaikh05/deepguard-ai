"""Record the manual duplicate review and decide M1 acceptance.

    python -m evaluation.review --run-dir <first run> --reproduction-run <second run> \
        --review <filled duplicate_review.csv>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ML_CORE = Path(__file__).resolve().parents[1]
if str(ML_CORE) not in sys.path:
    sys.path.insert(0, str(ML_CORE))

from evaluation.common import M1Error, read_csv, sha256_file, write_json  # noqa: E402
from evaluation.duplicates import ids_digest  # noqa: E402
from evaluation.reproducibility import compare_identity, compare_outputs  # noqa: E402

DECISIONS = ("confirmed_duplicate", "not_duplicate", "uncertain")
FIXED_COLUMNS = ("byte_identical", "path_a", "sha256_a", "path_b", "sha256_b")


def read_decisions(template: Path, filled: Path) -> dict:
    expected = {r["candidate_id"]: r for r in read_csv(template)}
    rows = read_csv(filled)
    ids = [r.get("candidate_id", "") for r in rows]
    if len(ids) != len(set(ids)):
        raise M1Error("The review file lists a candidate twice.")
    if set(ids) - set(expected):
        raise M1Error("The review file contains candidates that are not in this run.")
    counts, confirmed, uncertain = Counter(), [], []
    for row in rows:
        source = expected[row["candidate_id"]]
        if any(row.get(column) != source[column] for column in FIXED_COLUMNS):
            raise M1Error(f"{row['candidate_id']}: paths or hashes were edited.")
        decision = (row.get("decision") or "").strip().lower()
        if source["byte_identical"] == "1" and decision in ("not_duplicate", "uncertain"):
            raise M1Error(f"{row['candidate_id']}: the two files are byte-identical; "
                          "the only valid decision is confirmed_duplicate.")
        if not decision:
            continue
        if decision not in DECISIONS:
            raise M1Error(f"{row['candidate_id']}: decision must be one of {', '.join(DECISIONS)}")
        counts[decision] += 1
        note = {"candidate_id": row["candidate_id"], "path_a": row["path_a"],
                "path_b": row["path_b"], "note": row.get("reviewer_note", "")}
        if decision == "confirmed_duplicate":
            confirmed.append(note)
        elif decision == "uncertain":
            uncertain.append(note)
    reviewed = sum(counts.values())
    return {"cross_split_candidates": len(expected), "reviewed": reviewed,
            "pending": len(expected) - reviewed,
            "decisions": {d: counts[d] for d in DECISIONS},
            "confirmed": confirmed, "uncertain": uncertain}


def _report(run_dir: Path) -> dict:
    path = run_dir / "report.json"
    if not path.is_file():
        raise M1Error(f"Not a run folder: {run_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def assess(run_dir: Path, review_file: Path | None, reproduction_run: Path | None) -> dict:
    run_dir = Path(run_dir).resolve()
    report = _report(run_dir)
    template = run_dir / "duplicate_review.csv"
    if not template.is_file():
        raise M1Error("This run has no duplicate_review.csv (duplicate stage not run).")
    review = read_decisions(template, review_file or template)
    expected_ids = report.get("duplicates", {}).get("review", {}).get("candidate_ids_sha256")
    if ids_digest(r["candidate_id"] for r in read_csv(template)) != expected_ids:
        raise M1Error("duplicate_review.csv in the run folder no longer lists the run's candidates.")
    open_items = []
    if report["status"] != "COMPUTATIONAL_COMPLETE":
        open_items.append(f"run status is {report['status']}")
    if not report["environment_lock"]["matches"]:
        open_items.append("run did not use the locked environment")
    if review["pending"]:
        open_items.append(f"manual review pending for {review['pending']} candidates")
    if reproduction_run is None:
        open_items.append("no reproduction run supplied")
    else:
        second = _report(Path(reproduction_run))
        reproduced = (
            Path(reproduction_run).resolve() != run_dir
            and second["status"] == "COMPUTATIONAL_COMPLETE"
            and second["environment_lock"]["matches"]
            and second.get("reproduction", {}).get("previous_run") == run_dir.name)
        if not reproduced:
            open_items.append("the second run is not a completed reproduction of this one")
        else:  # compare again here instead of trusting the second report's own verdict
            identity = compare_identity(second, report, with_model=True)
            differences = sorted(k for k, v in identity.items() if v != "identical")
            outputs = compare_outputs(Path(reproduction_run), run_dir)
            if differences:
                open_items.append(f"runs differ in: {', '.join(differences)}")
            if outputs["dataset_manifest.csv"] != "identical":
                open_items.append("dataset manifests differ")
            predictions = outputs["predictions.csv"]
            if not (isinstance(predictions, dict) and predictions["reproduced"]):
                open_items.append("predictions were not reproduced")
    if open_items:
        status = "PENDING"
    elif review["confirmed"]:
        status = "REVIEW_COMPLETE_WITH_LEAKAGE"
    elif review["uncertain"]:
        status = "REVIEW_COMPLETE_WITH_UNCERTAINTIES"
    else:
        status = "ACCEPTED_NO_DUPLICATE_FINDINGS"
    result = {"status": status, "open_items": open_items,
              "confirmed_duplicates": review["confirmed"],
              "uncertain_candidates": review["uncertain"],
              "duplicate_review": {k: review[k] for k in
                                   ("cross_split_candidates", "reviewed", "pending", "decisions")},
              "run": run_dir.name, "report_sha256": sha256_file(run_dir / "report.json"),
              "review_file_sha256": sha256_file(review_file or template),
              "scope": "cross-split near-duplicate candidates only; see the README limitations",
              "not_checked_here": "that the unit tests passed on this machine"}
    write_json(run_dir / "acceptance.json", result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Record duplicate review and M1 acceptance.")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--review", type=Path, help="filled copy of duplicate_review.csv")
    parser.add_argument("--reproduction-run", type=Path)
    args = parser.parse_args(argv)
    try:
        result = assess(args.run_dir, args.review, args.reproduction_run)
    except (M1Error, UnicodeDecodeError) as error:  # save spreadsheets as "CSV UTF-8"
        print(f"REVIEW STOPPED: {error}", file=sys.stderr)
        return 1
    review = result["duplicate_review"]
    print(f"M1 acceptance: {result['status']}")
    print(f"Reviewed {review['reviewed']}, pending {review['pending']}: {review['decisions']}")
    for item in result["open_items"]:
        print(f"  open: {item}")
    confirmed, uncertain = result["confirmed_duplicates"], result["uncertain_candidates"]
    print(f"Confirmed duplicates: {len(confirmed)}. Uncertain: {len(uncertain)}.")
    if confirmed:
        print("WARNING: confirmed cross-split duplicates are leakage. The dataset is NOT clean.")
    elif uncertain:
        print("Unresolved candidates remain. The dataset has not been shown to be clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
