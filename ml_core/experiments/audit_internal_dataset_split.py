import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METADATA = Path.home() / "Downloads" / "metadata.csv"
DATA = ROOT / "ml_core" / "data" / "processed"
OUTPUT = ROOT / "docs" / "audits" / "internal_dataset_split_audit.json"

SPLITS = ("train", "val", "test")
EXPECTED_PAIRS = {"train": 3746, "val": 803, "test": 803}
EXPECTED_COMPONENTS = {"train": 3588, "val": 770, "test": 768}

class UnionFind:
    def __init__(self):
        self.parent = {}
        self.rank = {}

    def add(self, x):
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        self.add(a)
        self.add(b)
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

def main():
    if not METADATA.is_file():
        raise FileNotFoundError(f"Metadata not found: {METADATA}")

    with METADATA.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames

    ids = [r["id"] for r in rows]
    fake_names = [Path(r["fake_file"]).name for r in rows]
    real_names = [Path(r["real_file"]).name for r in rows]

    pair_splits = {}
    missing_pairs, ambiguous_pairs = [], []
    partial_pairs = []

    for r in rows:
        fake = Path(r["fake_file"]).name
        real = Path(r["real_file"]).name
        complete, partial = [], []

        for split in SPLITS:
            fp = DATA / split / "fake" / fake
            rp = DATA / split / "real" / real

            if fp.is_file() and rp.is_file():
                complete.append(split)
            elif fp.is_file() or rp.is_file():
                partial.append(split)

        if len(complete) == 1 and not partial:
            pair_splits[r["id"]] = complete[0]
        elif len(complete) == 0:
            missing_pairs.append(r["id"])
        else:
            ambiguous_pairs.append(r["id"])

        if partial:
            partial_pairs.append(r["id"])

    pair_counts = Counter(pair_splits.values())

    uf = UnionFind()
    invalid_identity_rows = []

    for r in rows:
        source = r["source_identity"].strip()
        target = r["target_face"].strip()

        if not source or not target:
            invalid_identity_rows.append(r["id"])
            continue

        uf.union(source, target)

    component_splits = defaultdict(set)

    for r in rows:
        source = r["source_identity"].strip()
        target = r["target_face"].strip()

        if source and target and r["id"] in pair_splits:
            component_splits[uf.find(source)].add(pair_splits[r["id"]])

    cross_split = {
        str(root): sorted(splits)
        for root, splits in component_splits.items()
        if len(splits) > 1
    }

    component_counts = Counter()
    for splits in component_splits.values():
        if len(splits) == 1:
            component_counts[next(iter(splits))] += 1

    total_components = len({uf.find(x) for x in uf.parent})

    checks = {
        "metadata_rows_5352": len(rows) == 5352,
        "unique_record_ids": len(set(ids)) == len(rows),
        "unique_fake_filenames": len(set(fake_names)) == len(rows),
        "unique_real_filenames": len(set(real_names)) == len(rows),
        "all_pairs_mapped_exactly_once": len(pair_splits) == len(rows),
        "no_missing_or_incomplete_pairs": not missing_pairs and not partial_pairs,
        "no_ambiguous_pairs": not ambiguous_pairs,
        "expected_pair_counts": dict(pair_counts) == EXPECTED_PAIRS,
        "no_cross_split_identity_components": not cross_split,
        "no_missing_identity_values": not invalid_identity_rows,
        "expected_total_components": total_components == 5126,
        "expected_component_counts": dict(component_counts) == EXPECTED_COMPONENTS,
    }

    report = {
        "audit": "DeepGuard AI internal dataset split audit",
        "audit_type": "independent reconstruction from processed folders",
        "metadata_file": METADATA.name,
        "metadata_sha256": hashlib.sha256(METADATA.read_bytes()).hexdigest(),
        "metadata_rows": len(rows),
        "metadata_columns": columns,
        "methods": dict(Counter(r["method"] for r in rows)),
        "fake_labels": dict(Counter(r["label_fake"] for r in rows)),
        "real_labels": dict(Counter(r["label_real"] for r in rows)),
        "processed_data": {
            "mapped_pairs": len(pair_splits),
            "missing_pairs": len(missing_pairs),
            "partial_pairs": len(partial_pairs),
            "ambiguous_pairs": len(ambiguous_pairs),
            "pairs_per_split": {
                s: pair_counts[s] for s in SPLITS
            },
        },
        "identity_graph": {
            "identity_nodes": len(uf.parent),
            "connected_components": total_components,
            "components_per_split": {
                s: component_counts[s] for s in SPLITS
            },
            "cross_split_components": cross_split,
            "invalid_identity_rows": invalid_identity_rows,
        },
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "limitations": [
            "Identity connectivity uses source_identity and target_face as graph nodes.",
            "Split membership is reconstructed from the existing processed folders.",
            "The original split manifest was not recovered for direct byte-for-byte comparison.",
            "This audit does not establish generalization to other datasets or manipulation methods."
        ],
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Audit checks:", sum(checks.values()), "/", len(checks))
    for name, passed in checks.items():
        print(("PASS" if passed else "FAIL"), "-", name)

    print("\nOverall:", "PASS" if report["all_checks_passed"] else "FAIL")
    print("Report:", OUTPUT)
    print("Metadata SHA256:", report["metadata_sha256"])

    if not report["all_checks_passed"]:
        raise SystemExit("Audit failed. Review the report before proceeding.")

if __name__ == "__main__":
    main()
