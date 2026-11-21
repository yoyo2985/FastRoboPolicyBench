"""Verify frozen optimization evidence before and after host GPU runs.

Checks, without importing torch or diffusers:
  * every frozen selection still matches the recorded source and asset hashes;
  * the selection covers A0 and uses the reserved independent seed range;
  * every run manifest under runs/optimization agrees with its output directory.

Exit status is non-zero when any check fails, so a host session can gate the
next phase on it.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SELECTIONS = ROOT / "reports/optimization/selections"
RUNS = ROOT / "runs/optimization"
WEIGHTS = ROOT / "reports/public_baseline_receipts_20261120.json"
DATASETS = ROOT / "reports/dataset_inventory_20261120.json"
FIRST_INDEPENDENT_SEED = 13_200_000


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def receipts(path):
    return {item["task"]: item for item in load(path)}


def check_selection(path, problems, hash_assets):
    selection = load(path)
    if selection.get("seed_start", 0) < FIRST_INDEPENDENT_SEED:
        problems.append(f"{path.name}: seed range starts before {FIRST_INDEPENDENT_SEED}")
    if not selection.get("reason"):
        problems.append(f"{path.name}: missing selection reason")
    for task, ids in selection.get("candidates", {}).items():
        if "A0" not in ids:
            problems.append(f"{path.name}: {task} lacks the A0 comparator")
    for source, expected in selection.get("evaluation", {}).get("sources", {}).items():
        target = ROOT / source
        if not target.is_file():
            problems.append(f"{path.name}: missing frozen source {source}")
        elif sha256(target) != expected:
            problems.append(f"{path.name}: source changed since freeze: {source}")
    weights, datasets = receipts(WEIGHTS), receipts(DATASETS)
    for task, assets in selection.get("evaluation", {}).get("assets", {}).items():
        for key, inventory, field in (("checkpoint_sha256", weights, "weight"),
                                      ("dataset_sha256", datasets, "path")):
            expected = assets.get(key)
            entry = inventory.get(task)
            if entry is None:
                problems.append(f"{path.name}: no receipt for {task}")
            elif expected != entry["sha256"]:
                problems.append(f"{path.name}: {task} {key} differs from receipt")
            else:
                target = ROOT / entry[field].replace("\\", "/")
                if not target.is_file():
                    problems.append(f"{path.name}: missing local asset {entry[field]}")
                elif hash_assets and sha256(target) != entry["sha256"]:
                    problems.append(f"{path.name}: local asset hash differs from receipt: {entry[field]}")
    return path.name, sorted(selection.get("candidates", {}))


def check_runs(tags, problems):
    counts = {}
    rows = []
    for manifest in sorted(RUNS.glob("*/*.launch.json")):
        if tags and manifest.parent.name not in tags:
            continue
        metadata = load(manifest)
        output = ROOT / metadata["output"]
        status = metadata.get("status")
        counts[status] = counts.get(status, 0) + 1
        summary = output / "summary.json"
        rows.append((manifest.parent.name, manifest.stem, status, manifest.parent.name))
        if status == "VERIFIED" and not summary.is_file():
            problems.append(f"{manifest.parent.name}: VERIFIED without summary.json")
        if status == "VERIFIED" and metadata.get("phase") == "timing":
            for name in ("batch10.json", "model_trace.json"):
                if not (output / name).is_file():
                    problems.append(f"{manifest.parent.name}: VERIFIED timing without {name}")
        if status in ("FAILED", "BLOCKED", "PARTIAL"):
            rows[-1] = (manifest.parent.name, manifest.stem, status, metadata.get("reason") or "")
    return counts, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", action="append", default=[], help="Only inspect these run tags")
    parser.add_argument("--selection", action="append", default=[], help="Only inspect these selection files")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Report PARTIAL/FAILED/BLOCKED runs without failing the check")
    parser.add_argument("--hash-assets", action="store_true",
                        help="Also hash every checkpoint and dataset against its receipt (slow)")
    args = parser.parse_args()

    problems = []
    paths = ([Path(item) for item in args.selection] if args.selection
             else sorted(SELECTIONS.glob("*.json")))
    if not paths:
        print("No frozen selections found; freeze one after the development run.")
    for path in paths:
        name, tasks = check_selection(Path(path), problems, args.hash_assets)
        print(f"selection {name}: tasks={','.join(tasks) or '-'}")

    counts, rows = check_runs(set(args.tag), problems)
    for tag, run, status, note in rows:
        if status != "VERIFIED":
            print(f"run {tag}/{run}: {status} {note}".rstrip())
    summary = ", ".join(f"{status}={count}" for status, count in sorted(counts.items()))
    print("runs: " + (summary or "none"))

    incomplete = {status for status in counts if status in ("PARTIAL", "FAILED", "BLOCKED")}
    if incomplete and not args.allow_incomplete:
        problems.append(f"incomplete runs present: {', '.join(sorted(incomplete))}")

    for problem in problems:
        print(f"ERROR {problem}")
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
