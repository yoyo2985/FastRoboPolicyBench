"""Inventory the handoff data and report runtime prerequisites without loading models."""

import argparse
import ast
import hashlib
import json
import platform
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

PROJECT = Path(__file__).resolve().parents[1]
LOCAL = PROJECT / "local" / "archives"
TASKS = ("pusht", "blockpush", "lift", "can", "square", "tool_hang", "transport")
FORMER_ROOT = "/mnt/d/CPS-runtime/"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_member(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Archive path is unsafe: {name!r}")
    return path


def copy_unchanged(destination, data):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != data:
            raise ValueError(f"Preserving existing file with different contents: {destination}")
        return
    with destination.open("xb") as output:
        output.write(data)


def unpack(experiments, demos):
    with ZipFile(experiments) as archive:
        manifest = next(n for n in archive.namelist() if n.endswith("/文件清单_SHA256.json"))
        parent = validate_member(manifest).parent
        rows = json.loads(archive.read(manifest))
        if len({row["path"] for row in rows}) != len(rows):
            raise ValueError("Duplicate manifest paths")
        target = LOCAL / "experiments"
        for row in rows:
            name = parent / validate_member(row["path"])
            data = archive.read(str(name))
            if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Archive integrity check failed: {name}")
            copy_unchanged(target / name.relative_to(parent), data)
        copy_unchanged(target / "文件清单_SHA256.json", archive.read(manifest))
        copy_unchanged(target / "README_先读.txt", archive.read(str(parent / "README_先读.txt")))
        print(f"Verified and unpacked {len(rows)} experiment files.")

    with ZipFile(demos) as archive:
        entries = [info for info in archive.infolist() if not info.is_dir()]
        for info in entries:
            path = validate_member(info.filename)
            copy_unchanged(LOCAL / "demos" / path, archive.read(info))
        print(f"Unpacked {len(entries)} demonstration files.")


def check(task, root):
    records = PROJECT / "records"
    source_list = read_json(records / "public-model-sources.json")
    job = next(row for row in source_list["jobs"] if row["id"] == f"{task}_state_dp_train0")
    source = next(row for row in source_list["sources"] if row["id"] == job["source_id"])
    checkpoint = source["checkpoint_target"]
    if not checkpoint.startswith(FORMER_ROOT):
        raise ValueError(f"Unexpected archived checkpoint path: {checkpoint}")

    scripts = sorted((PROJECT / "scripts" / "archive").glob("*.py"))
    if len(scripts) != 25:
        raise ValueError(f"Expected 25 archived scripts, found {len(scripts)}")
    for script in scripts:
        ast.parse(script.read_text(encoding="utf-8-sig"), filename=str(script))
    print(f"{platform.system()} / Python {platform.python_version()}")
    print(f"Archive scripts: {len(scripts)} parsed; Git: {bool(shutil.which('git'))}")

    model = LOCAL / "experiments" / "03_新12步最终结果" / "models" / task / "student.pt"
    hashes = read_json(records / "selected-protocol.json")["model_sha256"]
    if model.is_file():
        if hashlib.sha256(model.read_bytes()).hexdigest() != hashes[task]:
            raise ValueError(f"Student checkpoint hash mismatch: {model}")
        print(f"Local student checkpoint: verified ({model})")
    else:
        print(f"Local student checkpoint: unpack the archive ({model})")

    frozen = (
        root / "exports" / "RTI-DP_Reproduction_20261029_124703" / "02_RAW_RESULTS"
        / f"{task}_state_dp_train0"
    )
    requirements = {
        "Run entry": root / "project/scripts/evaluate_horizon_safe12_20261111.py",
        "Upstream source": root / "project/third_party/rti-dp-paper/diffusion_policy",
        "Runtime manifest": root / "project/records/paper_alignment/manifest.json",
        "Public DP checkpoint": root / checkpoint.removeprefix(FORMER_ROOT),
        "Frozen baseline metadata": frozen / "metadata.json",
        "CUDA/profiler comparison observation": frozen / "first_observation.npz",
        "Student checkpoint in run layout":
            root / f"runs/horizon_gated_adapter12_20261111/{task}/train0/student.pt",
    }
    if task not in ("pusht", "blockpush"):
        requirements["Absolute-action dataset"] = root / f"datasets/multibench/{task}_ph_low_dim_abs.hdf5"
    missing = 0
    for label, path in requirements.items():
        found = path.exists()
        missing += not found
        print(f"[{'FOUND' if found else 'MISSING'}] {label}: {path}")
    print(f"Missing runtime entries: {missing}. File checks do not test CUDA or simulation.")
    return 1 if missing else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("unpack", help="Verify and expand original handoff ZIPs locally")
    extract.add_argument("experiments", type=Path)
    extract.add_argument("demos", type=Path)
    inspect = commands.add_parser("check", help="Check local archives and task runtime paths")
    inspect.add_argument("--task", choices=TASKS, default="pusht")
    default = "D:/CPS-runtime" if platform.system() == "Windows" else "/mnt/d/CPS-runtime"
    inspect.add_argument("--runtime-root", type=Path, default=Path(default))
    args = parser.parse_args()
    if args.command == "unpack":
        unpack(args.experiments, args.demos)
        return 0
    return check(args.task, args.runtime_root)


if __name__ == "__main__":
    raise SystemExit(main())
