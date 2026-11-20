"""Fetch unchanged upstream source subsets and verify each Git blob."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess


UPSTREAM = {
    "rti": ("RTI-DP/rti-dp", "2310c05f85c7eeabce9c31ee961ad0c7aac44fb6"),
    "sdp": ("Streaming-Diffusion-Policy/streaming_diffusion_policy", "c4e78d6401a7972eddaf3ea89c36a6ff0cdeba29"),
    "act": ("huggingface/lerobot", "0b067df57d21d3a02d6c511f1609172fa39ac29b"),
}


def fetch(url):
    return subprocess.check_output(["curl.exe", "-fsSL", "--retry", "2", "--max-time", "30", url])


def selection(group, path):
    if path in {"LICENSE", "pyproject.toml", "README.md", "train.py", "conda_environment.yaml"}:
        return True
    if group == "act":
        dirs = ("src/lerobot/configs/", "src/lerobot/processor/", "src/lerobot/optim/",
                "src/lerobot/policies/act/", "src/lerobot/utils/")
        return path.endswith(".py") and (
            path.startswith(dirs)
            or path in {"src/lerobot/policies/pretrained.py", "src/lerobot/policies/utils.py"}
            or path.removeprefix("src/lerobot/").count("/") <= 1 and path.startswith("src/lerobot/")
        )
    if group == "rti":
        return (
            path.startswith("diffusion_policy/env/pusht/")
            or path.startswith("diffusion_policy/env/block_pushing/")
            or path.startswith(("diffusion_policy/common/", "diffusion_policy/model/"))
            or path.startswith(("diffusion_policy/policy/", "diffusion_policy/gym_util/"))
            or path in {"diffusion_policy/env_runner/blockpush_lowdim_runner.py",
                        "diffusion_policy/env/robomimic/robomimic_lowdim_wrapper.py"}
            or path.startswith("diffusion_policy/config/") and path.endswith(".yaml")
            and ("pusht" in path or "/rti/" in path and "lowdim" in path)
        )
    return path.startswith((
        "diffusion_policy/policy/", "diffusion_policy/model/common/", "diffusion_policy/model/diffusion/",
        "diffusion_policy/model/vision/", "diffusion_policy/dataset/pusht_dataset.py",
        "diffusion_policy/dataset/base_dataset.py",
        "diffusion_policy/common/", "diffusion_policy/config/task/pusht_lowdim.yaml",
        "diffusion_policy/config/train_tedi_unet_lowdim_workspace.yaml",
    )) and path.endswith((".py", ".yaml"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=UPSTREAM)
    parser.add_argument("--cache", type=Path, default=Path("local/cps_repro/upstream"))
    parser.add_argument("--output-root", type=Path, default=Path("third_party"))
    args = parser.parse_args()
    repo, commit = UPSTREAM[args.group]
    cache = args.cache / f"{args.group}-tree.json"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(fetch(f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1"))
    tree = json.loads(cache.read_bytes())
    if tree.get("truncated") or tree["sha"] != commit:
        raise ValueError("Incomplete or incorrect Git file listing")
    source = args.output_root / f"{args.group}-{commit}"
    entries = [entry for entry in tree["tree"] if entry["type"] == "blob" and selection(args.group, entry["path"])]

    def verified(entry):
        rel = entry["path"]
        dest = source / rel
        data = dest.read_bytes() if dest.exists() else fetch(f"https://raw.githubusercontent.com/{repo}/{commit}/{rel}")
        blob = hashlib.sha1(f"blob {len(data)}\x00".encode() + data, usedforsecurity=False).hexdigest()
        if blob != entry["sha"]:
            raise ValueError(f"Git blob mismatch: {rel}")
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)

    with ThreadPoolExecutor(max_workers=8) as workers:
        list(workers.map(verified, entries))
    print(f"Verified {len(entries)} source files from {repo} at {commit}")


if __name__ == "__main__":
    main()
