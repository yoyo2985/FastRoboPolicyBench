"""Recover public CPS assets via bounded, checked HTTP ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import zipfile
import zlib

ROBO_URL = "https://diffusion-policy.cs.columbia.edu/data/training/robomimic_lowdim.zip"
ROBO_BYTES = 1930261710
ROBO_TASKS = ("lift", "square", "can", "tool_hang", "transport")


def download_range(url, start, end, path):
    separator = "&" if "?" in url else "?"
    endpoint = f"{url}{separator}cpspart={start}"
    status = subprocess.check_output([
        "curl.exe", "-fsSL", "--max-time", "40", "--retry", "2", "--range", f"{start}-{end}",
        "--output", str(path), "--write-out", "%{http_code}", endpoint,
    ]).strip()
    if status != b"206" or path.stat().st_size != end - start + 1:
        raise RuntimeError(f"Incomplete download for bytes {start}-{end}, status {status!r}")


def range_files(url, start, count, scratch, chunk_bytes):
    def get(first):
        path = scratch / f"{first:012}.part"
        last = min(first + chunk_bytes, start + count) - 1
        if not path.is_file() or path.stat().st_size != last - first + 1:
            temp = path.with_suffix(".download")
            download_range(url, first, last, temp)
            temp.replace(path)
        return path

    with ThreadPoolExecutor(max_workers=8) as workers:
        yield from workers.map(get, range(start, start + count, chunk_bytes))


def verify_public_data(dest, size, crc):
    actual_crc = 0
    with dest.open("rb") as source:
        for block in iter(lambda: source.read(2**20), b""):
            actual_crc = zlib.crc32(block, actual_crc)
    if dest.stat().st_size != size or actual_crc != crc:
        raise ValueError(f"ZIP member checksum mismatch: {dest}")


def download_demonstrations(output, chunk_bytes, tasks):
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as scratch_dir:
        scratch = Path(scratch_dir)
        tail = scratch / "central.zip"
        tail_start = ROBO_BYTES - 65536
        download_range(ROBO_URL, tail_start, ROBO_BYTES - 1, tail)
        with zipfile.ZipFile(tail) as index:
            for task in tasks:
                member = index.getinfo(f"robomimic/datasets/{task}/ph/low_dim_abs.hdf5")
                dest = output / f"{task}_ph_low_dim_abs.hdf5"
                if not dest.exists():
                    if member.compress_type != zipfile.ZIP_DEFLATED:
                        raise ValueError("Unexpected compression")
                    local = member.header_offset + tail_start
                    head = scratch / "local-header"
                    download_range(ROBO_URL, local, local + 29, head)
                    signature, *_, name_bytes, extra_bytes = struct.unpack("<IHHHHHIIIHH", head.read_bytes())
                    if signature != 0x04034B50:
                        raise ValueError("Invalid ZIP local header")
                    start = local + 30 + name_bytes + extra_bytes
                    decoder = zlib.decompressobj(wbits=-15)
                    candidate = scratch / f"{task}.hdf5"
                    with candidate.open("xb") as stream:
                        for part in range_files(ROBO_URL, start, member.compress_size, scratch, chunk_bytes):
                            stream.write(decoder.decompress(part.read_bytes()))
                            part.unlink()
                        stream.write(decoder.flush())
                    verify_public_data(candidate, member.file_size, member.CRC)
                    if dest.exists():
                        raise FileExistsError(dest)
                    candidate.rename(dest)
                else:
                    verify_public_data(dest, member.file_size, member.CRC)
                with dest.open("rb") as stream:
                    sha = hashlib.file_digest(stream, "sha256").hexdigest()
                print(f"{dest} {member.file_size} bytes SHA256={sha}", flush=True)


def download_checkpoint(task, output, size, chunk_bytes):
    sources = json.loads(Path("records/public-model-sources.json").read_bytes())["sources"]
    source = next(item for item in sources if item["task"] == task and item["train_seed_index"] == 0)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    scratch = output.parent / (output.name + ".parts")
    scratch.mkdir(exist_ok=True)
    candidate = scratch / "complete.partial"
    with candidate.open("wb") as stream:
        for i, part in enumerate(range_files(source["checkpoint_url"], 0, size, scratch, chunk_bytes), start=1):
            stream.write(part.read_bytes())
            if i % 16 == 0:
                print(f"Checkpoint received {stream.tell()}/{size} bytes", flush=True)
    with zipfile.ZipFile(candidate) as archive:
        invalid = archive.testzip()
        if invalid is not None:
            raise ValueError(f"Checkpoint ZIP CRC failed for {invalid}")
    if output.exists():
        raise FileExistsError(output)
    with candidate.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    candidate.rename(output)
    print(f"{output} {size} bytes SHA256={sha}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-bytes", type=int, default=2**20)
    commands = parser.add_subparsers(dest="kind", required=True)
    demo = commands.add_parser("demos")
    demo.add_argument("--tasks", nargs="+", choices=ROBO_TASKS, default=ROBO_TASKS)
    ckpt = commands.add_parser("checkpoint")
    ckpt.add_argument("--task", required=True)
    ckpt.add_argument("--size", type=int, required=True)
    args = parser.parse_args()
    if args.kind == "demos":
        download_demonstrations(args.output, args.chunk_bytes, args.tasks)
    else:
        download_checkpoint(args.task, args.output, args.size, args.chunk_bytes)


if __name__ == "__main__":
    main()
