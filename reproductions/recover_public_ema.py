"""Read only EMA tensor records from a publicly released Diffusion Policy ZIP checkpoint."""
import argparse
from collections import OrderedDict
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import zipfile
import zlib

import dill
import torch

from reproductions.fetch_assets import download_range, range_files


class MetadataReader(dill.Unpickler):
    def persistent_load(self, saved):
        tag, storage_type, key, _, count = saved
        if tag != "storage":
            raise ValueError(f"Unrecognized checkpoint reference: {tag}")
        dtype = storage_type.dtype
        nbytes = count * torch.empty((), dtype=dtype).element_size()
        storage = torch.UntypedStorage(nbytes, device="meta")
        storage.public_record = str(key)
        return torch.storage.TypedStorage(wrap_storage=storage, dtype=dtype, _internal=True)


def read_local_member(raw, offset, member):
    sig, *_, name_size, extra_size = struct.unpack("<IHHHHHIIIHH", raw[offset:offset+30])
    if sig != 0x04034B50:
        raise ValueError("Invalid data record header")
    start = offset + 30 + name_size + extra_size
    data = raw[start:start + member.compress_size]
    if member.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, wbits=-15)
    elif member.compress_type != zipfile.ZIP_STORED:
        raise ValueError("Unsupported checkpoint storage format")
    if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
        raise ValueError(f"Incorrect record content: {member.filename}")
    return data


def recover(url, output, remote_size, chunk_bytes):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    if remote_size is None:
        headers = subprocess.check_output(["curl.exe", "-fsSIL", "--max-time", "20", url])
        remote_size = int([line.split(b":", 1)[1] for line in headers.splitlines()
                           if line.lower().startswith(b"content-length:")][-1])
    with TemporaryDirectory(dir=output.parent) as temp:
        scratch = Path(temp)
        tail_offset = max(0, remote_size - 2**20)
        tail = scratch / "index.zip"
        download_range(url, tail_offset, remote_size - 1, tail)
        with zipfile.ZipFile(tail) as index:
            pickle_record = next(entry for entry in index.infolist() if entry.filename.endswith("/data.pkl"))
            prefix = pickle_record.filename.removesuffix("data.pkl")
            meta_offset = pickle_record.header_offset + tail_offset
            metadata_file = scratch / "metadata"
            download_range(url, meta_offset, meta_offset + pickle_record.compress_size + 4095, metadata_file)
            data = read_local_member(metadata_file.read_bytes(), 0, pickle_record)
            cfg = MetadataReader(io.BytesIO(data)).load()
            state = cfg["state_dicts"]["ema_model"]
            members = {t.untyped_storage().public_record: index.getinfo(prefix + "data/" + t.untyped_storage().public_record)
                       for t in state.values()}
            first = min(m.header_offset for m in members.values()) + tail_offset
            last = min(remote_size, max(m.header_offset + m.compress_size for m in members.values()) + tail_offset + 4096)
            print(f"Original size {remote_size}, EMA storage span {last-first}, {len(members)} records", flush=True)
            flat = scratch / "ema-bytes.dat"
            with flat.open("xb") as target:
                for i, part in enumerate(range_files(url, first, last-first, scratch, chunk_bytes), start=1):
                    target.write(part.read_bytes())
                    if i % 20 == 0:
                        print(f"Received {target.tell()}/{last-first} EMA-region bytes", flush=True)
                    part.unlink()
            with flat.open("rb") as file:
                saved = OrderedDict()
                for name, t in state.items():
                    member = members[t.untyped_storage().public_record]
                    file.seek(member.header_offset + tail_offset - first)
                    packed = file.read(member.compress_size + 4096)
                    storage = read_local_member(packed, 0, member)
                    tensor = (torch.frombuffer(bytearray(storage), dtype=t.dtype) if storage
                              else torch.empty(0, dtype=t.dtype))
                    saved[name] = tensor.as_strided(t.size(), t.stride(), t.storage_offset()).clone()
                    del tensor
            with output.open("xb") as target:
                torch.save({"cfg": cfg["cfg"], "state_dicts": {"ema_model": saved}}, target, pickle_module=dill)
            with output.open("rb") as target:
                sha = hashlib.file_digest(target, "sha256").hexdigest()
            receipt = {"url": url, "parent_bytes": remote_size, "sha256": sha, "ema_tensors": len(saved),
                       "zip_records_crc_verified": True, "original_ema_args_preserved": True}
            output.with_suffix(".download.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int)
    parser.add_argument("--chunk-bytes", type=int, default=2**20)
    args = parser.parse_args()
    sources = json.loads(Path("records/public-model-sources.json").read_bytes())["sources"]
    source = next(item for item in sources if item["task"] == args.task and item["train_seed_index"] == 0)
    recover(source["checkpoint_url"], args.output, args.size, args.chunk_bytes)


if __name__ == "__main__":
    main()
