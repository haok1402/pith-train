"""Prepare and load rank-local dense Qwen3.5 weight packs for the benchmark."""

import argparse
import hashlib
import json
import mmap
import struct
import time
from contextlib import ExitStack
from pathlib import Path

CONFIG = "config.json"
INDEX = "model.safetensors.index.json"
MANIFEST = "manifest.json"
FORMAT_VERSION = 1
TEXT_PREFIXES = ("language_model.", "embed_tokens.", "layers.", "norm.", "lm_head.")


def source_fingerprints(model):
    return {
        name: hashlib.sha256((model / name).read_bytes()).hexdigest() for name in (CONFIG, INDEX)
    }


def row_range(rows, rank, world_size):
    chunk = (rows + world_size - 1) // world_size
    return min(rank * chunk, rows), min((rank + 1) * chunk, rows)


def initial_metadata(model, world_size):
    config = json.loads((model / CONFIG).read_text())
    if config.get("text_config", config).get("model_type") != "qwen3_5_text":
        raise ValueError("Expected a dense Qwen3.5 text checkpoint")
    weights = json.loads((model / INDEX).read_text())["weight_map"]
    shards = {}
    for key, shard in weights.items():
        if key.removeprefix("model.").startswith(TEXT_PREFIXES):
            shards.setdefault(shard, set()).add(key)
    if not shards:
        raise ValueError("No text weights in checkpoint")
    return {
        "version": FORMAT_VERSION,
        "source": source_fingerprints(model),
        "world_size": world_size,
        "ranks": [{"tensors": {}} for _ in range(world_size)],
    }, shards


def prepare(model, out, world_size):
    """Stream the HF files in disk order. Publish the manifest after every pack is complete."""
    if world_size < 1:
        raise ValueError("World size must be positive")
    manifest, shards = initial_metadata(model, world_size)
    out.mkdir()
    with ExitStack() as stack:
        packs = [
            stack.enter_context((out / f"rank-{rank}.bin").open("wb", buffering=4 << 20))
            for rank in range(world_size)
        ]
        for shard, keys in sorted(shards.items()):
            with (model / shard).open("rb") as weights:
                (header_len,) = struct.unpack("<Q", weights.read(8))
                header = json.loads(weights.read(header_len))
                for key in sorted(keys, key=lambda name: header[name]["data_offsets"][0]):
                    tensor = header[key]
                    start, end = tensor["data_offsets"]
                    rows, *tail = tensor["shape"]
                    if rows < 1 or (end - start) % rows:
                        raise ValueError(f"Invalid row-aligned source tensor {key}")
                    row_bytes = (end - start) // rows
                    weights.seek(8 + header_len + start)
                    for rank, pack in enumerate(packs):
                        first, last = row_range(rows, rank, world_size)
                        length = (last - first) * row_bytes
                        data = weights.read(length)
                        if len(data) != length:
                            raise ValueError(f"Short read for {key} rows {first}:{last}")
                        pack.write(bytes((-pack.tell()) % 8))
                        offset = pack.tell()
                        pack.write(data)
                        manifest["ranks"][rank]["tensors"][key] = {
                            "offset": offset,
                            "length": length,
                            "shape": [last - first, *tail],
                            "dtype": tensor["dtype"],
                            "rows": [first, last],
                            "sha256": hashlib.sha256(data).hexdigest(),
                        }
        for pack, rank in zip(packs, manifest["ranks"], strict=True):
            rank["bytes"] = pack.tell()
    (out / MANIFEST).write_text(json.dumps(manifest) + "\n")


def verify_cpu(model, out):
    """Compare every packed tensor against the corresponding safetensors slice."""
    manifest = read_manifest(model, out)
    weight_map = json.loads((model / INDEX).read_text())["weight_map"]
    for rank, info in enumerate(manifest["ranks"]):
        with (out / f"rank-{rank}.bin").open("rb") as pack:
            for key, tensor in info["tensors"].items():
                pack.seek(tensor["offset"])
                data = pack.read(tensor["length"])
                if hashlib.sha256(data).hexdigest() != tensor["sha256"]:
                    raise ValueError(f"Packed checksum mismatch for rank {rank} {key}")
    verify_slices(model, manifest, weight_map)


def verify_slices(model, manifest, weight_map):
    import torch
    from safetensors import safe_open

    shards = {}
    for key in manifest["ranks"][0]["tensors"]:
        shards.setdefault(weight_map[key], []).append(key)
    for shard, keys in sorted(shards.items()):
        with safe_open(model / shard, framework="pt", device="cpu") as weights:
            for key in keys:
                source = weights.get_slice(key)
                for rank, info in enumerate(manifest["ranks"]):
                    tensor = info["tensors"][key]
                    first, last = tensor["rows"]
                    values = source[first:last].contiguous().view(torch.uint8).numpy()
                    if hashlib.sha256(values).hexdigest() != tensor["sha256"]:
                        raise ValueError(f"Source slice mismatch for rank {rank} {key}")
                    del values
                del source


def read_manifest(model, out):
    manifest = json.loads((out / MANIFEST).read_text())
    if manifest["version"] != FORMAT_VERSION or manifest["source"] != source_fingerprints(model):
        raise ValueError("Weight pack does not match the checkpoint config and index")
    if manifest["world_size"] != len(manifest["ranks"]):
        raise ValueError("Weight pack rank count is inconsistent")
    return manifest


def load_packed_hf(out, hf_root, model):
    """Transfer a single packed buffer per rank, then populate the stock FSDP shards."""
    import torch

    from pithtrain.contexts import logging
    from pithtrain.modules.hf_converters.qwen35 import Qwen35Converter
    from pithtrain.modules.hf_loader import _plan_copies

    start = time.monotonic()
    manifest = read_manifest(hf_root, out)
    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()
    if manifest["world_size"] != world_size:
        raise ValueError(f"Weight pack needs {manifest['world_size']} ranks, got {world_size}")
    local = manifest["ranks"][rank]
    raw_map = json.loads((hf_root / INDEX).read_text())["weight_map"]
    file_keys = {key.removeprefix("model."): key for key in raw_map}
    shard_map = {canonical: raw_map[original] for canonical, original in file_keys.items()}
    plan, _ = _plan_copies(model, shard_map, Qwen35Converter())
    dtype = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
    entries = []
    for op in plan:
        if op.transform is not None or len(op.hf_keys) != 1:
            raise ValueError(f"Unsupported checkpoint mapping for {op.local_fqn}")
        tensor = local["tensors"][file_keys[op.hf_keys[0]]]
        input_dtype = dtype[tensor["dtype"]]
        offset, length = tensor["offset"], tensor["length"]
        if (
            tensor["rows"] != [op.row_slice.start, op.row_slice.stop]
            or tuple(tensor["shape"]) != tuple(op.dst.shape)
            or length != op.dst.numel() * input_dtype.itemsize
            or not 0 <= offset <= offset + length <= local["bytes"]
        ):
            raise ValueError(f"Packed tensor does not match the stock load plan for {op.local_fqn}")
        entries.append((op.dst, input_dtype, offset, length))

    path = out / f"rank-{rank}.bin"
    with path.open("rb") as stream:
        if path.stat().st_size != local["bytes"]:
            raise ValueError(f"Weight pack size mismatch on rank {rank}")
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
            mapping.madvise(mmap.MADV_SEQUENTIAL)
            host = torch.frombuffer(mapping, dtype=torch.uint8)
            with torch.no_grad():
                device = host.to(entries[0][0].device, non_blocking=True)
                for dst, input_dtype, offset, length in entries:
                    dst.copy_(device.narrow(0, offset, length).view(input_dtype).view_as(dst))
                torch.cuda.synchronize()
            del host, device
    torch.cuda.empty_cache()
    elapsed = torch.tensor(time.monotonic() - start, device=entries[0][0].device)
    torch.distributed.all_reduce(elapsed, op=torch.distributed.ReduceOp.MAX)
    logging.stdout.info(
        "Load packed HF checkpoint: %d ops, elapsed max=%.1fs", len(entries), elapsed.item()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--world-size", required=True, type=int)
    args = parser.parse_args()
    prepare(args.model, args.output, args.world_size)
    verify_cpu(args.model, args.output)
    print(f"Verified checkpoint packs for {args.world_size} ranks", flush=True)


if __name__ == "__main__":
    main()
