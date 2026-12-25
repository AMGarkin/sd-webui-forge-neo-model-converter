"""Header inspection and bounded, no-clobber safetensors output."""

from . import noop
import json
import math
import os
from pathlib import Path
import struct
import tempfile


SIZES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4,
         "I16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}
GPTQ_ACTIVATIONS_KEY = "model_converter_gptq_activations"


def unique_object(pairs):
    """Reject duplicate keys while decoding a safetensors JSON object."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def file_identity(stat):
    """Identify a specific file and its last observed contents."""
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def read_header(path, identities=None):
    """Read and validate the metadata and tensor offsets in a safetensors file."""
    path = Path(path)
    with path.open("rb") as stream:
        if identities is not None:
            identities[str(path)] = file_identity(os.fstat(stream.fileno()))
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError("Truncated safetensors header")
        size, = struct.unpack("<Q", raw)
        if not 2 <= size <= min(100_000_000, path.stat().st_size - 8):
            raise ValueError("Invalid header size")
        return parse_header(stream.read(size), path.stat().st_size)


def parse_header(raw, file_size):
    """Validate a local or remote header against the complete file length."""
    size = len(raw)
    header = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(header, dict):
        raise ValueError("Invalid safetensors header")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise ValueError("Invalid metadata")
    spans = []
    for name, spec in header.items():
        shape, dtype, offsets = spec["shape"], spec["dtype"], spec["data_offsets"]
        if dtype not in SIZES or any(type(x) is not int or x < 0 for x in shape):
            raise ValueError(f"Invalid dtype or shape: {name}")
        if len(offsets) != 2 or any(type(x) is not int or x < 0 for x in offsets):
            raise ValueError(f"Invalid offsets: {name}")
        start, end = offsets
        if end - start != math.prod(shape) * SIZES[dtype]:
            raise ValueError(f"Invalid tensor length: {name}")
        spans.append((start, end))
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError("Overlapping or non-contiguous tensor data")
        cursor = end
    if cursor + size + 8 != file_size:
        raise ValueError("Truncated or trailing tensor data")
    return header, metadata


def inspect(source, with_metadata=False, *, allow_gptq=False, repack=False, identities=None):
    """Inspect and classify a local model source."""
    from .sources import component_config, read_index, resolve_local, safe_relative, SHARD
    source, shard_files = resolve_local(source)
    from .bin_weights import read_bin, storage_size
    binary = source.name.endswith((".bin", ".bin.index.json"))
    reader = read_bin if binary else read_header
    if source.name.endswith((".safetensors.index.json", ".bin.index.json")):
        index = read_index(source)
        mapping = index["weight_map"]
        files = {}
        omitted = None
        for filename in sorted(set(mapping.values())):
            safe_relative(filename)
            candidate = source.parent / filename
            if binary and not candidate.exists() and not candidate.is_symlink() and candidate.parent == source.parent:
                from .sources import read_object
                if omitted is None:
                    cache = source.with_name(source.name + ".headers.json")
                    if not cache.is_file() or cache.is_symlink() or not any(
                            (parent / "ownership.json").is_file() and parent.name.startswith("source-")
                            for parent in source.parents):
                        raise FileNotFoundError(candidate)
                    omitted = read_object(cache, 100)
                if not filename.endswith(".bin"):
                    raise ValueError(f"Invalid PyTorch shard: {filename}")
                fields = ("shape", "dtype", "data_offsets", "storage", "storage_bytes")
                files[candidate] = ({k: {**{field: v[field] for field in fields}, "unavailable": True}
                                     for k, v in omitted.items()
                                     if mapping.get(k) == filename}, {})
                continue
            path = candidate.resolve(strict=True)
            if path.parent != source.parent or path.suffix != (".bin" if binary else ".safetensors"):
                raise ValueError("Shard must be a matching weight file in the index directory")
            files[path] = reader(path, identities)
        # Validate standard shard numbering even for an explicit index.
        standard = [SHARD.fullmatch(p.name) for p in files]
        if any(standard):
            if not all(standard) or len({(m[1], m[3]) for m in standard}) != 1:
                raise ValueError("Conflicting indexed shard sets")
            if {int(m[2]) for m in standard} != set(range(1, int(standard[0][3]) + 1)):
                raise ValueError("Incomplete indexed shard set")
    elif source.suffix in (".safetensors", ".bin"):
        files = {p: reader(p, identities) for p in (shard_files or [source])}
        mapping = None
    else:
        raise ValueError("Only safetensors or PyTorch ZIP .bin checkpoints and shard indexes are accepted")
    gptq = any(name.endswith(".qweight") for header, _ in files.values() for name in header)
    if gptq and not repack:
        if not allow_gptq:
            raise ValueError("Packed GPTQ input requires Original precision; GPTQ casting and requantization are unsupported")
        quant = component_config(source).get("quantization_config")
        if not isinstance(quant, dict) or quant.get("quant_method") != "gptq" or quant.get("bits") != 4:
            raise ValueError("Packed GPTQ input requires a matching 4-bit GPTQ config.json")
    tensors = {}
    combined_metadata = {}
    for path, (header, metadata) in files.items():
        if GPTQ_ACTIVATIONS_KEY in metadata:
            raise ValueError("This file contains GPTQ activations. Select the original encoder or diffusion checkpoint as the source.")
        if not repack and any("quant" in key.lower() for key in metadata):
            raise ValueError("Already quantized metadata is not accepted")
        for key, value in metadata.items():
            if key in combined_metadata and combined_metadata[key] != value:
                raise ValueError(f"Conflicting metadata across shards: {key}")
            combined_metadata[key] = value
        for name, spec in header.items():
            if name in tensors:
                raise ValueError(f"Duplicate tensor across shards: {name}")
            if mapping is not None and mapping.get(name) != path.name:
                raise ValueError(f"Shard index mismatch: {name}")
            if not repack and (spec["dtype"].startswith("F8_") or (
                (name == "weight" or name.endswith(".weight")) and spec["dtype"] not in {"F32", "F16", "BF16"}
            ) or any(
                marker in name for marker in ("comfy_quant", "weight_scale", "weight_s_rel", "scaled_fp8")
            )):
                raise ValueError(f"Quantized or unsupported tensor: {name}")
            tensors[name] = {**spec, "file": str(path)}
    if mapping is not None and set(mapping) != set(tensors):
        raise ValueError("Missing tensors referenced by shard index")
    if mapping is not None and "total_size" in index.get("metadata", {}):
        total = index["metadata"]["total_size"]
        payload = sum(s["data_offsets"][1] - s["data_offsets"][0] for s in tensors.values())
        valid_sizes = {payload}
        if binary:
            valid_sizes.add(storage_size(tensors))
        if gptq:
            valid_sizes.add(sum(path.stat().st_size for path in files))
        if type(total) is not int or total not in valid_sizes:
            raise ValueError("Shard index total_size disagrees with tensor payload")
    if not tensors:
        raise ValueError("Empty checkpoint")
    return (tensors, combined_metadata) if with_metadata else tensors


class TensorReader:
    """Read owned CPU tensor buffers without Torch's mapped-storage slicing.

    The standard safetensors parser remains part of output verification; input
    headers/offsets are validated before these ordinary positional reads.
    """

    def __init__(self, path, specs=None, identities=None):
        """Open an owned positional reader for the source tensor payload."""
        self.path = Path(path)
        from .bin_weights import read_bin
        binary = self.path.suffix == ".bin"
        self.specs = (read_bin if binary else read_header)(path)[0] if specs is None else specs
        self.stream = self.path.open("rb")
        if identities is not None and file_identity(os.fstat(self.stream.fileno())) != identities[str(self.path)]:
            self.stream.close()
            raise ValueError("Source changed during conversion")
        raw = self.stream.read(8)
        if len(raw) != 8:
            self.stream.close()
            raise ValueError("Truncated tensor header")
        self.data_start = 0 if binary else 8 + struct.unpack("<Q", raw)[0]

    def payload_digest(self, name, cancelled, target=None):
        """Hash a tensor in bounded chunks, optionally copying the exact bytes."""
        from hashlib import sha256
        start, end = self.specs[name]["data_offsets"]
        self.stream.seek(self.data_start + start)
        digest = sha256()
        remaining = end - start
        while remaining:
            cancelled()
            chunk = self.stream.read(min(remaining, 8 * 1024 * 1024))
            if not chunk:
                raise ValueError(f"Truncated tensor data: {name}")
            digest.update(chunk)
            if target is not None:
                target.write(chunk)
            remaining -= len(chunk)
        return digest.hexdigest()

    def get_tensor(self, name, start=None, stop=None):
        """Read a full tensor or a contiguous interval of rows."""
        import torch
        spec = self.specs[name]
        names = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16",
                 "I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8",
                 "BOOL": "bool", "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2"}
        shape = list(spec["shape"])
        offset = spec["data_offsets"][0]
        if start is not None or stop is not None:
            if not shape or start is None or stop is None or not 0 <= start <= stop <= shape[0]:
                raise ValueError("Invalid tensor row slice")
            offset += start * math.prod(shape[1:]) * SIZES[spec["dtype"]]
            shape[0] = stop - start
        value = torch.empty(shape, dtype=getattr(torch, names[spec["dtype"]]), device="cpu")
        buffer = memoryview(value.reshape(-1).view(torch.uint8).numpy())
        self.stream.seek(self.data_start + offset)
        cursor = 0
        while cursor < len(buffer):
            count = self.stream.readinto(buffer[cursor:cursor + 8 * 1024 * 1024])
            if not count:
                raise ValueError(f"Truncated tensor data: {name}")
            cursor += count
        return value

    def __enter__(self):
        """Enter the tensor reader context."""
        return self

    def __exit__(self, *args):
        """Close the tensor reader when leaving its context."""
        self.stream.close()


class StreamWriter:
    """Spool tensors to disk; construct one standard file without a model-sized dict."""

    def __init__(self, output, work_dir=None, metadata=None):
        """Create temporary output storage on the destination filesystem."""
        self.output = Path(output).resolve()
        if self.output.exists():
            raise FileExistsError(self.output)
        self.temp = None if work_dir else tempfile.TemporaryDirectory(prefix=".converter-", dir=self.output.parent)
        root = Path(work_dir or self.temp.name)
        if root.is_symlink() or root.resolve().stat().st_dev != self.output.parent.stat().st_dev:
            raise ValueError("Working directory must be on the output filesystem and cannot be a symlink")
        root = root.resolve()
        self.spool = root / "payload"
        self.pending = root / "pending.safetensors"
        self.stream = self.spool.open("xb")
        self.header = {}
        if metadata:
            self.header["__metadata__"] = dict(metadata)

    def copy_raw(self, entry, identities, cancelled):
        """Copy an unmodified source tensor and return its verification digest."""
        name = entry["name"]
        if name in self.header:
            raise ValueError(f"Output tensor collision: {name}")
        start = self.stream.tell()
        with TensorReader(entry["file"], {name: entry}, identities) as source:
            digest = source.payload_digest(name, cancelled, self.stream)
        self.header[name] = {"dtype": entry["dtype"], "shape": entry["shape"],
                             "data_offsets": [start, self.stream.tell()]}
        return digest

    def add(self, name, tensor):
        """Append one tensor and record its output offset."""
        self.add_tiles(name, list(tensor.shape), (tensor,))

    def add_tiles(self, name, shape, tiles):
        """Append consecutive row tiles as a single tensor."""
        import torch
        if name in self.header:
            raise ValueError(f"Output tensor collision: {name}")
        dtypes = {torch.float64: "F64", torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16",
                  torch.float8_e4m3fn: "F8_E4M3", torch.float8_e5m2: "F8_E5M2",
                  torch.int64: "I64", torch.int32: "I32", torch.int16: "I16",
                  torch.int8: "I8", torch.uint8: "U8", torch.bool: "BOOL"}
        start = self.stream.tell()
        dtype = None
        for tensor in tiles:
            value = tensor.detach().cpu().contiguous()
            if dtype is None:
                dtype = dtypes[value.dtype]
            if dtype != dtypes[value.dtype] or list(value.shape[1:]) != list(shape[1:]):
                raise ValueError(f"Inconsistent output tile: {name}")
            self.stream.write(memoryview(value.reshape(-1).view(torch.uint8).numpy()))
            del tensor, value
        if dtype is None or self.stream.tell() - start != math.prod(shape) * SIZES[dtype]:
            raise ValueError(f"Incomplete output tensor: {name}")
        self.header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, self.stream.tell()]}

    def finish(self, validate, cancelled, emit=noop):
        """Validate and atomically publish the staged safetensors file."""
        self.stream.close()
        header = json.dumps(self.header, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 8)
        total = self.spool.stat().st_size
        copied = 0
        emit({"event": "progress", "phase": "Writing checkpoint", "fraction": 0.85})
        with self.pending.open("xb") as target, self.spool.open("rb") as source:
            target.write(struct.pack("<Q", len(header)))
            target.write(header)
            while chunk := source.read(8 * 1024 * 1024):
                cancelled()
                target.write(chunk)
                copied += len(chunk)
                emit({"event": "progress", "phase": "Writing checkpoint", "fraction": 0.85 + 0.12 * copied / max(total, 1)})
            emit({"event": "progress", "phase": "Flushing checkpoint to disk", "fraction": 0.97})
            target.flush()
            os.fsync(target.fileno())
        emit({"event": "progress", "phase": "Validating checkpoint", "fraction": 0.97})
        validate(self.pending)
        cancelled()
        # A hard link publishes atomically and refuses to overwrite a racing writer.
        os.link(self.pending, self.output)

    def close(self):
        """Close the spool and remove temporary storage owned by this writer."""
        self.stream.close()
        if self.temp is not None:
            self.temp.cleanup()
        # For UI jobs the parent owns this directory and cleans it after process exit,
        # including native crashes that cannot execute Python finally blocks.
