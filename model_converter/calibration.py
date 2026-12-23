"""Portable layer inputs for activation-calibrated text encoder exports."""

from . import noop
import hashlib
from pathlib import Path
import re

from .io import GPTQ_ACTIVATIONS_KEY, read_header
from .layouts import input_files


MAX_ROWS = 4096
MAX_LAYER_BYTES = 256 * 1024**2


def source_digest(entries, cancelled=noop):
    """Bind activations to the exact weight files, independent of their directory."""
    paths = sorted({path for entry in entries for path in input_files(entry)})
    combined = hashlib.sha256()
    for path in paths:
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            while chunk := stream.read(8 * 1024**2):
                cancelled()
                digest.update(chunk)
        combined.update(digest.digest())
    return combined.hexdigest()


def inspect_activations(path, entries):
    """Validate an activation artifact against the conversion source and selected layers."""
    header, metadata = read_header(path)
    digest = metadata.get("source_sha256", "")
    if metadata.get(GPTQ_ACTIVATIONS_KEY) != "1" or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Expected a Model Converter GPTQ activation file bound to its source encoder")
    missing = []
    for entry in entries:
        if entry["action"] != "quantize":
            continue
        name = entry["name"]
        spec = header.get(name)
        if spec is None:
            missing.append(name)
            continue
        shape = spec["shape"]
        start, end = spec["data_offsets"]
        if (spec["dtype"] not in {"F32", "F16", "BF16"} or len(shape) != 2 or shape[1] != entry["shape"][1]
                or not 1 <= shape[0] <= MAX_ROWS or end - start > MAX_LAYER_BYTES):
            raise ValueError(f"Invalid GPTQ activations for {name}: expected floating [tokens, {entry['shape'][1]}] within the layer budget")
    if missing:
        raise ValueError(f"GPTQ activations are missing for {len(missing)} selected matrices: {', '.join(missing[:4])}. "
                         "Capture those projections or explicitly preserve them in the layer policy.")
    return header, digest
