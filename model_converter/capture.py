"""Record real linear inputs from a caller-provided model forward."""

from . import noop
from contextlib import ExitStack, closing
import json
from pathlib import Path
import tempfile

from .calibration import MAX_LAYER_BYTES, MAX_ROWS, inspect_activations, source_digest
from .io import GPTQ_ACTIVATIONS_KEY, StreamWriter
from .layouts import CanonicalReader, input_files, inspect_canonical


def capture_activations(source, output, modules, batches, forward, *, rows=2048, provenance=None, cancelled=noop,
                        verify_deferred=None, recording=None, sensitivity=None):
    """Write bounded [tokens, input width] samples keyed by canonical weight name."""
    import torch

    if type(rows) is not int or not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"GPTQ sample row limit must be in 1–{MAX_ROWS}")
    if not modules or not batches:
        raise ValueError("GPTQ capture requires linear modules and representative batches")
    tensors, _, _ = inspect_canonical(source)
    output = Path(output).resolve()
    files = {path for entry in tensors.values() for path in input_files(entry)}
    if output.suffix != ".safetensors" or not output.parent.is_dir():
        raise ValueError("GPTQ activation output requires an existing folder and a .safetensors filename.")
    if output.exists() or str(output) in files:
        raise FileExistsError(output)
    stats = {path: (Path(path).stat().st_size, Path(path).stat().st_mtime_ns) for path in files}
    metadata = {GPTQ_ACTIVATIONS_KEY: "1", "source_sha256": source_digest(tensors.values(), cancelled)}
    if provenance is not None:
        metadata["calibration_examples"] = json.dumps(provenance, sort_keys=True, ensure_ascii=False)

    counts = dict.fromkeys(modules, 0)
    current = dict.fromkeys(modules, 0)
    per_batch = {}
    for name, module in modules.items():
        value = getattr(module, "weight", None)
        if name not in tensors or value is None or value.ndim != 2 or list(value.shape) != tensors[name]["shape"]:
            raise ValueError(f"GPTQ capture mapping does not match source matrix {name}")
        if value.dtype not in (torch.float16, torch.bfloat16, torch.float32) or getattr(value, "gguf_cls", None):
            raise ValueError(f"GPTQ capture requires an unquantized source matrix: {name}")
        width = value.shape[1]
        per_batch[name] = min(rows, MAX_LAYER_BYTES // (2 * width)) // len(batches)
        if not per_batch[name]:
            raise ValueError(f"Too many calibration batches for the row budget of {name}")
        if value.is_meta:
            cancelled()
            if verify_deferred is None or not verify_deferred(module, tensors[name]):
                raise ValueError(f"Cannot verify deferred GPTQ weight {name}. Reload the original model "
                                 "with standard loading and capture again.")
            continue
        with CanonicalReader(tensors[name]) as reader:
            tile = max(1, 1024**2 // width)
            for first in range(0, len(value), tile):
                cancelled()
                last = min(first + tile, len(value))
                loaded = value.detach()[first:last].to(device="cpu", copy=True)
                if not torch.equal(loaded, reader.get_tensor(name, first, last).to(loaded.dtype)):
                    raise ValueError(f"Loaded model weights differ from the source: {name}")

    with tempfile.TemporaryDirectory(prefix=".converter-gptq-capture-", dir=output.parent) as scratch:
        spools = {name: Path(scratch) / str(index) for index, name in enumerate(modules)}
        with ExitStack() as hooks:
            for name, module in modules.items():
                def record(_, args, kwargs, key=name):
                    """Collect inputs supplied to this selected linear projection."""
                    if recording is not None and not recording():
                        return
                    inputs = args[0] if args else kwargs.get("input", kwargs.get("x"))
                    width = tensors[key]["shape"][1]
                    if not torch.is_tensor(inputs) or inputs.ndim < 1 or inputs.shape[-1] != width:
                        raise ValueError(f"Unexpected captured input for {key}")
                    available = inputs.numel() // width
                    size = min(available, rows - counts[key], per_batch[key] - current[key],
                               MAX_LAYER_BYTES // (2 * width) - counts[key])
                    if size <= 0:
                        return
                    matrix = inputs.detach().reshape(-1, width)
                    if size < available:
                        indices = torch.linspace(0, available - 1, size, device=matrix.device).long()
                        matrix = matrix.index_select(0, indices)
                    matrix = matrix.to(device="cpu", dtype=torch.bfloat16).contiguous()
                    if not torch.isfinite(matrix).all():
                        raise ValueError(f"Non-finite captured GPTQ activations for {key}")
                    with spools[key].open("ab") as stream:
                        stream.write(memoryview(matrix.view(torch.uint8).numpy()))
                    current[key] += size
                    counts[key] += size

                handle = module.register_forward_pre_hook(record, with_kwargs=True)
                hooks.callback(handle.remove)
            with torch.inference_mode():
                for batch in batches:
                    cancelled()
                    for name in current:
                        current[name] = 0
                    forward(batch)
                    cancelled()
        for path, expected in stats.items():
            stat = Path(path).stat()
            if (stat.st_size, stat.st_mtime_ns) != expected:
                raise ValueError("Source changed during GPTQ capture.")
        entries = [{"name": name, "shape": tensors[name]["shape"], "action": "quantize"}
                   for name, count in counts.items() if count]
        if not entries:
            raise ValueError("The model forward did not exercise any mapped projections.")
        if sensitivity is not None:
            if not sensitivity:
                raise ValueError("No denoiser sensitivity probes completed")
            metadata["denoiser_sensitivity"] = json.dumps(sensitivity, sort_keys=True, allow_nan=False)
        with closing(StreamWriter(output, metadata=metadata)) as writer:
            for entry in entries:
                cancelled()
                name = entry["name"]
                value = torch.empty((counts[name], entry["shape"][1]), dtype=torch.bfloat16)
                raw = memoryview(value.reshape(-1).view(torch.uint8).numpy())
                with spools[name].open("rb") as stream:
                    if stream.readinto(raw) != len(raw):
                        raise ValueError(f"Truncated captured activations for {name}")
                writer.add(name, value)
            def verify_capture(path):
                """Check the staged activations against the captured layers."""
                return inspect_activations(path, entries)

            writer.finish(verify_capture, cancelled)
    return {"path": str(output), "captured": len(entries), "unobserved": sorted(name for name, count in counts.items() if not count)}
