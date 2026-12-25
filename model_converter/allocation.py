"""Budgeted ConvRot precision selection from captured projection inputs."""

import json
import math
from pathlib import Path

from .backend import quantize_layout
from .calibration import inspect_activations, source_digest
from .formats import payload_bytes, quantization_config
from .io import TensorReader, file_identity, read_header
from .layouts import CanonicalReader

BASE = "asym_w4a8_int8"
FORMATS = (BASE, "w5a8_int8", "w6a8_int8", "int8_convrot")


def solve(groups, budget, cancelled):
    """Choose one candidate per layer using conservative integer costs and bounded trace storage."""
    import numpy as np

    minimum = sum(min(cost for cost, _ in group) for group in groups)
    if budget < minimum:
        raise ValueError(f"Budget below minimum payload of {minimum} bytes")
    unconstrained = [min(range(len(group)), key=lambda j: (group[j][1], group[j][0])) for group in groups]
    if sum(group[j][0] for group, j in zip(groups, unconstrained)) <= budget:
        return unconstrained, 1
    extra = budget - minimum
    limit = min(16384, 32 * 1024**2 // max(1, len(groups)))
    unit = max(1, (extra + limit - 1) // limit)
    capacity = extra // unit
    trace = np.zeros((len(groups), capacity + 1), dtype=np.uint8)
    previous = np.zeros(capacity + 1)
    costs = []
    for i, group in enumerate(groups):
        cancelled()
        floor = min(cost for cost, _ in group)
        costs.append([(cost - floor + unit - 1) // unit for cost, _ in group])
        best = np.full_like(previous, np.inf)
        for j in sorted(range(len(group)), key=lambda index: group[index][0]):
            step = costs[-1][j]
            if step > capacity:
                continue
            scores = previous[:capacity + 1 - step] + group[j][1]
            trace[i, step:][scores < best[step:]] = j
            np.minimum(best[step:], scores, out=best[step:])
        previous = best
    choices = []
    for i in reversed(range(len(groups))):
        j = int(trace[i, capacity])
        choices.append(j)
        capacity -= costs[i][j]
    return choices[::-1], unit


def _sample(read, count, width):
    """Read up to eight evenly spaced row spans within a fixed element budget."""
    size = min(count, max(1, min(128, 2**21 // width)))
    if size == count:
        return read(0, count)
    import torch

    spans = min(size, 8)
    length = size // spans
    starts = [i * (count - length) // max(1, spans - 1) for i in range(spans)]
    return torch.cat([read(start, start + length) for start in starts])


def _measure(entry, reader, samples, device, formats, cancelled):
    """Measure relative projection output MSE using actual Kitchen rounding and decoding."""
    import torch

    name = entry["name"]
    n, k = entry["shape"]
    with CanonicalReader(entry) as weights:
        w = _sample(lambda a, b: weights.get_tensor(name, a, b), n, k).to(device, torch.float32)
    x = _sample(lambda a, b: reader.get_tensor(name, a, b), samples[name]["shape"][0], k).to(device, torch.float32)
    energy = (x @ w.T).square().mean().clamp_min(1e-20)
    options = []
    for fmt in formats:
        cancelled()
        group = entry["quant_group"] if fmt != "int8_convrot" else 16
        layout, codes, params = quantize_layout(w, fmt, quant_group=group)
        delta = layout.dequantize(codes, params).float()[:len(w), :k] - w
        error = ((x @ delta.T).square().mean() / energy).item()
        if not math.isfinite(error):
            raise ValueError(f"Non-finite sensitivity for {name} in {fmt}")
        size = payload_bytes(fmt, (n, k), "F32", group)
        size += len(json.dumps(quantization_config(fmt, 256, group), sort_keys=True).encode())
        options.append({"format": fmt, "bytes": size, "relative_mse": error})
    return options


def allocate(request, entries, estimate, references, emit, cancelled):
    """Keep protections and explicit assignments fixed while optimizing eligible W4A8 layers."""
    path = Path(request.calibration)
    stamp = file_identity(path.stat())
    specs, digest = inspect_activations(path, entries)
    _, meta = read_header(path)
    capture = json.loads(meta.get("calibration_examples", "{}"))
    if not isinstance(capture, dict) or capture.get("target") != "diffusion":
        raise ValueError("Adaptive precision requires a diffusion GPTQ capture.")
    gains = json.loads(meta.get("denoiser_sensitivity", "{}"))
    if not isinstance(gains, dict) or any(type(v) not in (int, float) or not 0 <= v < 1e30 for v in gains.values()):
        raise ValueError("Invalid denoiser sensitivity data")
    eligible = [e for e in entries if e["format"] == BASE and not e["reason"].startswith("Layer rule ")]
    if not eligible:
        raise ValueError("No eligible W4A8 projections for adaptive precision.")
    emit({"event": "progress", "phase": "Verifying sensitivity inputs", "fraction": 0})
    if digest != source_digest(entries, cancelled):
        raise ValueError("GPTQ activations were captured for different source weights.")
    for fmt in FORMATS:
        references.check_format(fmt)
    groups = []
    int8_extra = 0
    measured = 0
    with TensorReader(path, specs) as reader:
        for i, entry in enumerate(eligible):
            cancelled()
            name = entry["name"]
            emit({"event": "progress", "phase": f"Measuring sensitivity {i+1}/{len(eligible)}",
                  "name": name, "fraction": .05 * i / len(eligible)})
            formats = [fmt for fmt in FORMATS if fmt == BASE or not references.protection(name, fmt)]
            options = _measure(entry, reader, specs, request.device, formats, cancelled)
            if options[-1]["format"] == "int8_convrot":
                int8_extra += options[-1]["bytes"] - options[0]["bytes"]
            gain = gains.get(name, 1.)
            measured += int(name in gains)
            entry["sensitivity"] = {"denoiser_gain": gains.get(name), "candidates": options}
            groups.append([(o["bytes"], o["relative_mse"] * gain) for o in options])
    if file_identity(path.stat()) != stamp:
        raise ValueError("GPTQ activation file changed during sensitivity measurement")
    fixed = estimate - sum(group[0][0] for group in groups)
    upper = estimate + int8_extra
    budget = estimate + int((upper - estimate) * request.allocation_percent / 100)
    choices, unit = solve(groups, budget - fixed, cancelled)
    total = fixed
    for entry, choice, group in zip(eligible, choices, groups):
        fmt = entry["sensitivity"]["candidates"][choice]["format"]
        entry.update(format=fmt, reason="GPTQ sensitivity allocation")
        if fmt == "int8_convrot":
            entry.update(quant_group=None, group_scale_dtype=None)
        total += group[choice][0]
    return total, {"budget_bytes": budget, "base_bytes": estimate, "int8_bytes": upper,
                   "payload_bytes": total, "dp_unit_bytes": unit, "eligible": len(eligible),
                   "denoiser_probes": measured, "base_score": sum(g[0][1] for g in groups),
                   "selected_score": sum(g[j][1] for g, j in zip(groups, choices))}
