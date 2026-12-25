"""Pinned precision assignments derived from public checkpoint headers."""

import json
from pathlib import Path

MAPS = json.loads(Path(__file__).with_name("mixed_maps.json").read_text(encoding="utf-8"))
FORMATS = {"8": "int8_convrot", "6": "w6a8_int8", "5": "w5a8_int8", "4": "asym_w4a8_int8"}
DESCRIPTION = ("Enable model protection and profile format overrides. Uses NekoPatsu layer assignments "
               "with local Kitchen grids and rounding. Select the matching checkpoint variant manually.")


def assignments(profile, tensors):
    """Match unpacked projection dimensions before accepting a pinned map."""
    result = {}
    for group, indices in MAPS[profile]["groups"].items():
        pattern, rows, width, bits = group.split()
        for index in indices:
            name = pattern.replace("#", str(index))
            if profile.startswith("mixed:anima"):
                suffix = name.removeprefix("net.").removeprefix("model.diffusion_model.")
                name = next((p + suffix for p in ("net.", "model.diffusion_model.", "") if p + suffix in tensors), name)
            if profile.startswith("mixed:krea2-qwen") and name.startswith(("model.layers.", "model.embed_tokens.")):
                if "model.language_model.embed_tokens.weight" in tensors:
                    name = name.replace("model.", "model.language_model.", 1)
            if tensors.get(name, {}).get("shape") != [int(rows), int(width)]:
                raise ValueError(f"{profile} requires unpacked {name} with shape [{rows}, {width}]")
            result[name] = FORMATS[bits]
    return result


def group_size(profile, fmt, requested):
    """Separate packed scale groups from the fixed Hadamard rotation."""
    if profile not in MAPS:
        return requested
    if profile.startswith("mixed:anima") and profile.endswith("-balanced"):
        return 16
    return 32 if fmt == "asym_w4a8_int8" else 64
