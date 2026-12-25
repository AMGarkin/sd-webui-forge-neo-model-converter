"""Validate and isolate the Forge Neo Qwen3.5 9B visual namespace."""


def required_shapes():
    """Describe the 27-block MOSS vision tower and output merger."""
    shapes = {"patch_embed.proj.weight": [1152, 3, 2, 16, 16], "patch_embed.proj.bias": [1152],
              "pos_embed.weight": [2304, 1152]}
    modules = {"merger.norm": [1152], "merger.linear_fc1": [4608, 4608], "merger.linear_fc2": [4096, 4608]}
    for i in range(27):
        for name, shape in {"attn.qkv": [3456, 1152], "attn.proj": [1152, 1152],
                            "mlp.linear_fc1": [4304, 1152], "mlp.linear_fc2": [1152, 4304],
                            "norm1": [1152], "norm2": [1152]}.items():
            modules[f"blocks.{i}.{name}"] = shape
    for name, shape in modules.items():
        shapes[name + ".weight"] = shape
        shapes[name + ".bias"] = shape[:1]
    return shapes


def extract(tensors):
    """Retain complete native or INT8 MOSS modules and canonicalize their prefix."""
    roots = [p for p in ("visual.", "model.visual.") if any(k.startswith(p) for k in tensors)]
    if len(roots) != 1:
        raise ValueError("Vision Patch requires one complete MOSS Qwen3.5 9B visual tower")
    root = roots[0]
    for suffix, shape in required_shapes().items():
        name = root + suffix
        spec = tensors.get(name, {})
        if spec.get("shape") != shape:
            raise ValueError(f"Missing or incompatible MOSS vision tensor: {name}")
        if spec["dtype"] == "I8":
            if (len(shape) != 2 or name + "_scale" not in tensors
                    or name.removesuffix("weight") + "comfy_quant" not in tensors):
                raise ValueError(f"Incomplete INT8 vision module: {name}")
        elif spec["dtype"] not in ("F16", "BF16", "F32"):
            raise ValueError(f"Unsupported vision tensor dtype: {name}")
    kept = {"visual." + k[len(root):]: dict(v, source_name=v.get("source_name", k))
            for k, v in tensors.items() if k.startswith(root)}
    removed = sorted(k for k in tensors if not k.startswith(root))
    return kept, {"mode": "vision", "components": ["non-visual"], "patterns": [], "names": removed,
                  "count": len(removed), "retained_for_detection": [],
                  "payload_bytes": sum(tensors[k]["data_offsets"][1] - tensors[k]["data_offsets"][0] for k in removed),
                  "warnings": ["Forge Neo MOSS companion only. Load with the matching Qwen3.5 9B text encoder."]}
