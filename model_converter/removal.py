"""Opt-in component removal, independent of precision and protection policies."""

from collections import defaultdict
from fnmatch import fnmatchcase
from types import SimpleNamespace

from .profiles import GEMMA2_LABEL, gemma2_label, gemma2_prefix, ministral_identity


PRESETS = [("Automatic", "auto"), ("Full model", "full"), ("Text + image", "multimodal"),
           ("Text encoder only", "text_only"), ("MOSS Vision only (Patch)", "vision"),
           ("MOSS Text + separate Vision Patch", "split"), ("Custom", "custom")]
QWEN3VL_PROBES = ("model.visual.deepstack_merger_list.0.norm.",
                  "model.visual.merger.linear_fc2.")
H3_NORM = "visual.deepstack_merger_list.0.norm."
H3_LAYER = "model.layers.49.self_attn.q_proj."
COMPONENTS = {
    "lm_head": (("lm_head.", "model.lm_head.", "language_model.lm_head.", "model.language_model.lm_head."),
                "Vocabulary logits and text generation may be unavailable."),
    "visual": (("visual.", "model.visual.", "vision_tower.", "model.vision_tower.",
                "vision_model.", "model.vision_model.", "vision_encoder.", "model.vision_encoder.",
                "visual_projection.", "model.visual_projection.", "embed_vision.", "model.embed_vision."), "Image input is unavailable."),
    "vision_projector": (("multi_modal_projector.", "model.multi_modal_projector.", "mm_projector.",
                          "model.mm_projector.", "vision_projector.", "model.vision_projector."),
                         "Image features cannot be projected into the text encoder."),
    "audio": (("audio_tower.", "model.audio_tower.", "audio_model.", "model.audio_model.",
               "audio_encoder.", "model.audio_encoder.", "audio_projector.", "model.audio_projector.",
               "embed_audio.", "model.embed_audio."), "Audio input is unavailable."),
    "mtp": (("mtp.", "model.mtp."), "Multi-token prediction is unavailable."),
    "decoder": (("decoder.",), "Decoder inference is unavailable."),
}


def encoder_family(tensors, *, origin=None, source=""):
    """Identify standalone encoders by structural keys, independently of filenames."""
    if gemma2_prefix(tensors) is not None:
        return gemma2_label(origin, source)
    if identity := ministral_identity(tensors):
        return identity["label"]
    keys = tensors.keys()
    if {"shared.weight", "encoder.block.0.layer.0.SelfAttention.q.weight"} <= keys:
        return "T5 / UMT5"
    if "text_model.embeddings.token_embedding.weight" in keys and (
            "text_model.encoder.layers.0.mlp.fc1.weight" in keys or
            "text_model.encoder.layers.0.self_attn.q_proj.weight" in keys):
        return "CLIP-G" if "text_model.encoder.layers.30.mlp.fc1.weight" in keys else "CLIP"
    if {"token_embedding.weight", "transformer.resblocks.0.ln_1.weight"} <= keys:
        return "OpenCLIP"
    for root in ("model.language_model.", "language_model.model.", "language_model.", "model."):
        if root + "embed_tokens.weight" not in keys:
            continue
        layer = root + "layers.0."
        embedding = tensors[root + "embed_tokens.weight"]["shape"]
        if (embedding == [151936, 2048] and layer + "linear_attn.in_proj_qkvz.weight" in keys
                and layer + "linear_attn.in_proj_ba.weight" in keys
                and tensors.get(layer + "mlp.gate.weight", {}).get("shape") == [512, 2048]):
            return "Qwen3 Next"
        if layer + "linear_attn.A_log" in keys or layer + "linear_attn.in_proj_qkv.weight" in keys:
            return "Qwen3.5"
        if layer + "post_feedforward_layernorm.weight" in keys and layer + "self_attn.q_norm.weight" in keys:
            if any(k.startswith("text_embedding_projection.") for k in keys):
                return "LTX Gemma"
            return "Gemma 3 / 4"
        if layer + "self_attn.q_proj.weight" not in keys:
            continue
        width = tensors.get(layer + "post_attention_layernorm.weight", {}).get("shape")
        if any(k in keys for k in ("visual.blocks.0.attn.qkv.weight", "model.visual.blocks.0.attn.qkv.weight",
                                   H3_NORM + "weight", QWEN3VL_PROBES[0] + "weight")):
            return "Qwen VL"
        if ("vision_tower.patch_conv.weight" in keys or "model.vision_tower.patch_conv.weight" in keys
                or (width == [5120] and layer + "self_attn.q_norm.weight" not in keys
                    and tensors[root + "embed_tokens.weight"]["shape"][:1] == [131072])):
            return "Mistral Small"
        if layer + "self_attn.q_norm.weight" not in keys or embedding[:1] not in ([151936], [151643], [152064]):
            continue
        router = tensors.get(layer + "mlp.gate.weight", {}).get("shape")
        if (layer + "self_attn.k_norm.weight" in keys and embedding[1:] == width
                and router in ([128, 2048], [128, 4096], [160, 6144]) and router[1:] == width):
            return "Qwen3 MoE"
        # Preserve recognition of existing packed 4B and 8B checkpoints.
        if width in ([2560], [4096]):
            return "Qwen3"
        if (width in ([1024], [2048], [5120]) and embedding[1:] == width
                and layer + "self_attn.k_norm.weight" in keys):
            return "Qwen3"
    return None


def preset_components(tensors, mode):
    """Select removable components without treating a family label as proof of savings."""
    text = mode == "text_only"
    if ministral_identity(tensors):
        # The enhancer needs vocabulary logits. Keep its head and tokenizer in every preset.
        return ("visual", "vision_projector") if text else ()
    family = encoder_family(tensors)
    if family == "T5 / UMT5":
        return ("lm_head", "decoder")
    if family in ("CLIP", "CLIP-G", "OpenCLIP"):
        return ("visual",) if text else ()
    if (family != "Qwen VL" and H3_LAYER + "weight" in tensors and "model.layers.0.self_attn.q_norm.weight" in tensors
            and tensors.get("model.layers.0.input_layernorm.weight", {}).get("shape") == [5120]
            and "model.layers.50.self_attn.q_proj.weight" not in tensors):
        raise ValueError("Incomplete MiniMax H3 vision encoder. Select the original multimodal file.")
    if family in (GEMMA2_LABEL, "Qwen3", "Qwen3 MoE", "Qwen3 Next"):
        return ("lm_head",)
    if family in ("Gemma 3 / 4", "LTX Gemma", "Mistral Small"):
        components = ("lm_head",)
        if family != "Mistral Small":
            components += ("audio",)
        return components + (("visual", "vision_projector") if text else ())
    if family in ("Qwen3.5", "Qwen VL"):
        if mode == "auto" and family == "Qwen3.5" and "model.language_model.layers.0.linear_attn.A_log" not in tensors:
            return None
        if not text:
            vision = "visual." if any(k.startswith("visual.") for k in tensors) else "model.visual."
            if family == "Qwen3.5" or vision + "deepstack_merger_list.0.norm.weight" in tensors:
                required = ("patch_embed.proj.weight", "blocks.0.attn.qkv.weight", "merger.linear_fc2.weight")
                if any(vision + key not in tensors for key in required):
                    raise ValueError("Incomplete Qwen vision encoder. Select the original multimodal file.")
        return ("lm_head", "mtp", "visual") if text else ("lm_head", "mtp")
    if mode == "auto":
        return None
    raise ValueError("No recognized encoder layout. Use Custom to specify exact components.")


def check_packed_groups(tensors, removed):
    """Reject partial removal of packed module weights and their companion tensors."""
    groups = defaultdict(set)
    for name in tensors:
        module, _, field = name.rpartition(".")
        if field in {"weight", "comfy_quant", "qweight", "qzeros", "scales", "g_idx", "input_scale"} or field.startswith("weight_"):
            groups[module].add(name)
    for module, keys in groups.items():
        if keys & removed and keys - removed:
            raise ValueError(f"Partial weight group removal for {module}. Select the entire module with {module}.*")


def filter_components(request, tensors):
    """Select retained keys and report omitted payload before planning any computation."""
    mode = request.removal_mode
    if mode in ("vision", "split"):
        from .vision import extract
        selection = extract(tensors)
        return selection if mode == "vision" else (tensors, None)
    if mode == "auto":
        mode = "multimodal"
    if mode == "full":
        return tensors, None
    if mode not in ("multimodal", "text_only", "custom"):
        raise ValueError("Unknown component removal mode")
    automatic = mode != "custom"
    components = preset_components(tensors, request.removal_mode) if automatic else request.remove_components
    if components is None:
        return tensors, None
    patterns = [] if automatic else [s.strip() for s in request.remove_patterns.splitlines() if s.strip()]
    if not isinstance(components, (list, tuple)) or len(patterns) > 256:
        raise ValueError("Select components and use at most 256 removal patterns")
    removed = set()
    warnings = []
    matched = []
    for component in dict.fromkeys(components):
        if component not in COMPONENTS:
            raise ValueError(f"Unknown removal component: {component}")
        prefixes, warning = COMPONENTS[component]
        keys = {key for key in tensors if key.startswith(prefixes)}
        if not keys:
            if automatic:
                continue
            raise ValueError(f"Component not found: {component}")
        matched.append(component)
        warnings.append(warning)
        removed.update(keys)
    for pattern in patterns:
        keys = {key for key in tensors if fnmatchcase(key, pattern)}
        if not keys:
            raise ValueError(f"Removal pattern matched no tensors: {pattern}")
        removed.update(keys)
    # Krea uses the merger width, while H3 uses layer 49 with a bare visual prefix.
    # Keep complete detection modules, including packed weights and scales.
    retained = []
    probes = (H3_NORM, H3_LAYER) if H3_NORM + "weight" in tensors else QWEN3VL_PROBES
    if all(prefix + "weight" in tensors for prefix in probes):
        retained = sorted(key for key in removed if key.startswith(probes))
        if retained:
            removed.difference_update(retained)
            warnings.append("Kept Qwen3-VL detection weights for Forge Neo and ComfyUI. "
                            "Use Text + image for visual references.")
    if ministral_identity(tensors) and "tekken_model" in removed:
        warnings.append("Removing tekken_model disables the embedded Ministral tokenizer.")
    shared = tensors.get("shared.weight", {})
    alias = tensors.get("encoder.embed_tokens.weight", {})
    if automatic and "storage" in shared and encoder_family(tensors) == "T5 / UMT5" and all(
            shared.get(k) == alias.get(k) for k in ("file", "storage", "dtype", "shape", "data_offsets")):
        removed.add("encoder.embed_tokens.weight")
        warnings.append("Kept shared.weight once. Savings compare logical safetensors payloads including tied keys.")
    if automatic and not removed:
        warnings.append("This preset removes 0 bytes of tensor data from this source.")
        return tensors, {"mode": mode, "components": [], "patterns": [], "names": [],
                         "count": 0, "payload_bytes": 0, "warnings": warnings, "retained_for_detection": []}
    if not removed or len(removed) == len(tensors):
        raise ValueError("Component removal must omit at least one tensor and retain at least one tensor")
    check_packed_groups(tensors, removed)
    if mode == "text_only" and encoder_family(tensors) in ("CLIP", "CLIP-G", "OpenCLIP"):
        warnings.append("Text projection and logit scale are retained. Image similarity scoring is unavailable.")
    warnings.append("Missing weights can prevent loading or change results. Verify the target workflow.")
    size = sum(tensors[k]["data_offsets"][1] - tensors[k]["data_offsets"][0] for k in removed)
    return ({k: v for k, v in tensors.items() if k not in removed},
            {"mode": mode, "components": matched, "patterns": patterns, "names": sorted(removed),
             "retained_for_detection": retained, "count": len(removed), "payload_bytes": size, "warnings": warnings})


def removal_options(tensors):
    """Return applicable presets, removable components and advanced-only visibility."""
    from .profiles import detect_profile
    from .vision import extract

    family = encoder_family(tensors)
    if not family:
        # Packed or partial diffusion checkpoints may fail strict profile detection.
        if not tensors or any(k.startswith((
                "model.diffusion_model.", "diffusion_model.", "first_stage_model.",
                "input_blocks.", "double_blocks.", "single_blocks.", "transformer_blocks.",
                "net.blocks.", "layers.0.proj.ffn_down.", "blocks.0.attn.wq.",
                "encoder.conv_in.", "decoder.conv_in.", "quant_conv.", "post_quant_conv.",
                "decoder.up_blocks.", "decoder.mid_block.")) for k in tensors):
            return (), [], False
        if detect_profile(tensors) != "universal":
            return (), [], False

    def omitted(mode, components=()):
        """Check the worker's actual selection including protected detection modules."""
        request = SimpleNamespace(format="repack", removal_mode=mode, remove_components=components,
                                  remove_patterns="")
        try:
            _, info = filter_components(request, tensors)
        except ValueError:
            return None
        return info["count"] if info else 0

    components = [key for key, (prefixes, _) in COMPONENTS.items()
                  if any(name.startswith(prefixes) for name in tensors) and omitted("custom", (key,))]
    if not family:
        return ("auto", "custom"), components, True
    auto = omitted("auto")
    text = omitted("text_only")
    if not components and not auto and not text:
        # A stripped Qwen tower can make Automatic unavailable. Keep all remaining keys.
        return (("full",) if auto is None else ()), [], False
    modes = ["auto"] if auto is not None else []
    modes.append("full")
    if "visual" in components or "vision_projector" in components:
        if omitted("multimodal") is not None:
            modes.append("multimodal")
    if text:
        modes.append("text_only")
    if family == "Qwen3.5" and "visual" in components:
        try:
            extract(tensors)
        except ValueError:
            pass
        else:
            modes.extend(("vision", "split"))
    return (*modes, "custom"), components, False


def savings_analysis(tensors, mode="auto", components=(), patterns="", *, origin=None, source=""):
    """Compare actual Repack selections using only validated tensor header spans."""
    groups = defaultdict(list)
    sizes = {}
    for key, spec in tensors.items():
        start, end = spec["data_offsets"]
        sizes[key] = end - start
        group = next((name for name, (prefixes, _) in COMPONENTS.items() if key.startswith(prefixes)), "Other weights")
        groups[group].append(key)
    total = sum(sizes.values())
    columns = {"Text + image": "multimodal", "Text only": "text_only"}
    if mode not in columns.values():
        columns["Selected"] = mode
    excluded = {}
    for label, preset in columns.items():
        request = SimpleNamespace(format="repack", removal_mode=preset, remove_components=components,
                                  remove_patterns=patterns)
        try:
            _, info = filter_components(request, tensors)
            excluded[label] = set(info["names"]) if info else set()
        except ValueError:
            excluded[label] = None

    rows = {}
    for group, keys in groups.items():
        rows[group] = {"Source": sum(sizes[k] for k in keys)}
        for label, removed in excluded.items():
            rows[group][label] = None if removed is None else sum(sizes[k] for k in keys if k not in removed)
    saved = {label: None if keys is None else sum(sizes[k] for k in keys) for label, keys in excluded.items()}
    return {"family": encoder_family(tensors, origin=origin, source=source), "retained_bytes": rows, "source_bytes": total,
            "saved_bytes": saved, "selected": next(label for label, value in columns.items() if value == mode)}


def savings_table(tensors, mode="auto", components=(), patterns="", *, origin=None, source="", modes=None):
    """Render a compact local comparison of Repack payloads."""
    analysis = savings_analysis(tensors, mode, components, patterns, origin=origin, source=source)
    family = analysis["family"]
    columns = analysis["saved_bytes"]
    if modes is not None:
        for label, preset in (("Text + image", "multimodal"), ("Text only", "text_only")):
            if preset not in modes and preset != mode:
                del columns[label]
    total = analysis["source_bytes"]
    savings = list(columns.values())
    selected = columns[analysis["selected"]]

    def amount(value):
        """Show small differences without rounding nonzero values to zero."""
        if value < 1000000:
            return f"{value:,} B"
        return f"{value / 1000000:,.2f} MB"

    def row(title, values):
        """Format a Markdown row containing only fixed labels and measured amounts."""
        return "| " + " | ".join([title, *values]) + " |"

    lines = [f"**Component estimate · {family or 'Unclassified source'}**", "",
             row("Retained", ["Source", *columns]), row("---", ["---:"] * (len(columns) + 1))]
    for group, values in analysis["retained_bytes"].items():
        cells = [values["Source"], *(values[label] for label in columns)]
        lines.append(row(group.replace("_", " "), ["N/A" if v is None else amount(v) for v in cells]))
    lines.append(row("**Total**", [amount(total)] + ["N/A" if n is None else amount(total - n) for n in savings]))
    lines.append(row("**Saved**", ["-"] + ["N/A" if n is None else amount(n) for n in savings]))
    lines.extend(["", "Source tensor data before conversion. Quantization, layout changes and file headers can change output size."])
    if any("storage" in s for s in tensors.values()):
        lines.append("PyTorch tied keys count separately in full safetensors. These amounts are not download sizes.")
    if mode == "auto" and family is None:
        lines.append("Automatic keeps unclassified sources intact. Check listed components before choosing Custom.")
    elif selected is None:
        lines.append("Selected rules unavailable. Preview for details.")
    elif selected == 0:
        lines.append("**Selected settings save 0 bytes of tensor data on this source.**")
    else:
        lines.append(f"Selected settings save **{selected:,} bytes** of tensor data.")
    return "\n".join(lines[:-1]) + "\n\n" + lines[-1]
