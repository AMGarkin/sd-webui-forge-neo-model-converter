"""Capture a loaded Forge text conditioner through its native prompt path."""

import hashlib
import json
from pathlib import Path

from .capture import capture_activations
from .layouts import inspect_canonical
from .profile_detection import detect_text_profile


def _key(name):
    """Normalize a projection key for matching across encoder wrappers."""
    name = name.removeprefix("transformer.")
    for prefix, replacement in (("model.language_model.", "model."), ("language_model.model.", "model."),
                                ("language_model.", "model."), ("model.visual.", "visual.")):
        if name.startswith(prefix):
            return replacement + name.removeprefix(prefix)
    return name


def matching_projections(encoders, tensors):
    """Match canonical weight names to loaded Forge linear modules."""
    import torch

    candidates = []
    for encoder in encoders:
        linears = {}
        for name, module in encoder.named_modules():
            if isinstance(module, torch.nn.Linear):
                linears.setdefault(_key(name + ".weight"), []).append(module)
        matching = {}
        for name, spec in tensors.items():
            matches = [module for module in linears.get(_key(name), ()) if list(module.weight.shape) == spec["shape"]]
            if len(matches) == 1:
                matching[name] = matches[0]
        if matching:
            candidates.append(matching)
    candidates.sort(key=len, reverse=True)
    if not candidates or (len(candidates) > 1 and len(candidates[0]) == len(candidates[1])):
        raise ValueError("Could not identify a unique loaded encoder with the source projection keys and shapes.")
    if len({id(module) for module in candidates[0].values()}) != len(candidates[0]):
        raise ValueError("Multiple source weights map to the same loaded projection.")
    return candidates[0]


def selected_encoder_files():
    """Collect the source files for the selected Forge encoder."""
    from modules.sd_models import model_data

    sources = set()
    for path in model_data.forge_loading_parameters.get("additional_modules", ()):
        path = Path(path).resolve()
        try:
            tensors, _, _ = inspect_canonical(path)
        except (OSError, ValueError, KeyError):
            continue
        keys = {_key(name) for name in tensors}
        if detect_text_profile(keys, {}) or any(
                key.endswith(("embed_tokens.weight", "token_embedding.weight")) for key in keys):
            sources.add(path)
    return sorted(sources)


def capture_loaded_encoder(source, output, prompts, *, provenance=None):
    """Capture calibration inputs from the selected loaded Forge encoder."""
    from modules.call_queue import queue_lock
    from modules.prompt_parser import SdConditioning
    from modules.sd_models import forge_model_reload, model_data

    lines = prompts.splitlines() if isinstance(prompts, str) else prompts or ()
    examples = list(dict.fromkeys(line.strip() for line in lines if line.strip()))
    if not 1 <= len(examples) <= 64 or any(len(text) > 4096 for text in examples):
        raise ValueError("Enter 1–64 distinct calibration prompts, one per line, up to 4096 characters each.")
    provenance = {**(provenance or {"kind": "manual_prompts"}), "count": len(examples),
                  "sample_sha256": hashlib.sha256(json.dumps(examples, ensure_ascii=False).encode("utf-8")).hexdigest()}
    source = Path(source).resolve(strict=True)
    with queue_lock:
        files = {Path(path).resolve() for path in model_data.forge_loading_parameters.get("additional_modules", ())}
        if source not in files:
            raise ValueError("Select the same original encoder under VAE / Text Encoder in Forge and as the Model Converter source.")
        tensors, _, _ = inspect_canonical(source)
        loaded = model_data.get_sd_model()
        if not model_data.forge_hash or model_data.forge_hash != str(model_data.forge_loading_parameters):
            loaded, _ = forge_model_reload()
        clip = getattr(getattr(loaded, "forge_objects", None), "clip", None)
        root = getattr(clip, "cond_stage_model", None)
        if root is None:
            raise ValueError("The loaded workflow has no exposed text-conditioning modules.")
        modules = matching_projections(root.children(), tensors)
        result = capture_activations(source, output, modules, [SdConditioning([text]) for text in examples],
                                     loaded.get_learned_conditioning, provenance=provenance)
        return {**result, "examples": provenance}
