"""Deterministic plans and strict conversion without host imports."""

from . import noop
from dataclasses import asdict, dataclass, replace
from collections import Counter
import json
import math
from pathlib import Path
import time
import os
import tempfile
import shutil
import errno

from .backend import (FORMATS, capabilities, quantize_tiled, quantize_nvfp4_tiled,
                      NVFP4_TILE_ELEMENTS, STANDARD_TILE_ELEMENTS, versions)
from .removal import filter_components, savings_analysis
from .io import inspect, file_identity, read_header, StreamWriter, TensorReader, SIZES
from .formats import PRECISION_DTYPES, UNQUANTIZED_FORMATS
from . import compact, mixed
from .layouts import inspect_canonical, CanonicalReader, input_files
from .profile_detection import IDEOGRAM_46_SIGNATURE, IDEOGRAM_FINAL_PROBE, KANDINSKY_FF_PROBE
from .profiles import select_profile, resolve_detected_profile, universal_selection, dimension_anchor, qwen3vl_identity, ministral_identity, PROFILES
from .policies import PrecisionPolicy
from .references import ReferenceProtection
from .profile_registry import profile_label
from .paths import clean_path, absolute_paths
from .devices import normalize_device, resolve_device
from .optimization import DEFAULT_STEPS, validate_settings, settings as optimization_settings, quantize_optimized
from .formats import (ROTATED_FORMATS, ADJUSTABLE_ROTATED_FORMATS, CONVROT_GROUP_SIZES, GROUPED_INT8_BITS,
                      resolve_convrot_group, export_engine, payload_bytes, quantization_config, storage_contract)


@dataclass
class Request:
    source: str
    output: str
    format: str = "float8_e4m3fn"
    device: str = "auto"
    profile: str = "auto"
    allow_experimental: bool = False
    save_report: bool = False
    precision_policy: str = "uniform"
    keep_first_blocks: int = 0
    keep_last_blocks: int = 0
    preserve_patterns: str = ""
    layer_rules: str = ""
    pruned_protection: bool = False
    protect_general: bool = True
    protect_model: bool = True
    use_profile_formats: bool = False
    source_kind: str = "local"
    hf_repo: str = ""
    hf_revision: str = ""
    hf_component: str = ""
    hf_set: str = ""
    hf_cache_dir: str = ""
    hf_keep: bool = True
    source_provenance: dict = None
    protect_layers: bool = True
    convrot_group_size: int = 256
    dynamic_convrot: bool = False
    optimization_mode: str = "standard"
    optimization_optimizer: str = "prodigy"
    optimization_use_speed: bool = False
    optimization_steps: int | None = None
    optimization_seed: int = 0
    optimization_early_stop: bool = True
    optimization_patience: int = 100
    optimization_min_delta: float = .001
    calibration: str = ""
    removal_mode: str = "auto"
    remove_components: tuple = ()
    remove_patterns: str = ""
    quant_group: int = 16
    vision_format: str = "repack"
    gptq_damping: float = .01
    allocation_percent: float | None = None

    def __post_init__(self):
        """Normalize request fields and validate conversion settings."""
        if self.allocation_percent is not None:
            if type(self.allocation_percent) not in (int, float) or not 0 <= self.allocation_percent <= 100:
                raise ValueError("Adaptive precision budget must be between 0 and 100 percent")
            if self.optimization_mode != "gptq" or self.format != "asym_w4a8_int8" or not self.calibration:
                raise ValueError("Adaptive precision requires W4A8 ConvRot and GPTQ with captured activations.")
            if (self.profile in mixed.MAPS or self.use_profile_formats or self.dynamic_convrot
                    or self.convrot_group_size != 256 or self.removal_mode in ("split", "vision")):
                raise ValueError("Use a regular profile without format overrides and fixed ConvRot 256 for adaptive precision.")
        if type(self.gptq_damping) not in (int, float) or not 0 < self.gptq_damping <= 1:
            raise ValueError("GPTQ damping must be a fraction above 0 and at most 1")
        if type(self.quant_group) is not int or self.quant_group not in (16, 32, 64):
            raise ValueError("Weight group must be 16, 32 or 64")
        self.source = clean_path(self.source)
        self.output = clean_path(self.output)
        self.calibration = clean_path(self.calibration)
        if self.calibration:
            self.calibration = str(Path(self.calibration).resolve())
        self.device = normalize_device(self.device)
        resolve_convrot_group(1024, self.convrot_group_size, self.dynamic_convrot)
        if self.optimization_steps is None and self.optimization_optimizer in ("prodigy", "adamw"):
            self.optimization_steps = DEFAULT_STEPS[self.optimization_optimizer]
        validate_settings(self.optimization_mode, self.optimization_optimizer, self.optimization_use_speed,
                          self.optimization_steps, self.optimization_seed, self.optimization_early_stop,
                          self.optimization_patience, self.optimization_min_delta)
        if self.source_kind not in ("local", "huggingface"):
            raise ValueError("Unknown source kind")
        if type(self.hf_keep) is not bool:
            raise ValueError("hf_keep must be true or false")
        if self.source_kind == "huggingface" and not self.hf_cache_dir:
            raise ValueError("HF requires an application-owned cache directory")


def plan(request, probe=True, emit=noop, cancelled=noop):
    """Build a conversion plan for a local or remote source."""
    cancelled()
    if request.source_kind == "huggingface":
        optimization_settings(request, (), probe)
        from .huggingface import Acquisition
        with Acquisition(request, emit, cancelled) as acquisition:
            prepared = acquisition.prepare(download=False)
            return prepared if isinstance(prepared, dict) else _plan_local(prepared, probe=probe, emit=emit, cancelled=cancelled)
    from .huggingface import local_lease
    with local_lease(request.source):
        return _plan_local(request, probe=probe, emit=emit, cancelled=cancelled)


def _plan_local(request, probe=True, identities=None, emit=noop, cancelled=noop):
    """Inspect local tensors and resolve the complete export plan."""
    if request.removal_mode == "split":
        text, vision = _split_requests(request)
        patch = _plan_local(vision, probe, identities)
        result = _plan_local(text, probe, identities)
        if (not result["removal"] or not any(k.startswith(("visual.", "model.visual."))
                                         for k in result["removal"]["names"])):
            raise ValueError("Split requires a complete MOSS text and vision encoder")
        result["request"]["removal_mode"] = "split"
        result["vision_patch"] = patch
        result["estimated_payload_bytes"] += patch["estimated_payload_bytes"]
        result["policy_warnings"].append(f"Separate MOSS Vision Patch: {vision.output} ({vision.format})")
        return result
    request = Request(**asdict(request))
    request.source, request.output = absolute_paths(request.source, request.output)
    requested_device = request.device
    requested_profile = request.profile
    unquantized = request.format in UNQUANTIZED_FORMATS
    request.device = "cpu" if unquantized else resolve_device(request.device)
    if request.format not in (*FORMATS, *UNQUANTIZED_FORMATS):
        raise ValueError("Unsupported format; no silent fallback is permitted")
    if request.format == "repack":
        tensors, source_metadata = inspect(request.source, with_metadata=True, repack=True, identities=identities)
        source_layout = {"adapter": "repack", "status": "Raw tensor copy without layout adaptation"}
        request.profile = "universal"
    else:
        tensors, source_metadata, source_layout = inspect_canonical(
            request.source, detect=request.profile == "auto", allow_gptq=request.format == "original", identities=identities)
    output = Path(request.output).resolve()
    if output.suffix != ".safetensors" or not output.parent.is_dir():
        raise ValueError("Output requires an existing directory and .safetensors suffix")
    if output.exists() or str(output) in {spec["file"] for spec in tensors.values()}:
        raise FileExistsError("Output already exists or aliases a source")
    if request.save_report and Path(str(output) + ".report.json").exists():
        raise FileExistsError("Output report already exists")
    from .huggingface import provenance
    origin = request.source_provenance or provenance(request.source) or {}
    if source_layout["adapter"] == "gptq-identity":
        request.profile = "universal"
    elif request.profile == "auto":
        from .profiles import bonsai_source
        if bonsai_source(tensors, origin.get("repo", ""), request.source):
            source_layout["detected_profile"] = "star:Bonsai Image 4B"
        request.profile = resolve_detected_profile(source_layout["detected_profile"], request.format, origin.get("repo", ""))
    for field in ("pruned_protection", "protect_general", "protect_model", "use_profile_formats", "protect_layers"):
        if type(getattr(request, field)) is not bool:
            raise ValueError(f"{field} must be true or false")
    if not request.protect_layers or unquantized:
        request.protect_general = request.protect_model = request.pruned_protection = request.use_profile_formats = False
        request.keep_first_blocks = request.keep_last_blocks = 0
        request.preserve_patterns = ""
        if request.precision_policy == "preserve_attention" or unquantized:
            request.precision_policy = "uniform"
        if unquantized:
            request.layer_rules = ""
    if request.removal_mode == "vision":
        if request.format not in ("original", "repack", "bf16", "fp16", "int8_convrot"):
            raise ValueError("MOSS Vision Patch supports Repack, Original, BF16, FP16 or INT8 ConvRot")
        request.profile = "universal"
    if unquantized and request.profile in mixed.MAPS:
        request.profile = "universal"
    native = request.profile in PROFILES or request.profile == compact.PROFILE
    if native:
        select_profile(tensors, request.profile)  # Signature validation, not a projection allowlist.
    ministral = ministral_identity(tensors)
    comparison = None
    if request.format == "repack":
        comparison = savings_analysis(tensors, request.removal_mode, request.remove_components, request.remove_patterns,
                                      origin=origin, source=request.source)
    tensors, removal = filter_components(request, tensors)
    if any(spec.get("unavailable") for spec in tensors.values()):
        raise ValueError("Selected weights require omitted shards. Reopen the Hugging Face source to download them.")
    references = ReferenceProtection(request.profile, tensors, request.pruned_protection,
                                     request.protect_model, request.use_profile_formats)
    if references.compact and request.use_profile_formats and request.quant_group != 16:
        raise ValueError("MiniMax Compact requires weight group 16")
    if references.compact and request.use_profile_formats and (request.convrot_group_size != 256 or request.dynamic_convrot):
        raise ValueError("MiniMax Compact requires fixed ConvRot group 256; disable Dynamic and select 256")
    if references.mixed and (request.dynamic_convrot or request.convrot_group_size != 256):
        raise ValueError("Mixed profiles require fixed ConvRot 256")
    catalog = references.star
    legacy_adapter = False
    if request.optimization_mode == "gptq" and "llm_adapter.embed.weight" in tensors and "blocks.0.mlp.layer1.weight" in tensors:
        captured, meta = read_header(request.calibration)
        capture = json.loads(meta.get("calibration_examples", "{}"))
        legacy_adapter = (capture.get("target") == "diffusion" and "anima_adapter" not in capture
                          and not any(name.startswith("llm_adapter.") for name in captured))
    entries, estimate, precision = _plan_layers(request, tensors, references, native, legacy_adapter)
    if request.format == "repack":
        def payload_order(e):
            """Sort raw copies by source file and ascending byte offset."""
            return (e['file'], e['data_offsets'][0])

        entries.sort(key=payload_order)
    extra = {"requested": request.pruned_protection, "available": references.extra_available,
             "enabled": references.extra_enabled, "additional_preserved_weights": 0}
    if references.extra_enabled:
        baseline = ReferenceProtection(request.profile, tensors, False, request.protect_model, request.use_profile_formats)
        try:
            baseline_entries, _, _ = _plan_layers(request, tensors, baseline, native, legacy_adapter)
            extra["additional_preserved_weights"] = sum(current["action"] == "preserve" and previous["action"] == "quantize"
                for current, previous in zip(entries, baseline_entries))
        except ValueError as error:
            extra["additional_preserved_weights"] = None
            extra["comparison_note"] = str(error)
    if not unquantized and not any(e["action"] == "quantize" for e in entries):
        raise ValueError("No eligible linear weights for this policy and format. The profile or advanced rules may preserve all candidates. Convolutional weights (common in VAE/vae_approx), lookup tables, small matrices and incompatible rotation widths are preserved. Try the optional preview or another format; this converter does not quantize convolutions.")
    allocation = None
    if request.allocation_percent is not None:
        from .allocation import allocate
        estimate, allocation = allocate(request, entries, estimate, references, emit, cancelled)
    format_counts = {format: sum(e["action"] == "quantize" and e["format"] == format for e in entries)
                     for format in FORMATS if any(e["format"] == format for e in entries)}
    convrot_groups = {fmt: sorted({e["convrot_group_size"] for e in entries
                                  if e["action"] == "quantize" and e["format"] == fmt})
                      for fmt in format_counts if fmt in ROTATED_FORMATS}
    group_scale_dtypes = {e["format"]: e["group_scale_dtype"] for e in entries if e.get("group_scale_dtype")}
    quant_groups = {e["format"]: e["quant_group"] for e in entries if e.get("quant_group")}
    optimization = optimization_settings(request, format_counts, probe)
    if request.optimization_mode == "gptq":
        from .calibration import inspect_activations
        _, digest = inspect_activations(request.calibration, entries)
        widths = [e["shape"][1] for e in entries if e["action"] == "quantize"]
        optimization["source_sha256"] = digest
        _, metadata = read_header(request.calibration)
        if "calibration_examples" in metadata:
            optimization["capture"] = json.loads(metadata["calibration_examples"])
        optimization["largest_covariance_bytes"] = 4 * max(widths) ** 2
    availability = capabilities(request.device, formats=tuple(format_counts), convrot_groups=convrot_groups,
                                group_scale_dtypes=group_scale_dtypes, quant_groups=quant_groups) if probe and format_counts else {}
    for format, capability in availability.items():
        if not capability["available"]:
            raise ValueError(f"{format}: {capability['reason']}")
    if probe and request.optimization_mode != "standard":
        import torch
        for fmt in format_counts:
            for group in convrot_groups.get(fmt, (256,)):
                width = max(256, group)
                sample = torch.linspace(-1, 1, 8 * width).reshape(8, width)
                try:
                    def sample_rows(start, stop):
                        """Return a row range from the capability probe matrix."""
                        return sample[start:stop]

                    options = {**optimization, "steps": 1, "early_stop": False}
                    quantize_optimized(sample_rows, sample.shape, "probe.weight", fmt, request.device, options,
                                       group=group, quant_group=quant_groups.get(fmt, 16), group_scale_dtype=group_scale_dtypes.get(fmt, "F32"),
                                       calibration=sample if request.optimization_mode == "gptq" else None)
                except Exception as error:
                    raise ValueError(f"{request.optimization_mode.title()} {fmt} API probe failed: {error}") from error
            availability[fmt]["optimization_probe"] = {"mode": request.optimization_mode, "available": True,
                "steps": 1 if request.optimization_mode == "thorough" else 0}
    engines = {format: export_engine(format) for format in format_counts}
    policy_notes = precision.notes()
    if requested_profile == "auto" and request.profile == "universal" and request.format != "repack":
        policy_notes.insert(0, "No known standalone model profile matched; using Universal selection.")
    policy_notes.extend(references.notes(tensors))
    policy_warnings = precision.notes() + references.warnings(tensors)
    if allocation:
        policy_warnings.append(f"Adaptive precision used {estimate / 2**30:.3f} GiB of "
                               f"{allocation['budget_bytes'] / 2**30:.3f} GiB payload budget. "
                               f"Denoiser sensitivity measured for {allocation['denoiser_probes']}/{allocation['eligible']} "
                               "projections. Others use sampled layer output error only.")
    kept_adapter = sum(e["reason"] == "Legacy Anima capture without adapter inputs" for e in entries)
    if kept_adapter:
        policy_warnings.append(f"Kept {kept_adapter} Anima llm_adapter matrices in source precision. "
                               "Capture activations again to include them in GPTQ.")
    if references.mixed:
        policy_warnings.append(mixed.DESCRIPTION + " Pinned scale groups override the manual weight group setting.")
        deviations = sum(e["name"] in references.mixed and e["format"] != references.mixed[e["name"]] for e in entries)
        if deviations:
            policy_warnings.append(f"{deviations} mapped assignments changed by protections or precision rules.")
    if references.compact and not unquantized:
        policy_warnings.append("Compact uses this converter's symmetric grids, not the author's activation-learned codebook/weights. Enabled profile format overrides use compact FP8 group scales. Generation quality is not reproduced by matching size or precision assignments.")
        if not request.use_profile_formats:
            policy_warnings.append("Compact mixed precision is inactive. Enable Use profile format overrides to apply its W4/W6/INT8 assignments.")
        else:
            deviations = sum(e["name"] in compact.FORMATS and
                             (e["action"] != "quantize" or e["format"] != compact.FORMATS[e["name"]]) for e in entries)
            if deviations:
                policy_warnings.append(f"Advanced precision/protection settings change {deviations} Compact matrix assignments; this is a modified recipe.")
    if not request.protect_layers and not unquantized:
        policy_warnings.append("All layer protections are disabled, including embeddings and packed dimension probes. Quality or target loading can fail. Unsupported tensor types and format dimensions still cannot be quantized.")
    incompatible_widths = Counter(e["shape"][1] for e in entries if e["action"] == "preserve"
        and e["reason"].startswith("Preserve matrix whose input width is not divisible by rotation group "))
    if incompatible_widths:
        widths = ", ".join(f"{width} ({count})" for width, count in sorted(incompatible_widths.items()))
        policy_warnings.append(f"{sum(incompatible_widths.values())} matrices kept in source precision: input widths are incompatible with the selected ConvRot groups. "
                               f"Widths (matrix counts): {widths}. This is a format requirement, not layer protection. "
                               "Choose FP8 or INT8 without ConvRot, or set compatible per-layer formats. No format was substituted.")
    packing_limits = sum(e["reason"].startswith("Preserve matrix whose input width is not divisible by packing group") for e in entries)
    if packing_limits:
        policy_warnings.append(f"{packing_limits} matrices kept in source precision: independent packing dimensions still apply (INT4: 64, W4A8: 16, W6A8: 32).")
    fixed_groups = [fmt for fmt in format_counts if fmt in ROTATED_FORMATS and fmt not in ADJUSTABLE_ROTATED_FORMATS]
    if fixed_groups and (request.dynamic_convrot or request.convrot_group_size != 256):
        policy_warnings.append("Grouped W3A8/W4A8/W5A8/W6A8 retain ConvRot group 256 for compatibility with the target CUDA loaders. Adjustable groups apply only to INT8 ConvRot and INT4 ConvRot.")
    if request.pruned_protection and not references.extra_enabled:
        policy_warnings.append("Extra protection is inactive: " + ("model-specific protection is disabled." if not request.protect_model
                               else "this profile defines no extra protection rules."))
    if request.pruned_protection and catalog is None:
        policy_notes.append("Extra pruned-model protection requires a matching Star recipe; the selected policy has none.")
    loader_notes = list(removal["warnings"]) if removal else []
    if request.format == "repack" and removal and removal["count"] and source_metadata:
        loader_notes.append("Repack preserves file metadata verbatim. Embedded configuration may reference omitted components.")
    loader_notes.extend(source_layout.get("warnings", []))
    if source_layout["adapter"] in ("universal-identity", "transformers-identity"):
        loader_notes.append(source_layout["status"])
    if request.optimization_mode == "gptq" and any(
            name.endswith("text_model.embeddings.token_embedding.weight") for name in tensors):
        loader_notes.append("Check quantization support in the target CLIP loader. Tested default Forge Neo and ComfyUI "
                            "CLIP-L loaders reject packed NVFP4 weights.")
    if not unquantized and "encoder.feature_extractor.mel_mean" in tensors and "decoder.layernorm_embedding.weight" in tensors:
        loader_notes.append("SheetSage2: the inspected ComfyUI audio-encoder loader uses ordinary manual_cast operations and does not consume comfy_quant. This export needs a quantization-aware loader; audio inference is not validated.")
    if ministral and "tekken_model" not in tensors:
        loader_notes.append("Ministral 3 3B has no embedded Tekken tokenizer. For ComfyUI use the Comfy-Org ERNIE-Image text_encoders variant. Repack preserves source names and cannot add a missing tokenizer.")
    from .profiles import gemma2_label, gemma2_prefix
    gemma = gemma2_prefix(tensors)
    if gemma == "":
        loader_notes.append("Repack preserves bare Gemma keys. Use Original precision for the model. prefix required by Forge Neo and ComfyUI.")
    if gemma is not None and "spiece_model" not in tensors:
        loader_notes.append("ComfyUI Lumina and PixelDiT require spiece_model. Convert with tokenizer.model beside the weights or in the sibling tokenizer folder.")
    identity = ministral or qwen3vl_identity(tensors)
    if gemma is not None:
        identity = {"label": gemma2_label(origin, request.source)}
    label = profile_label(request.profile)
    if request.format == "repack":
        label = "Repack (byte-for-byte tensor copy)"
    if identity and (request.format != "repack" or gemma is not None):
        label = identity["label"] + " · " + label
    return {"request": asdict(request), "layers": entries, "removal": removal, "capabilities": availability,
            "repack_comparison": comparison,
            "source_metadata": source_metadata, "source_layout": source_layout,
            "device_selection": {"requested": requested_device, "resolved": request.device},
            "policy_selection": {"requested": requested_profile, "resolved": request.profile, "label": label},
            "model_identity": identity,
            "optimization_selection": optimization,
            "convrot_selection": {"requested_group_size": request.convrot_group_size, "dynamic": request.dynamic_convrot,
                                   "maximum_group_size": max(CONVROT_GROUP_SIZES), "groups_by_format": convrot_groups,
                                   "counts": dict(sorted(Counter(str(e["convrot_group_size"]) for e in entries
                                       if e["action"] == "quantize" and e["format"] in ROTATED_FORMATS).items()))},
            "precision_selection": precision.details(), "format_counts": format_counts, "group_scale_dtypes": group_scale_dtypes,
            "allocation": allocation,
            "profile_reference": references.star_details(tensors),
            "protection_selection": references.details(tensors),
            "policy_notes": policy_notes, "policy_warnings": policy_warnings,
            "protection_settings": {"applied": not unquantized, "output_precision": request.format, "all": request.protect_layers, "general": request.protect_general, "model": request.protect_model,
                                    "profile_formats": request.use_profile_formats, "extra": extra},
            "loader_notes": loader_notes,
            "export_engine": "safetensors streaming (no quantization)" if not engines else next(iter(engines.values())) if len(set(engines.values())) == 1 else "mixed Kitchen engines",
            "export_engines": engines,
            "source_reader": "owned CPU buffers from positional reads",
            "standard_processing": {"row_tile_target_elements": STANDARD_TILE_ELEMENTS,
                                    "microscale_row_alignment": 128} if request.optimization_mode == "standard" and format_counts else None,
            "nvfp4_processing": {"passes": 2, "global_scale": True, "tile_target_elements": NVFP4_TILE_ELEMENTS,
                                  "row_alignment": 128} if "nvfp4" in format_counts else None,
            "estimated_payload_bytes": estimate, "largest_input_tensor_bytes": max(
                e["data_offsets"][1] - e["data_offsets"][0] for e in entries),
            "compatibility": "experimental; this run performs structural validation only; see docs/USER_GUIDE.md#compatibility for separate loader and user-reported generation evidence",
            "warnings": ["Payload estimate excludes header and is not a VRAM or speed estimate",
                         "Two output-sized disk buffers are required during finalization",
                         *([] if unquantized else ["full_precision_matrix_mult=true: quantized storage with compute-dtype matmul"])] + (
                         ["Universal selection infers linear weights from names and shapes. The host must support comfy_quant for these modules; key remapping and full-model compatibility are not implied."]
                         if request.profile == "universal" and not unquantized else []) + loader_notes + policy_notes,
            "versions": versions()}


def _plan_layers(request, tensors, references, native, legacy_adapter=False):
    """Select an action, storage format, and estimated size for each tensor."""
    precision = PrecisionPolicy(request, tensors)
    row_anchors = {KANDINSKY_FF_PROBE}
    if tensors.keys() >= set(IDEOGRAM_46_SIGNATURE):
        row_anchors.add(IDEOGRAM_FINAL_PROBE)
    entries = []
    estimate = 0
    for name, spec in sorted(tensors.items()):
        shape = spec["shape"]
        if request.format in UNQUANTIZED_FORMATS:
            dtype = spec["dtype"]
            if dtype in ("F64", "F32", "F16", "BF16"):
                dtype = PRECISION_DTYPES.get(request.format, dtype)
            cast = dtype != spec["dtype"]
            estimate += math.prod(shape) * SIZES[dtype]
            entries.append({"name": name, **spec, "action": "cast" if cast else "preserve",
                            "format": request.format if cast else None, "output_dtype": dtype,
                            "reason": f"Convert floating tensor to {request.format.upper()}" if cast else
                                      ("Raw tensor copy" if request.format == "repack" else "Canonical export without quantization; source dtype retained"), "protections": []})
            continue
        layer_format = request.format
        group_size = None
        embedding = bool(references.qwen and name == "model.language_model.embed_tokens.weight")
        embedding |= name in references.mixed and name.endswith("embed_tokens.weight")
        selected, reason = universal_selection(name, spec, "float8_e4m3fn",
                                                minimum_dimension=(8 if native else 64) if request.protect_layers else 1,
                                                protect_general=request.protect_general and not references.internal_projection(name),
                                                protect_lookup=request.protect_layers and not embedding)
        if request.removal_mode == "vision":
            selected = name.startswith(("visual.blocks.", "visual.merger.")) and name.endswith(".weight") and len(shape) == 2
            reason = "MOSS vision projection" if selected else "Keep vision auxiliary tensor"
        protections = references.protection(name)
        if protections:
            selected, reason = False, protections[0]
        if not selected:
            precision.record_protected(name)
        if selected:
            layer_format, catalog_reason = references.format_override(name, layer_format)
            reason = catalog_reason or reason
            layer_format, precision_reason = precision.select(name, layer_format)
            selected = layer_format is not None
            reason = precision_reason or reason
        if selected:
            if request.protect_layers:
                references.check_format(layer_format)
            protections = references.protection(name, layer_format)
            if protections:
                selected = False
                precision.block_assignment()
                reason = protections[0]
        if selected and legacy_adapter and name.startswith("llm_adapter."):
            selected = False
            precision.block_assignment()
            reason = "Legacy Anima capture without adapter inputs"
        if selected and request.removal_mode == "vision" and layer_format != "int8_convrot":
            raise ValueError("MOSS vision projections require INT8 ConvRot or explicit preservation")
        if selected and embedding and layer_format != "int8_convrot":
            raise ValueError("Qwen embedding overrides require INT8 ConvRot or explicit preservation")
        if selected and layer_format in ROTATED_FORMATS:
            group_size = resolve_convrot_group(shape[1], request.convrot_group_size, request.dynamic_convrot) if layer_format in ADJUSTABLE_ROTATED_FORMATS else resolve_convrot_group(shape[1])
            if request.removal_mode == "vision" and layer_format == "int8_convrot":
                group_size = next(g for g in (256, 64, 16) if shape[1] % g == 0)
            if references.qwen and layer_format == "int8_convrot" and (embedding or name == "lm_head.weight" or name.startswith("model.visual.")):
                group_size = next((g for g in (256, 64, 16) if shape[1] % g == 0), None)
            group_label = (f"dynamic minimum {request.convrot_group_size} (maximum 1024)" if request.dynamic_convrot
                           else str(request.convrot_group_size)) if layer_format in ADJUSTABLE_ROTATED_FORMATS else "256"
        if selected and request.protect_layers and (dimension_anchor(name) or name in row_anchors):
            stored_shape = storage_contract(layer_format, shape)[""]["shape"]
            probe_axes = slice(1) if name in row_anchors else slice(None)
            if stored_shape[probe_axes] != shape[probe_axes]:
                selected = False
                precision.block_assignment()
                reason = "Preserve model-detection dimension anchor: packed/padded storage would change the shape read by the host"
            elif layer_format in ROTATED_FORMATS and group_size is None:
                selected = False
                precision.block_assignment()
                reason = f"Preserve model-detection dimension anchor: input width is incompatible with rotation group {group_label}"
        if selected and layer_format in ROTATED_FORMATS and group_size is None:
            if (native and request.protect_layers) or reason.startswith("Layer rule"):
                raise ValueError(f"Rotation group {group_label} must divide input width for {layer_format}: {name}")
            selected = False
            precision.block_assignment()
            reason = f"Preserve matrix whose input width is not divisible by rotation group {group_label} for {layer_format}"
        packing = {"convrot_w4a4": 64, "asym_w4a8_int8": 16, "w6a8_int8": 32}.get(layer_format, 1)
        if selected and shape[1] % packing:
            selected = False
            precision.block_assignment()
            reason = f"Preserve matrix whose input width is not divisible by packing group {packing} for {layer_format}"
        size = spec["data_offsets"][1] - spec["data_offsets"][0]
        quant_group = mixed.group_size(request.profile, layer_format, request.quant_group) if selected and layer_format in GROUPED_INT8_BITS else 16
        group_scale_dtype = None
        if selected and layer_format in GROUPED_INT8_BITS:
            group_scale_dtype = "F8_E4M3" if (references.compact or references.mixed) and request.use_profile_formats else "F32"
        if selected:
            size = payload_bytes(layer_format, shape, group_scale_dtype or "F32", quant_group)
            size += len(json.dumps(quantization_config(layer_format, group_size or 256, quant_group), sort_keys=True).encode("utf-8"))
        estimate += size
        if not selected and not protections:
            protections = [reason]
        entries.append({"name": name, **spec, "action": "quantize" if selected else "preserve", "reason": reason,
                        "format": layer_format if selected else None, "protections": protections,
                        "quant_group": quant_group if group_scale_dtype else None,
                        "group_scale_dtype": group_scale_dtype,
                        "convrot_group_size": group_size if selected else None})
    return entries, estimate, precision


def _check_sources(identities, paths):
    """Reject replacements and edits since inspection of the source headers."""
    for path in paths:
        if file_identity(Path(path).stat()) != identities[path]:
            raise ValueError("Source changed during conversion")


def row_intervals(shape):
    """Yield whole small tensors or consecutive bounded row intervals."""
    if not shape or math.prod(shape) <= STANDARD_TILE_ELEMENTS:
        yield None, None
        return
    rows = max(1, STANDARD_TILE_ELEMENTS // math.prod(shape[1:]))
    for start in range(0, shape[0], rows):
        yield start, min(start + rows, shape[0])


def validate_output(path, conversion_plan, *, cancelled=noop, emit=noop):
    """Verify checkpoint metadata, storage shapes, and scale payloads before publication."""
    import torch
    from safetensors import safe_open
    header, metadata = read_header(path)
    if metadata != conversion_plan["source_metadata"]:
        raise ValueError("Source metadata changed during export")
    expected = set()
    with safe_open(path, framework="pt", device="cpu") as standard_reader:
        if set(standard_reader.keys()) != set(header):
            raise ValueError("Safetensors parser disagrees with output keys")
    layers = conversion_plan["layers"]
    last_update = 0.
    with TensorReader(path) as reader:
        def tiles(key, shape):
            """Read output tensors in bounded validation slices."""
            for start, stop in row_intervals(shape):
                cancelled()
                yield reader.get_tensor(key, start, stop)

        for index, entry in enumerate(layers):
            cancelled()
            now = time.monotonic()
            if now - last_update >= .5:
                emit({"event": "progress", "phase": f"Validating checkpoint ({index}/{len(layers)} tensors)",
                      "fraction": .97 + .02 * index / len(layers)})
                last_update = now
            name, shape = entry["name"], entry["shape"]
            expected.add(name)
            if entry["action"] in ("preserve", "cast"):
                if header[name]["shape"] != shape or header[name]["dtype"] != entry.get("output_dtype", entry["dtype"]):
                    raise ValueError(f"Exported tensor changed structure: {name}")
                if conversion_plan["request"]["format"] == "repack":
                    if reader.payload_digest(name, cancelled) != entry["sha256"]:
                        raise ValueError(f"Repack payload mismatch: {name}")
                if entry["action"] == "cast" and any(not torch.isfinite(value).all() for value in tiles(name, shape)):
                    raise ValueError(f"Non-finite output tensor: {name}")
                continue
            module = name.removesuffix("weight")
            config_key = module + "comfy_quant"
            expected.add(config_key)
            config_tensor = reader.get_tensor(config_key)
            if config_tensor.dtype != torch.uint8 or config_tensor.ndim != 1:
                raise ValueError("Configuration must be a uint8 vector")
            config = json.loads(bytes(config_tensor.tolist()).decode("utf-8"))
            format = entry.get("format", conversion_plan["request"]["format"])
            if config != quantization_config(format, entry.get("convrot_group_size") or 256, entry.get("quant_group") or 16):
                raise ValueError(f"Configuration mismatch: {config_key}")
            for suffix, spec in storage_contract(format, shape, entry.get("group_scale_dtype") or "F32", entry.get("quant_group") or 16).items():
                key = name + suffix
                expected.add(key)
                if header.get(key, {}).get("shape") != spec["shape"] or header.get(key, {}).get("dtype") != spec["dtype"]:
                    raise ValueError(f"Invalid storage shape or dtype: {key}")
                if not suffix and spec["dtype"] in ("I8", "U8"):
                    continue
                for value in tiles(key, spec["shape"]):
                    numeric = value.float()
                    if not torch.isfinite(numeric).all():
                        raise ValueError(f"Non-finite output tensor: {key}")
                    if suffix == "_codebook":
                        if not (value[1:] > value[:-1]).all() or not torch.equal(value, -value.flip(0)):
                            raise ValueError(f"Invalid symmetric codebook: {key}")
                    elif suffix:
                        if format == "mxfp8" and (value == 255).any():
                            raise ValueError(f"Invalid E8M0 scale encoding: {key}")
                        if (numeric < 0).any() or (suffix == "_scale_2" and not (numeric > 0).all()):
                            raise ValueError(f"Invalid scale: {key}")
    if set(header) != expected:
        raise ValueError("Unexpected or missing output tensors")


def convert(request, emit=noop, cancelled=noop, work_dir=None):
    """Convert the requested source and publish the validated checkpoint atomically."""
    from .huggingface import Acquisition, local_lease
    if not request.allow_experimental:
        raise ValueError("Explicit experimental opt-in required until whole-model validation is recorded")
    if request.source_kind == "huggingface":
        optimization_settings(request, (), probe=True)
        output = Path(request.output).resolve()
        if output.suffix != ".safetensors" or not output.parent.is_dir():
            raise ValueError("Output requires an existing directory and .safetensors suffix")
        if output.exists() or (request.save_report and Path(str(output) + ".report.json").exists()):
            raise FileExistsError("Output or report already exists; no source downloaded")
        with Acquisition(request, emit, cancelled) as acquisition:
            prepared = acquisition.prepare()
            # Download occupies the first 20 percent; conversion stays monotonic.
            def progress(event):
                """Map local conversion progress into the remote-source job range."""
                if event.get("event") == "progress":
                    event = {**event, "fraction": .2 + .8 * event.get("fraction", 0)}
                emit(event)
            report = _convert_local(prepared, progress, cancelled, work_dir, defer_report=True)
            try:
                emit({"event": "progress", "phase": "Finishing source cache cleanup", "fraction": .99})
                report["source_cleanup"] = acquisition.cleanup_success()
            except Exception as error:
                report["status"] = "failed"
                report["source_cleanup"] = str(error)
                failure = RuntimeError(f"Validated checkpoint saved at {prepared.output}, but source cleanup failed: {error}. Inspect the retained source before retrying cleanup.")
                failure.conversion_report = report
                raise failure from None
            if prepared.save_report:
                _save_report(report, work_dir, emit)
            return report
    with local_lease(request.source):
        return _convert_local(request, emit, cancelled, work_dir)


def _split_requests(request):
    """Derive two independent conversions sharing one acquired source."""
    output = Path(request.output).resolve()
    patch = output.with_name(output.stem + "-vision.safetensors")
    vision = replace(request, output=str(patch), removal_mode="vision", profile="universal",
                     format=request.vision_format, optimization_mode="standard", calibration="",
                     precision_policy="uniform", layer_rules="", preserve_patterns="", keep_first_blocks=0,
                     keep_last_blocks=0, dynamic_convrot=False, convrot_group_size=256, save_report=False)
    return replace(request, removal_mode="text_only"), vision


def _convert_split(request, emit, cancelled, work_dir, defer_report):
    """Validate both outputs privately before publishing either without replacement."""
    identities = {}
    preview = _plan_local(request, probe=False, identities=identities)
    text, vision = _split_requests(request)
    parent = Path(text.output).resolve().parent
    with tempfile.TemporaryDirectory(dir=work_dir or parent, prefix=".split-") as directory:
        reports = []
        paths = []
        for index, part in enumerate((vision, text)):
            def progress(event):
                """Keep progress monotonic across the two passes."""
                if event.get("event") == "progress":
                    event = {**event, "fraction": (index + event["fraction"]) / 2}
                emit(event)

            _check_sources(identities, identities)
            staged = Path(directory) / Path(part.output).name
            report = _convert_local(replace(part, output=str(staged)), progress, cancelled, defer_report=True)
            report["plan"]["request"]["output"] = str(Path(part.output).resolve())
            reports.append(report)
            paths.append((staged, Path(part.output).resolve()))
        _check_sources(identities, identities)
        cancelled()
        os.link(*paths[0])
        try:
            os.link(*paths[1])
        except OSError as error:
            raise OSError(f"Vision patch saved at {vision.output}, text publication failed: {error}") from error
    patch, report = reports
    report["plan"]["request"]["removal_mode"] = "split"
    report["plan"]["estimated_payload_bytes"] = preview["estimated_payload_bytes"]
    report["vision_patch"] = patch
    report["plan"]["policy_warnings"].append(preview["policy_warnings"][-1])
    report["output_bytes"] += patch["output_bytes"]
    report["elapsed_seconds"] += patch["elapsed_seconds"]
    if request.save_report and not defer_report:
        _save_report(report, work_dir, emit)
    return report


def _convert_local(request, emit=noop, cancelled=noop, work_dir=None, defer_report=False):
    """Run a local conversion from canonical rows through validated publication."""
    import torch
    if not request.allow_experimental:
        raise ValueError("Explicit experimental opt-in required until whole-model validation is recorded")
    if request.removal_mode == "split":
        return _convert_split(request, emit, cancelled, work_dir, defer_report)
    started = time.monotonic()
    request = Request(**asdict(request))
    emit({"event": "progress", "phase": "Checking model and available formats", "fraction": 0})
    source_stats = {}
    conversion_plan = _plan_local(request, identities=source_stats, emit=emit, cancelled=cancelled)
    _check_sources(source_stats, source_stats)
    request = Request(**conversion_plan["request"])
    emit({"event": "progress", "phase": f"Using {request.device.upper()} · {conversion_plan['policy_selection']['label']}", "fraction": 0})
    emit({"event": "prepared", "device": request.device, "profile": request.profile,
          "profile_label": conversion_plan["policy_selection"]["label"],
          "format": request.format, "export_engine": conversion_plan["export_engine"],
          "precision_policy": request.precision_policy, "format_counts": conversion_plan["format_counts"],
          "policy_warnings": conversion_plan["policy_warnings"],
          "protection_settings": conversion_plan["protection_settings"],
          "convrot_selection": conversion_plan["convrot_selection"],
          "optimization_selection": conversion_plan["optimization_selection"],
          "quantize": sum(e["action"] == "quantize" for e in conversion_plan["layers"]),
          "cast": sum(e["action"] == "cast" for e in conversion_plan["layers"]),
          "preserve": sum(e["action"] == "preserve" for e in conversion_plan["layers"])})
    required_disk = conversion_plan["estimated_payload_bytes"] * 2 + 16 * 1024 * 1024
    free_disk = shutil.disk_usage(Path(request.output).resolve().parent).free
    if free_disk < required_disk:
        raise OSError(errno.ENOSPC, f"Not enough free disk space. Approximately {required_disk / 1024**3:.2f} GiB required; {free_disk / 1024**3:.2f} GiB available.")
    cancelled()
    report = {"status": "running", "plan": conversion_plan, "layers": [], "fallbacks": [],
              "validation": {"structural": False, "model_loader": False, "generation": False}}
    if request.optimization_mode == "gptq":
        from .calibration import inspect_activations, source_digest
        emit({"event": "progress", "phase": "Verify GPTQ calibration and source weights", "fraction": 0})
        calibration_path = Path(request.calibration)
        calibration_stat = calibration_path.stat()
        calibration_identity = calibration_stat.st_size, calibration_stat.st_mtime_ns
        activation_specs, expected_digest = inspect_activations(calibration_path, conversion_plan["layers"])
        if expected_digest != source_digest(conversion_plan["layers"], cancelled):
            raise ValueError("GPTQ activations were captured for different source weights.")

        def check_calibration():
            """Verify that the activation file still has its original identity."""
            stat = calibration_path.stat()
            if (stat.st_size, stat.st_mtime_ns) != calibration_identity:
                raise ValueError("GPTQ activation file changed during conversion.")

    writer = StreamWriter(request.output, work_dir=work_dir, metadata=conversion_plan["source_metadata"])
    total_bytes = sum(e["data_offsets"][1] - e["data_offsets"][0] for e in conversion_plan["layers"])
    completed_bytes = 0
    stage = "read"
    try:
        for index, entry in enumerate(conversion_plan["layers"]):
            cancelled()
            stage = "read"
            last_step_event = 0.
            def checkpoint(operation):
                """Check cancellation and emit throttled tensor progress."""
                nonlocal last_step_event
                cancelled()
                if operation.startswith(("Thorough learned rounding", "GPTQ column compensation")):
                    now = time.monotonic()
                    if now - last_step_event < .25:
                        return
                    last_step_event = now
                emit({"event": "tensor", "name": entry["name"], "shape": entry["shape"], "operation": operation})
            def optimization_progress(fraction, phase):
                """Translate layer optimization progress into job progress."""
                size = entry["data_offsets"][1] - entry["data_offsets"][0]
                emit({"event": "progress", "phase": phase,
                      "fraction": .85 * (completed_bytes + fraction * size) / max(total_bytes, 1),
                      "completed": index, "total": len(conversion_plan["layers"]), "name": entry["name"]})
            checkpoint("Read source tensor")
            _check_sources(source_stats, input_files(entry))
            with CanonicalReader(entry, source_stats) as reader:
                mse = None
                layer_format = entry["format"]
                optimization_report = None
                def read_rows(start, stop):
                    """Read a bounded row range from the current canonical tensor."""
                    return reader.get_tensor(entry['name'], start, stop)

                if entry["action"] == "quantize" and request.optimization_mode != "standard":
                    stage = "quantize"
                    samples = None
                    if request.optimization_mode == "gptq":
                        check_calibration()
                        checkpoint("Read captured GPTQ activations")
                        with TensorReader(calibration_path, activation_specs) as activation_reader:
                            samples = activation_reader.get_tensor(entry["name"])
                    def report_optimization(event):
                        """Forward optimizer metrics through the worker event stream."""
                        return emit({**event, 'event': 'optimization'})

                    result, mse, optimization_report = quantize_optimized(
                        read_rows, entry["shape"], entry["name"], layer_format, request.device,
                        conversion_plan["optimization_selection"], checkpoint,
                        group=entry.get("convrot_group_size") or 256, progress=optimization_progress,
                        quant_group=entry.get("quant_group") or 16, group_scale_dtype=entry.get("group_scale_dtype") or "F32",
                        calibration=samples,
                        observe=report_optimization)
                    del samples
                    for reason, count in optimization_report["fallbacks"].items():
                        report["fallbacks"].append({"name": entry["name"], "reason": reason, "occurrences": count})
                elif entry["action"] == "quantize" and layer_format == "nvfp4":
                    stage = "quantize"
                    result, mse = quantize_nvfp4_tiled(
                        read_rows,
                        entry["shape"], entry["name"], request.device, checkpoint)
                elif entry["action"] == "quantize":
                    stage = "quantize"
                    result, mse = quantize_tiled(
                        read_rows,
                        entry["shape"], entry["name"], layer_format, request.device, checkpoint,
                        convrot_group_size=entry.get("convrot_group_size") or 256,
                        quant_group=entry.get("quant_group") or 16, group_scale_dtype=entry.get("group_scale_dtype") or "F32")
                if request.format == "repack":
                    stage = "write"
                    entry["sha256"] = writer.copy_raw(entry, source_stats, cancelled)
                elif entry["action"] == "quantize":
                    stage = "write"
                    for name, value in result.items():
                        checkpoint("Write quantized tensors")
                        writer.add(name, value)
                    del result, value
                else:
                    def output_tiles():
                        """Read, check and optionally cast one bounded row interval."""
                        nonlocal stage
                        for first, last in row_intervals(entry["shape"]):
                            stage = "read"
                            checkpoint("Check source values")
                            tensor = reader.get_tensor(entry["name"], first, last)
                            if not torch.isfinite(tensor).all():
                                raise ValueError(f"Non-finite source tensor: {entry['name']}")
                            if entry["action"] == "cast":
                                stage = "cast"
                                checkpoint(f"Cast tensor to {request.format.upper()}")
                                tensor = tensor.to(torch.bfloat16 if entry["output_dtype"] == "BF16" else torch.float16)
                                if not torch.isfinite(tensor).all():
                                    raise ValueError(f"Non-finite {request.format.upper()} output (dtype overflow): {entry['name']}. Choose a wider output dtype; no checkpoint was published.")
                            stage = "write"
                            checkpoint("Write cast tensor" if entry["action"] == "cast" else "Write preserved tensor")
                            yield tensor
                            del tensor

                    writer.add_tiles(entry["name"], entry["shape"], output_tiles())
            report["layers"].append({"name": entry["name"], "action": entry["action"], "format": entry["format"],
                                     "group_scale_dtype": entry.get("group_scale_dtype"),
                                     "convrot_group_size": entry.get("convrot_group_size"),
                                     "reason": entry["reason"], "final_weight_mse": mse,
                                     "optimization": optimization_report})
            completed_bytes += entry["data_offsets"][1] - entry["data_offsets"][0]
            phase = "Converting weights"
            if request.format == "repack":
                phase = "Repacking tensors"
            elif request.format in UNQUANTIZED_FORMATS:
                phase = "Saving original-precision tensors" if request.format == "original" else f"Saving {request.format.upper()} tensors"
            emit({"event": "progress", "phase": phase, "fraction": 0.85 * completed_bytes / max(total_bytes, 1),
                  "completed": index + 1, "total": len(conversion_plan["layers"]), "name": entry["name"]})
        _check_sources(source_stats, source_stats)
        if request.optimization_mode == "gptq":
            check_calibration()
        stage = "validate_and_publish"
        def verify_export(path):
            """Validate the staged checkpoint against the conversion plan."""
            return validate_output(path, conversion_plan, cancelled=cancelled, emit=emit)

        writer.finish(verify_export, cancelled, emit)
    except Exception as error:
        report["status"] = "failed_or_cancelled"
        report["counts"] = {action: sum(e["action"] == action for e in report["layers"])
                            for action in ("quantize", "cast", "preserve")}
        report["counts"]["failed"] = int(stage in ("read", "quantize", "cast", "write") and type(error).__name__ != "Cancelled")
        report["counts"]["unprocessed"] = len(conversion_plan["layers"]) - len(report["layers"]) - report["counts"]["failed"]
        report["failure_stage"] = stage
        report["last_attempted_tensor"] = entry["name"] if "entry" in locals() else None
        report["error"] = f"{type(error).__name__}: {error}"
        error.conversion_report = report
        raise
    finally:
        writer.close()
    report.update(status="completed", elapsed_seconds=time.monotonic() - started,
                  output_bytes=Path(request.output).stat().st_size)
    report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(request.device) if request.device.startswith("cuda") else None
    report["validation"]["structural"] = True
    if request.format == "repack":
        report["validation"]["payload_sha256"] = True
    report["counts"] = {action: sum(e["action"] == action for e in report["layers"])
                        for action in ("quantize", "cast", "preserve")}
    report["counts"]["failed"] = 0
    optimized = [e["optimization"] for e in report["layers"] if e["optimization"]]
    report["optimization"] = {"mode": request.optimization_mode, "optimized_layers": len(optimized),
        "actual_steps": sum(e["actual_steps"] for e in optimized),
        "planned_steps": sum(e["planned_steps"] for e in optimized),
        "early_stopped_tiles": sum(e["early_stopped_tiles"] for e in optimized),
        "elapsed_seconds": sum(e["elapsed_seconds"] for e in optimized),
        "fallbacks": len(report["fallbacks"]),
        "improved_weight_mse_layers": sum(e["final_weight_mse"] < e["baseline_weight_mse"] for e in optimized),
        "improved_objective_layers": sum(e["final_objective"] < e["balanced_objective"] for e in optimized)}
    if not request.save_report or defer_report:
        return report
    return _save_report(report, work_dir, emit)


def _save_report(report, work_dir, emit):
    """Keep the saved checkpoint visible when its separate report fails."""
    try:
        emit({"event": "progress", "phase": "Saving JSON report", "fraction": .99})
        return _publish_report(report, work_dir)
    except Exception as error:
        report.update(status="failed", failure_stage="report_publication")
        output = report["plan"]["request"]["output"]
        failure = RuntimeError(f"Validated checkpoint saved at {output}, but report publication failed: {error}")
        failure.conversion_report = report
        raise failure from None


def _publish_report(report, work_dir=None):
    """Publish the conversion report without overwriting an existing report."""
    report_path = Path(report["plan"]["request"]["output"] + ".report.json")
    # Report publication is a separate transaction. Any failure remains an error,
    # even though the already validated checkpoint may have been published.
    with tempfile.TemporaryDirectory(prefix=".converter-report-", dir=work_dir or report_path.parent) as folder:
        pending = Path(folder) / "report.json"
        with pending.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(pending, report_path)
    return report
