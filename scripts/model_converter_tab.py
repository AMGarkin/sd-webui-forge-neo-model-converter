"""Forge Neo model discovery and a simple conversion interface."""

import json
from copy import copy
from pathlib import Path
from uuid import uuid4

import gradio as gr
from gradio.processing_utils import save_bytes_to_cache
from modules import script_callbacks
from modules.paths_internal import models_path, script_path
from modules.ui_components import ToolButton

from model_converter.core import Request
from model_converter.calibration_prompts import DEFAULT_DATASET, EXAMPLE_SOURCES, calibration_examples
from model_converter.removal import PRESETS, removal_options, savings_table
from model_converter.formats import UNQUANTIZED_FORMATS
from model_converter.optimization import GPTQ_FORMATS, MODE_CHOICES, OPTIMIZER_CHOICES, THOROUGH_FORMATS
from model_converter.console import log_console
from model_converter.diagnostics import exception_message
from model_converter.jobs import Jobs
from model_converter.job_storage import cleanup_stale_jobs
from model_converter.paths import clean_path, resolve_source
from model_converter.profiles import profile_description, resolve_detected_profile, qwen3vl_identity, ministral_identity, gemma2_label, gemma2_prefix, bonsai_source
from model_converter.policies import PRECISION_CHOICES
from model_converter.profile_registry import model_profile_choices, canonical_ui_profile, profile_label
from model_converter.references import ReferenceProtection
from model_converter.io import inspect
from model_converter.layouts import inspect_canonical
from model_converter.huggingface import inventory as hf_inventory, provenance, remote_headers
from model_converter.ui_helpers import (FORMAT_CHOICES, discover_models, model_folders, files_in_folder,
                                        choice_value, inventory_path, selected_model_source, output_path, hf_output_path, progress_html,
                                        report_summary, status_text, summary)


jobs = Jobs()
HF_CACHE = Path(models_path) / "ModelConverterSources"
SOURCE_CHOICES = [("Local disk", "local"), ("Hugging Face", "huggingface")]


def host_directories():
    """Collect host model directories for each accepted source category."""
    roots = {}
    try:
        from modules import shared
        options = shared.cmd_opts
        for category, attr in (("Stable-diffusion", "ckpt_dir"), ("text_encoder", "text_encoder_dir")):
            configured = list(getattr(options, attr + "s", []) or [])
            if getattr(options, attr, None):
                configured.insert(0, getattr(options, attr))
            if configured:
                roots[category] = configured
    except (ImportError, AttributeError):
        pass
    return roots


def host_roots():
    # Forge supports multiple search roots. Use the first explicitly configured
    # directory as an automatic destination, and inventory every configured root.
    """Return the default host directory for each model category."""
    return {category: paths[0] for category, paths in host_directories().items()}


def model_roots():
    """Collect server-configured roots for discovery and manual source selection."""
    roots = [Path(base) / category for base in (models_path, Path(script_path) / "models")
             for category in ("Stable-diffusion", "text_encoder")]
    return [*roots, HF_CACHE, *(path for paths in host_directories().values() for path in paths)]


def model_choices():
    """Discover the local models available in the Forge tab."""
    return discover_models(model_roots())


def local_source(value, folder):
    """Authorize a local source against Forge's inventory and active modules."""
    models = model_choices()
    try:
        from modules.sd_models import model_data
    except ImportError:
        pass
    else:
        for path in model_data.forge_loading_parameters.get("additional_modules", ()):
            path = Path(path).resolve()
            if path.suffix in (".safetensors", ".bin"):
                models.append((f"Forge/{path.parent.name}/{path.name}", str(path)))
    return selected_model_source(value, folder, models, script_path, roots=[models_path, *model_roots()])


def host_temp_dir():
    """Return the host-owned parent for temporary conversion jobs."""
    try:
        from modules import shared
        value = clean_path(shared.opts.temp_dir)
    except (ImportError, AttributeError):
        return None
    return resolve_source(value, script_path) if value else None


def cleanup_host_jobs():
    """Remove abandoned temporary job data from previous sessions."""
    try:
        from modules import shared
        enabled = shared.opts.clean_temp_dir_at_start
    except (ImportError, AttributeError):
        return
    directory = host_temp_dir()
    if enabled and directory:
        for warning in cleanup_stale_jobs(directory):
            log_console("Warning", warning)


def build_tab():
    """Build the Forge tab and register its UI callbacks."""
    cleanup_host_jobs()
    inventory = model_choices()
    folders = model_folders(inventory)
    initial_folder = folders[0][1] if folders else None
    with gr.Blocks() as panel:
        with gr.Row(equal_height=False, elem_id="model_converter_main"):
            with gr.Column(scale=1, min_width=320, elem_id="model_converter_inputs"):
                # Forge UiLoadsave validates dropdown/radio defaults against labels.
                source_kind = gr.Radio(choices=[label for label, _ in SOURCE_CHOICES],
                                       value="Local disk", label="Source")
                with gr.Group() as local_inputs:
                    with gr.Row():
                        folder = gr.Dropdown(choices=folders, value=initial_folder, label="Model folder", scale=8)
                        refresh = ToolButton(value="\U0001f504", elem_id="model_converter_refresh",
                                             tooltip="Refresh model folders and files")
                    source = gr.Dropdown(choices=files_in_folder(inventory, initial_folder), allow_custom_value=True,
                                         label="Source model file", value=None,
                                         info="Select weights or paste a full path under Forge models or a configured model directory.")
                with gr.Group(visible=False) as hf_inputs:
                    hf_repo = gr.Textbox(label="Hugging Face repository", placeholder="OpenMOSS-Team/MOSS-Image-SFT")
                    hf_revision = gr.Textbox(label="Revision (optional)", placeholder="main, tag or immutable commit")
                    hf_list = gr.Button("List repository components")
                    hf_component = gr.Dropdown(choices=[], label="Component folder", value=None)
                    hf_set = gr.Dropdown(choices=[], label="Weight set / dtype variant", value=None)
                    hf_keep = gr.Checkbox(value=True, label="Keep downloaded source files after conversion",
                        info="Complete sources remain reusable from Local disk, including offline. Failed/partial downloads are preserved for retry.")
                    hf_status = gr.Markdown("Only the chosen weight set and its config/index metadata will be downloaded.")
                hf_catalog = gr.State({})
                format = gr.Dropdown(choices=[label for label, _ in FORMAT_CHOICES], value="FP8 e4m3fn", label="Output format",
                    info="BF16/FP16 cast all floating tensors, including norms and biases, on CPU. Non-floating buffers stay unchanged. These exports use Standard without quantization or layer protections. FP16 overflow fails explicitly.")
                optimization_mode = gr.Dropdown(choices=[label for label, _ in MODE_CHOICES], value="Standard", label="Optimization",
                    info="Standard: direct conversion. Balanced: scale search. Thorough: learned rounding. GPTQ: calibrated rounding for text encoders and diffusion models.")
                removal_source = gr.State(None)
                with gr.Accordion("Component removal", visible=False) as removal_panel:
                    removal_mode = gr.Dropdown(choices=[label for label, _ in PRESETS], value="Automatic",
                        label="Component removal", info="Automatic keeps vision and removes supported generation heads, Gemma audio inputs or T5 decoders before conversion in every format. Choose Full model to retain all components.")
                    vision_format = gr.Dropdown(choices=["repack", "bf16", "fp16", "int8_convrot"],
                        value="repack", visible=False, label="Separate MOSS Vision Patch format",
                        info="Split only. Writes a second file ending in -vision.safetensors. Use Repack for packed sources.")
                    with gr.Group(visible=False) as custom_removal:
                        remove_components = gr.CheckboxGroup(choices=[], value=[], label="Remove components")
                        remove_patterns = gr.Textbox(label="Remove tensor patterns", lines=3, placeholder="model.visual.*",
                            info="One case-sensitive glob per line. Repack uses source names. Other modes use canonical names. Removal overrides protections and can break loading.")
                    savings = gr.Markdown()
                    gr.Markdown("Repack copies retained tensor bytes on CPU. "
                                "Use Diagnostic details to preview the excluded tensors and size.")
                gr.Markdown("Local outputs are saved beside the source. HF outputs use the host's diffusion/text-encoder model folder. "
                            "Sources and existing outputs are never overwritten.")
            with gr.Column(scale=1, min_width=320, elem_id="model_converter_run"):
                with gr.Row():
                    start = gr.Button("Quantize model", variant="primary", scale=4, min_width=180)
                    cancel = gr.Button("Cancel", scale=1, min_width=90)
                progress = gr.HTML(value=progress_html(show_status=False), elem_id="model_converter_progress")
                status = gr.Textbox(label="Status", value="Ready", lines=1, max_lines=2, interactive=False)
                result = gr.Textbox(label="Result", lines=2, interactive=False)
        state = gr.State("")
        with gr.Group(visible=False) as calibration_options:
            capture_target = gr.Radio(["Text encoder", "Diffusion model"], value="Text encoder", label="Calibration target",
                info="Select the same original in Forge and as the local source. Use VAE / Text Encoder for text or Checkpoint for diffusion.")
            with gr.Group(visible=False) as diffusion_controls:
                gr.Markdown("Runs short Euler / Simple text-to-image trajectories in Forge without decoding images. "
                            "Use an unmodified checkpoint and matching encoder and VAE. Forge Interrupt stops capture.")
                with gr.Row():
                    diffusion_steps = gr.Slider(2, 64, value=8, step=1, label="Denoising steps")
                    diffusion_limit = gr.Slider(1, 32, value=4, step=1, label="Maximum prompts")
                    diffusion_size = gr.Dropdown(["256", "512", "768", "1024"], value="512", label="Square resolution")
                with gr.Row():
                    diffusion_cfg = gr.Slider(1, 20, value=1, step=.1, label="Calibration CFG")
                    diffusion_seed = gr.Number(value=42, precision=0, label="Calibration seed")
                measure_sensitivity = gr.Checkbox(value=False, label="Measure denoiser sensitivity during capture",
                    info="Slow. Replays one middle step of the first prompt once per projection. Can add hundreds of model passes.")
                adaptive = gr.Checkbox(value=False, label="Adaptive precision (W4A8 ConvRot)",
                    info="Select W4A8 ConvRot, a regular profile and fixed ConvRot 256. Preview measures W4/W5/W6/INT8 errors on captured inputs and allocates precision under the budget.")
                allocation_budget = gr.Slider(0, 100, value=35, step=1, label="Extra precision budget (%)",
                    info="0% keeps the W4A8 payload limit. 100% allows the size of INT8 ConvRot. Scales and protected tensors are included.",
                    visible=False)
                def show_budget(enabled):
                    """Show the budget only while adaptive allocation is active."""
                    return gr.update(visible=enabled)

                adaptive.change(show_budget, adaptive, allocation_budget, queue=False)
            damping = gr.Number(value=1., minimum=.01, maximum=100, label="GPTQ damping (%)",
                info="Regularization relative to the mean covariance diagonal. Applied at conversion time.")
            with gr.Row():
                use_forge_encoder = gr.Button("Use Forge encoder as source", size="sm")
                example_source = gr.Dropdown(choices=[label for label, _ in EXAMPLE_SOURCES], value=EXAMPLE_SOURCES[0][0],
                                            label="Calibration examples")
            calibration_dataset = gr.Textbox(label="Public Hugging Face dataset", value=DEFAULT_DATASET, visible=False,
                info="Uses up to 32 text excerpts from Data Studio. Accepts a dataset page, viewer URL, or dataset ID.")
            calibration_prompts = gr.Textbox(label="Calibration prompts", lines=3, visible=False,
                info="One representative prompt per line.")
            with gr.Row():
                capture = gr.Button("Capture activations", size="sm")
                capture_status = gr.Textbox(label="Calibration status", interactive=False)
            with gr.Accordion("Reuse a captured activation file", open=False):
                calibration = gr.Textbox(label="GPTQ activation file", placeholder="Path to a captured .safetensors file",
                    info="A new capture fills this path automatically.")
        with gr.Accordion("Advanced options", open=False):
            output = gr.Textbox(label="Output path (optional)", placeholder="Folder or filename.safetensors; empty = automatic",
                info="A .safetensors filename selects a file; an existing folder, a path ending in / or \\, or a name without an extension selects a folder (created if needed). Relative folders use the Forge root; bare filenames are saved beside the source. Folder outputs get an automatic model/format filename.")
            device = gr.Dropdown(choices=["Automatic", "GPU (CUDA)", "CPU"],
                                 value="Automatic", label="Conversion device", allow_custom_value=True)
            with gr.Row():
                quant_group = gr.Dropdown(choices=["16", "32", "64"], value="16", label="W3–W6 weight group size",
                    info="Independent of rotation. Mixed profiles select their own scale groups.")
                convrot_group_size = gr.Dropdown(choices=["4", "16", "64", "256", "1024"], value="256",
                    label="ConvRot group size", info="INT8 ConvRot and INT4 ConvRot only. With Dynamic on, this is the minimum group size.")
                dynamic_convrot = gr.Checkbox(value=False, label="Dynamic ConvRot groups",
                    info="Choose the largest compatible group per layer, from the selected minimum up to 1024. Use minimum 64 or 16 to include narrower widths. Grouped W3A8/W4A8/W5A8/W6A8 use 256.")
            with gr.Accordion("Thorough optimization settings", open=False):
                optimization_optimizer = gr.Dropdown(choices=["AdamW", "Prodigy", "Prodigy + SPEED"],
                    value="Prodigy", label="Learned-rounding optimizer",
                    info="AdamW uses Torch. Both Prodigy options require version 2.0.1. SPEED changes step-size estimation and may increase conversion time.")
                # Gradio 4.40 omits None from initial props; Number then starts at zero.
                optimization_steps = gr.Number(value=0, minimum=0, maximum=4000, precision=0,
                    label="Maximum learned steps per tile",
                    info="0 or empty = automatic: 2000 steps for either optimizer. A positive number overrides the default.")
                optimization_seed = gr.Number(value=0, minimum=0, maximum=4294967295, precision=0, label="Optimization seed")
                optimization_early_stop = gr.Checkbox(value=True, label="Early stopping",
                    info="Stop a block when the best accepted quantized objective stops improving enough. Keeps the best accepted result; does not prove a global optimum.")
                optimization_patience = gr.Number(value=100, minimum=25, maximum=4000, precision=0,
                    label="Early-stop patience (steps)")
                optimization_min_gain = gr.Number(value=.1, minimum=0, maximum=99.9,
                    label="Early-stop minimum improvement (%)",
                    info="Cumulative relative improvement needed to reset patience. Checks every 25 steps after at least 100 steps; exact reconstruction can stop immediately.")
                gr.Markdown("AdamW is configured automatically: learning rate 0.05, betas (0.9, 0.99), weight decay 0, epsilon 1e-8. "
                            "These settings apply to rounding logits, not model training.")
                gr.Markdown("Thorough uses a bounded SVD objective derived from source weights, without prompt/image calibration. "
                            "It retains the best accepted discrete candidate and permits at most 5% higher weight MSE than Balanced. "
                            "Thorough is available for all quantized formats.")
            with gr.Row():
                with gr.Column(min_width=320):
                    profile = gr.Dropdown(choices=model_profile_choices(),
                                          value="auto", label="Conversion policy", elem_id="model_converter_policy")
                    profile_help = gr.Markdown(profile_description("auto"))
                with gr.Column(min_width=320):
                    precision_policy = gr.Dropdown(choices=[label for label, _ in PRECISION_CHOICES],
                        value=PRECISION_CHOICES[0][0], label="Attention precision")
                    gr.Markdown("Mixed presets change attention storage only. Fused attention/MLP projections use one format for the entire tensor. "
                                "Other eligible layers use the format selected above.")
            with gr.Accordion("Layer protection and profile rules", open=False):
                protect_layers = gr.Checkbox(value=True, label="Enable layer protections",
                    info="Turn off to bypass all preservation rules: comfy-model-tools, CTQ/Star/native rules, lookup tables, small matrices, custom keep rules and packed dimension probes. This can reduce quality or break target loading. Tensor-type and format-dimension requirements still apply.")
                protect_general = gr.Checkbox(value=True, label="General sensitive-layer protection",
                    info="Use general comfy-model-tools criteria and CTQ common exclusions.")
                protect_model = gr.Checkbox(value=True, label="Model-specific layer protection",
                    info="Use the selected model's combined CTQ, Star and native protection rules.")
                profile_formats = gr.Checkbox(value=False, label="Use profile format overrides", interactive=False,
                    info="Allow per-layer formats. For Qwen VLM or Text encoder, supported Qwen3.5 9B and Qwen3-VL 4B sources use Star rules including INT8 ConvRot embeddings and all language blocks.")
                pruned_protection = gr.Checkbox(value=False, label="Extra protection for pruned models", interactive=False,
                    info="Available only when this profile defines extra rules and model-specific protection is enabled. This does not prune weights.")
                gr.Markdown("The master switch overrides all layer preservation rules below. "
                            "Only supported floating-point 2-D weights with valid format dimensions can be quantized. "
                            "Input widths must fit the selected ConvRot group. INT4 also requires a multiple of 64. Grouped W3A8/W4A8/W5A8/W6A8 use rotation group 256. "
                            "Biases, norms and convolutions keep their source dtypes; quantization scales can be FP32.")
            with gr.Row():
                first_blocks = gr.Number(value=0, minimum=0, maximum=10000, precision=0,
                                         label="Keep first blocks in original precision (per stack)")
                last_blocks = gr.Number(value=0, minimum=0, maximum=10000, precision=0,
                                        label="Keep last blocks in original precision (per stack)")
            with gr.Accordion("Custom layer rules (optional)", open=False):
                preserve_patterns = gr.Textbox(label="Keep layers in original precision", lines=3,
                                               placeholder="One full tensor-name glob per line, e.g. *.mlp.down_proj.weight")
                layer_rules = gr.Textbox(label="Layer format overrides (JSON)", lines=4,
                                         placeholder='[{"pattern": "*.self_attn.k_proj.weight", "format": "int8_convrot"}]')
                gr.Markdown("Patterns match full tensor names (case sensitive); `*` matches any characters. "
                            "JSON rules use `pattern` and `format` (a filename suffix or canonical format ID, or `preserve`). "
                            "CTQ/Star model protection, general safety, keep patterns and boundary blocks take precedence; otherwise the first matching rule wins. "
                            "Unmatched rules are reported in the preview/result. Rules cannot enable protected or non-linear weights.")
            save_report = gr.Checkbox(value=False, label="Save detailed JSON report beside the checkpoint")
            gr.Markdown("The protection switches control preservation of embeddings and sensitive layers, including matching CTQ and Star rules. "
                        "Tensor types and format dimensions always apply. "
                        "The target application must support comfy_quant for the converted modules.")
            with gr.Row():
                save_defaults = gr.Button("Save converter defaults", size="sm", scale=0, min_width=180)
                defaults_status = gr.Textbox(label="Settings save status", interactive=False, show_label=False,
                                            container=False, scale=1, lines=1)
            gr.Markdown("Save these settings as defaults in Forge's ui-config.json. You can also use Settings → Defaults. "
                        "The source model (local path or HF selection) and conversion policy are excluded; policy starts on automatic detection. "
                        "Saved defaults apply after restarting the UI.")
        with gr.Accordion("Diagnostic details", open=False):
            preview = gr.Button("Preview conversion (optional)")
            gr.Markdown("Preview shows the estimated file size and example layer choices. "
                        "Prepare the full JSON report to inspect every layer. "
                        "Time remaining is an estimate and includes writing and validation.")
            diagnostics = gr.Textbox(label="Technical details", lines=5, interactive=False)
            report = gr.JSON(label="Conversion summary / preview")
            prepare_report = gr.Button("Prepare full JSON report", interactive=False)
            report_file = gr.File(label="Full JSON report", interactive=False, visible=False)
        poll = gr.Timer(0.75, active=False)

        saved_components = [source_kind, hf_keep, format, optimization_mode, output, device,
                            convrot_group_size, dynamic_convrot, optimization_optimizer,
                            optimization_steps, optimization_seed, optimization_early_stop, optimization_patience,
                            optimization_min_gain, precision_policy, protect_layers, protect_general, protect_model,
                            profile_formats, pruned_protection, first_blocks, last_blocks, preserve_patterns,
                            layer_rules, save_report]
        for component in (folder, source, hf_repo, hf_revision, hf_component, hf_set, profile,
                          status, result, diagnostics, defaults_status, calibration, calibration_prompts, capture_status,
                          capture_target, diffusion_steps, diffusion_limit, diffusion_size, diffusion_cfg, diffusion_seed, damping,
                          adaptive, allocation_budget, measure_sensitivity,
                          example_source, calibration_dataset, removal_mode, remove_components, remove_patterns, vision_format, quant_group):
            component.do_not_save_to_config = True

        def save_converter_defaults(*values):
            """Persist converter preferences to the host UI configuration."""
            try:
                from modules import shared
                defaults = copy(shared.demo.ui_loadsave)
                selected = dict(zip(saved_components, values))
                defaults.component_mapping = {path: component for path, component in defaults.component_mapping.items()
                                              if component in selected}
                if len(defaults.component_mapping) != len(saved_components):
                    raise ValueError("Forge's UI defaults registry is incomplete. Restart the UI and try again.")
                message = defaults.ui_apply(*(selected[component] for component in defaults.component_mapping.values()))
                return message + " Saved defaults apply after restarting the UI."
            except Exception as error:
                message = "Could not save converter defaults: " + exception_message(error)
                log_console("Error", message)
                return message

        save_defaults.click(save_converter_defaults, saved_components, defaults_status, queue=False)

        def launch(selected_folder, src, dst, fmt, dev, selected_profile, write_report, previous,
                   selected_precision="uniform", first=0, last=0, keep_patterns="", overrides="", pruned=False,
                   general=True, model=True, formats=False, kind="local", repo="", revision="", component=None,
                   weight_set=None, keep=True, catalog=None, protections=True, rotation_group=256, dynamic_rotation=False,
                   optimization="standard", optimizer="prodigy", steps=None, seed=0,
                   early_stop=True, patience=100, min_gain=.1, activation_file="", damping_percent=1.,
                   calibration_target="Text encoder", allocate=False, budget=35, inspected_source=None, removal="auto", components=None, patterns="", weight_group="16", patch_format="repack", command="convert"):
            """Validate a UI request and start its conversion or preview worker."""
            if previous:
                try:
                    active = jobs.snapshot(previous)
                except KeyError:
                    active = None
                if active and not active["done"]:
                    message = "A conversion is already running. Cancel it or wait for it to finish."
                    log_console("Warning", message)
                    return (previous, progress_html(active, show_status=False), message, gr.skip(), gr.skip(),
                            gr.update(interactive=False), gr.update(interactive=False), status_text(active),
                            gr.update(active=True), gr.skip(), gr.skip())
                jobs.release(previous)
            launch_attempted = False
            try:
                fmt = choice_value(FORMAT_CHOICES, fmt)
                kind = choice_value(SOURCE_CHOICES, kind)
                selected_precision = choice_value(PRECISION_CHOICES, selected_precision)
                optimization = choice_value(MODE_CHOICES, optimization)
                speed = optimizer == "Prodigy + SPEED"
                optimizer = "prodigy" if speed else choice_value(OPTIMIZER_CHOICES, optimizer)
                origin = None
                hf_fields = {}
                if kind == "huggingface":
                    if not catalog or catalog.get("repo") != repo.strip() or catalog.get("requested_revision") != (revision.strip() or "main"):
                        raise ValueError("List the repository components for the current repository/revision first.")
                    if component is None or not weight_set:
                        raise ValueError("Choose a component folder and weight set first.")
                    origin = {"repo": repo.strip(), "component": "" if component == "." else component}
                    hf_fields = dict(source_kind=kind, hf_repo=repo.strip(), hf_revision=catalog["commit"],
                                     hf_component=origin["component"], hf_set=weight_set,
                                     hf_cache_dir=str(HF_CACHE.resolve()), hf_keep=keep)
                    src = repo.strip()
                else:
                    if not src or not clean_path(src):
                        raise ValueError("Select a model or paste its file path first.")
                    src = local_source(src, selected_folder)
                    origin = provenance(src)
                identity = (kind, src, catalog["commit"], component, weight_set) if kind == "huggingface" else (kind, src)
                if choice_value(PRESETS, removal) != "auto" and inspected_source != identity:
                    raise ValueError("Source changed. Wait for component detection and select removal settings again.")
                percent = float(budget) if allocate and optimization == "gptq" and calibration_target == "Diffusion model" else None
                suffix = fmt if percent is None else f"adaptive_convrot_{percent:g}pct"
                target = (hf_output_path(origin, suffix, models_path, dst, write_report, base_dir=script_path, roots=host_roots())
                          if origin else output_path(src, suffix, dst, write_report, base_dir=script_path))
                if kind == "local" and clean_path(dst):
                    target = output_path(src, suffix, dst, write_report, base_dir=script_path)
                # Only automatic host routes are created; an explicit path keeps
                # the existing requirement that its parent already exists.
                if origin and not clean_path(dst):
                    Path(target).parent.mkdir(parents=True, exist_ok=True)
                launch_attempted = True
                job_id = jobs.start(Request(src, target, fmt, dev, canonical_ui_profile(selected_profile),
                                            allow_experimental=True, save_report=write_report,
                                            precision_policy=selected_precision, keep_first_blocks=first,
                                            keep_last_blocks=last, preserve_patterns=keep_patterns or "",
                                            layer_rules=overrides or "", pruned_protection=pruned,
                                            protect_general=general, protect_model=model, use_profile_formats=formats,
                                            quant_group=int(weight_group), vision_format=patch_format,
                                            removal_mode=choice_value(PRESETS, removal),
                                            remove_components=tuple(components or ()), remove_patterns=patterns or "",
                                            protect_layers=protections,
                                            convrot_group_size=int(rotation_group), dynamic_convrot=dynamic_rotation,
                                            optimization_mode=optimization, optimization_optimizer=optimizer,
                                            optimization_use_speed=speed, optimization_steps=None if steps in (None, 0) else int(steps), optimization_seed=int(seed),
                                            optimization_early_stop=early_stop, optimization_patience=int(patience),
                                            optimization_min_delta=float(min_gain) / 100,
                                            gptq_damping=float(damping_percent) / 100 if optimization == "gptq" else .01,
                                            allocation_percent=percent,
                                            calibration=(str((Path(script_path) / clean_path(activation_file)).resolve())
                                                         if optimization == "gptq" and clean_path(activation_file) else ""),
                                            source_provenance=origin, **hf_fields), command, temp_dir=host_temp_dir())
            except Exception as error:
                message = exception_message(error)
                if not launch_attempted:
                    log_console("Error", message)
                # Gradio 4.40 prints tracebacks even for gr.Error. Return a UI
                # failure state for expected input/startup errors instead.
                return ("", progress_html({"status": "failed", "done": True, "message": message}, show_status=False),
                        message, "", None, gr.update(interactive=True), gr.update(interactive=True), "Could not start conversion",
                        gr.update(active=False), gr.update(interactive=False), gr.update(value=None, visible=False))
            return (job_id, progress_html({"phase": "Starting conversion", "status": "running"}, show_status=False), "", "", None,
                    gr.update(interactive=False), gr.update(interactive=False), "Starting conversion",
                    gr.update(active=True), gr.update(interactive=False), gr.update(value=None, visible=False))

        def monitor(job_id):
            """Poll the worker and update the status and result controls."""
            if not job_id:
                return {poll: gr.update(active=False)}
            try:
                snapshot = jobs.snapshot(job_id)
            except KeyError:
                return {poll: gr.update(active=False), start: gr.update(interactive=True),
                        preview: gr.update(interactive=True), prepare_report: gr.update(interactive=False),
                        status: "Job expired. Only the eight most recent completed jobs are retained."}
            progress_view = progress_html(snapshot, show_status=False)
            if not snapshot["done"]:
                return {progress: progress_view, status: status_text(snapshot)}
            details = snapshot.get("diagnostics", "")
            if snapshot.get("exit_code"):
                details = f"Process exit code: {snapshot['exit_code']}\n" + details
            return {progress: progress_view, result: summary(snapshot), diagnostics: details,
                    report: report_summary(snapshot["report"]), start: gr.update(interactive=True),
                    preview: gr.update(interactive=True), status: status_text(snapshot), poll: gr.update(active=False),
                    prepare_report: gr.update(interactive=bool(snapshot["report"]))}

        def download_report(job_id):
            """Expose the completed report for download."""
            try:
                snapshot = jobs.snapshot(job_id)
            except KeyError:
                message = ("No conversion report is available in this session. "
                           "If you just updated or restarted Forge, refresh this page and try again.")
                log_console("Warning", message)
                gr.Warning(message)
                return gr.skip()
            if not snapshot["done"] or snapshot["report"] is None:
                gr.Warning("The conversion report is unavailable.")
                return gr.skip()
            try:
                data = json.dumps(snapshot["report"], indent=2).encode("utf-8")
                path = save_bytes_to_cache(data, "model-converter-report.json", report_file.GRADIO_CACHE)
                return gr.update(value=path, visible=True)
            except (OSError, ValueError) as error:
                message = "Could not prepare the JSON report: " + exception_message(error)
                log_console("Error", message)
                gr.Warning(message)
                return gr.skip()

        inputs = [folder, source, output, format, device, profile, save_report, state,
                  precision_policy, first_blocks, last_blocks, preserve_patterns, layer_rules, pruned_protection,
                  protect_general, protect_model, profile_formats, source_kind, hf_repo, hf_revision,
                  hf_component, hf_set, hf_keep, hf_catalog, protect_layers, convrot_group_size, dynamic_convrot,
                  optimization_mode, optimization_optimizer, optimization_steps, optimization_seed,
                  optimization_early_stop, optimization_patience, optimization_min_gain, calibration, damping,
                  capture_target, adaptive, allocation_budget,
                  removal_source, removal_mode, remove_components, remove_patterns, quant_group, vision_format]
        monitor_outputs = [progress, result, diagnostics, report, start, preview, status, poll, prepare_report, report_file]
        for button, command in ((preview, "plan"), (start, "convert")):
            def launch_command(*args, cmd=command):
                """Start the preview or conversion bound to this button."""
                return launch(*args, command=cmd)

            button.click(launch_command, inputs, [state, *monitor_outputs],
                         queue=False, show_progress="hidden")
        poll.tick(monitor, state, monitor_outputs, queue=False, show_progress="hidden")
        prepare_report.click(download_report, state, report_file, queue=False, show_progress="hidden")

        def stop(job_id):
            """Request cancellation of the current worker."""
            if job_id:
                jobs.cancel(job_id)

        cancel.click(stop, state, [], queue=False)

        def select_folder(selected_folder):
            """Update the available source files for the selected folder."""
            choices = model_choices()
            selected_folder = inventory_path(selected_folder, model_folders(choices), script_path)
            return gr.update(choices=files_in_folder(choices, selected_folder), value=None)

        def refresh_models(selected_folder, selected_file):
            """Refresh local source choices from the host model directories."""
            models = model_choices()
            choices = model_folders(models)
            selected_folder = inventory_path(selected_folder, choices, script_path)
            if selected_folder is None:
                selected_folder = choices[0][1] if choices else None
            files = files_in_folder(models, selected_folder)
            if selected_file not in {path for _, path in files}:
                selected_file = None
            return gr.update(choices=choices, value=selected_folder), gr.update(choices=files, value=selected_file)

        folder.input(select_folder, folder, source, queue=False)
        header_cache = gr.State({})

        def component_headers(kind, selected_folder, src, repo, revision, component, weight_set, catalog, cache):
            """Read the selected local or pinned remote header without acquiring weights."""
            kind = choice_value(SOURCE_CHOICES, kind)
            if kind == "huggingface":
                if (not catalog or catalog.get("repo") != repo.strip()
                        or catalog.get("requested_revision") != (revision.strip() or "main")
                        or component is None or not weight_set):
                    return None
                identity = (kind, repo.strip(), catalog["commit"], component, weight_set)
                cached = cache.get("selection") if cache is not None else None
                if cached and cached[0] == identity:
                    tensors = cached[1]
                else:
                    tensors = remote_headers(catalog, "" if component == "." else component, weight_set)
                    if cache is not None:
                        cache["selection"] = (identity, tensors)
                return identity, tensors, {"repo": repo.strip()}, weight_set
            if src:
                src = local_source(src, selected_folder)
                return (kind, src), inspect(src, repack=True), provenance(src), src
            return None

        header_errors = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError)

        def refresh_removal(kind, selected_folder, src, repo="", revision="", component=None,
                            weight_set=None, catalog=None, cache=None):
            """Reset all source-bound choices and show only effective removal options."""
            modes, components, advanced = (), [], False
            identity, estimate = None, ""
            try:
                selection = component_headers(kind, selected_folder, src, repo, revision, component,
                                              weight_set, catalog, cache)
                if selection:
                    identity, tensors, origin, name = selection
                    modes, components, advanced = removal_options(tensors)
                    if len(modes) > 1 and not advanced:
                        estimate = savings_table(tensors, modes[0], origin=origin, source=name, modes=modes)
            except header_errors:
                return (gr.update(visible=True, open=True, label="Component inspection"),
                        gr.update(visible=False, value="Automatic", choices=["Automatic"]),
                        gr.update(value=[], choices=[], visible=False), "", gr.update(visible=False),
                        gr.update(value="repack", visible=False),
                        "Component estimate unavailable. Preview the source for details.", None)
            labels = [label for label, key in PRESETS if key in modes] or ["Automatic"]
            return (gr.update(visible=len(modes) > 1, open=not advanced,
                              label="Advanced component removal" if advanced else "Encoder components"),
                    gr.update(visible=len(modes) > 1, choices=labels, value=labels[0]),
                    gr.update(choices=components, value=[], visible=bool(components)),
                    "", gr.update(visible=False), gr.update(visible=False, value="repack"), estimate, identity)

        def update_savings(kind, selected_folder, src, mode, components, patterns,
                           repo="", revision="", component=None, weight_set=None, catalog=None, cache=None):
            """Compare retained bytes after a user changes removal settings."""
            try:
                selection = component_headers(kind, selected_folder, src, repo, revision, component,
                                              weight_set, catalog, cache)
                if not selection:
                    return ""
                _, tensors, origin, name = selection
                mode = choice_value(PRESETS, mode)
                modes, _, advanced = removal_options(tensors)
                if mode not in modes or (advanced and mode != "custom"):
                    return ""
                return savings_table(tensors, mode, components or (), patterns or "", origin=origin, source=name, modes=modes)
            except header_errors:
                return "Component estimate unavailable. Preview the source for details."

        sources = [source_kind, folder, source, hf_repo, hf_revision, hf_component, hf_set]
        gr.on(triggers=[control.change for control in sources],
              fn=refresh_removal, inputs=[*sources, hf_catalog, header_cache],
              outputs=[removal_panel, removal_mode, remove_components, remove_patterns, custom_removal,
                       vision_format, savings, removal_source], trigger_mode="always_last", show_progress="hidden")
        settings = [removal_mode, remove_components, remove_patterns]
        gr.on(triggers=[control.input for control in settings], fn=update_savings,
              inputs=[*sources[:3], *settings, *sources[3:], hf_catalog, header_cache], outputs=savings,
              trigger_mode="always_last", show_progress="hidden")

        def show_custom_removal(mode):
            """Expose manual removal controls only for the custom preset."""
            return gr.update(visible=choice_value(PRESETS, mode) == "custom")
        removal_mode.input(show_custom_removal, removal_mode, custom_removal, queue=False)

        def show_patch_format(mode):
            """Expose the independent patch format for paired MOSS exports."""
            return gr.update(visible=choice_value(PRESETS, mode) == "split")

        removal_mode.input(show_patch_format, removal_mode, vision_format, queue=False)

        def update_start(fmt):
            """Update the job controls after a start attempt."""
            if choice_value(FORMAT_CHOICES, fmt) == "repack":
                return gr.update(value="Repack model")
            return gr.update(value="Save model" if choice_value(FORMAT_CHOICES, fmt) in UNQUANTIZED_FORMATS else "Quantize model")
        format.change(update_start, format, start, queue=False)
        panel.load(update_start, format, start, queue=False)
        def update_optimization(fmt, mode):
            """Adjust optimization controls for the selected mode and format."""
            fmt = choice_value(FORMAT_CHOICES, fmt)
            mode = choice_value(MODE_CHOICES, mode)
            supported = {"standard"}
            if fmt not in UNQUANTIZED_FORMATS:
                supported.add("balanced")
            if fmt in THOROUGH_FORMATS:
                supported.add("thorough")
            if fmt in GPTQ_FORMATS:
                supported.add("gptq")
            choices = [choice for choice in MODE_CHOICES if choice[1] in supported]
            # Reset an unavailable selection visibly when the output format changes.
            selected = next((label for label, value in choices if value == mode), "Standard")
            return gr.update(choices=[label for label, _ in choices], value=selected,
                             interactive=fmt not in UNQUANTIZED_FORMATS)
        format.change(update_optimization, [format, optimization_mode], optimization_mode, queue=False)
        panel.load(update_optimization, [format, optimization_mode], optimization_mode, queue=False)

        def show_calibration(fmt, mode):
            """Show the calibration inputs required by the selected mode."""
            return gr.update(visible=choice_value(FORMAT_CHOICES, fmt) in GPTQ_FORMATS and choice_value(MODE_CHOICES, mode) == "gptq")

        optimization_mode.change(show_calibration, [format, optimization_mode], calibration_options, queue=False)
        format.change(show_calibration, [format, optimization_mode], calibration_options, queue=False)
        panel.load(show_calibration, [format, optimization_mode], calibration_options, queue=False)

        def show_example_source(choice):
            """Show controls for the chosen calibration prompt source."""
            mode = choice_value(EXAMPLE_SOURCES, choice)
            return gr.update(visible=mode == "hf"), gr.update(visible=mode == "custom")

        example_source.change(show_example_source, example_source, [calibration_dataset, calibration_prompts], queue=False)

        def update_capture_target(target):
            """Switch host sources and clear stale activation paths."""
            diffusion = target == "Diffusion model"
            label = "Use Forge checkpoint as source" if diffusion else "Use Forge encoder as source"
            return gr.update(visible=diffusion), gr.update(value=label), "", ""

        capture_target.input(update_capture_target, capture_target,
                             [diffusion_controls, use_forge_encoder, calibration, capture_status], queue=False)

        def select_forge_encoder(kind, selected_folder, selected_source, target="Text encoder"):
            """Copy the selected Forge encoder or diffusion checkpoint into the source picker."""
            try:
                from model_converter.forge_calibration import selected_encoder_files
                if target == "Diffusion model":
                    from model_converter.forge_diffusion import selected_checkpoint
                    paths = [selected_checkpoint()]
                else:
                    paths = selected_encoder_files()
                if not paths:
                    raise ValueError("Select an original standalone text encoder in Forge's VAE / Text Encoder dropdown first.")
                models = model_choices()
                models.extend((f"Forge/{path.parent.name}/{path.name}", str(path)) for path in paths)
                current = None
                if choice_value(SOURCE_CHOICES, kind) == "local" and clean_path(selected_source):
                    try:
                        current = Path(selected_model_source(selected_source, selected_folder, models, script_path))
                    except (OSError, ValueError):
                        pass
                src = paths[0] if len(paths) == 1 else next((path for path in paths if path == current), None)
                if src is None:
                    raise ValueError("Forge has several original encoders selected. Pick the one to convert under Source model file. "
                                     f"Choices are {', '.join(path.name for path in paths)}.")
                directory = str(src.parent)
                return ("Local disk", gr.update(choices=model_folders(models), value=directory),
                        gr.update(choices=files_in_folder(models, directory), value=str(src)),
                        gr.skip() if src == current else "", f"Source selected from Forge. {src.name}")
            except Exception as error:
                return gr.skip(), gr.skip(), gr.skip(), gr.skip(), exception_message(error)

        use_forge_encoder.click(select_forge_encoder, [source_kind, folder, source, capture_target],
                                [source_kind, folder, source, calibration, capture_status], queue=False)

        def record_calibration(kind, selected_folder, selected_source, example_choice, dataset, prompts, job_id,
                               target="Text encoder", steps=8, limit=4, size="512", cfg=1., seed=42, measure=False):
            """Capture conditioning inputs and return the activation artifact path."""
            try:
                if choice_value(SOURCE_CHOICES, kind) != "local":
                    raise ValueError("Choose the original model on Local disk to capture from Forge.")
                try:
                    active = jobs.snapshot(job_id) if job_id else None
                except KeyError:
                    active = None
                if active and not active["done"]:
                    raise ValueError("Wait for the current conversion to finish before capturing activations.")
                src = Path(local_source(selected_source, selected_folder))
                examples, provenance = calibration_examples(choice_value(EXAMPLE_SOURCES, example_choice), dataset, prompts)
                from model_converter.forge_calibration import capture_loaded_encoder
                folder_path = Path(models_path) / "ModelConverterCalibration"
                folder_path.mkdir(parents=True, exist_ok=True)
                output = folder_path / (src.stem + f".{uuid4().hex[:8]}.gptq-activations.safetensors")
                if target == "Diffusion model":
                    from model_converter.forge_diffusion import capture_loaded_diffusion
                    result = capture_loaded_diffusion(src, output, examples, provenance=provenance,
                        steps=int(steps), prompt_limit=int(limit), size=int(size), cfg=cfg, seed=int(seed), measure=measure)
                else:
                    result = capture_loaded_encoder(src, output, examples, provenance=provenance)
                count = len(result["unobserved"])
                details = (f"{count} mapped projections were not exercised. Preview to check coverage."
                           if count else "Ready to preview or quantize.")
                samples = result["examples"]
                dataset_label = f" from {samples['dataset']}" if samples["kind"] == "huggingface_dataset" else ""
                if target == "Diffusion model":
                    details = f"{steps} steps per prompt. " + details
                return result["path"], f"Captured {result['captured']} projections using {samples['count']} examples{dataset_label}. {details}"
            except Exception as error:
                return "", exception_message(error)

        capture.click(record_calibration, [source_kind, folder, source, example_source, calibration_dataset, calibration_prompts, state,
                      capture_target, diffusion_steps, diffusion_limit, diffusion_size, diffusion_cfg, diffusion_seed, measure_sensitivity],
                      [calibration, capture_status], queue=False)
        refresh.click(refresh_models, [folder, source], [folder, source], queue=False)
        def update_source_kind(kind):
            """Switch source controls between local and Hugging Face inputs."""
            kind = choice_value(SOURCE_CHOICES, kind)
            return gr.update(visible=kind == "local"), gr.update(visible=kind == "huggingface")
        source_kind.change(update_source_kind, source_kind, [local_inputs, hf_inputs], queue=False)
        panel.load(update_source_kind, source_kind, [local_inputs, hf_inputs], queue=False)

        def list_hf_components(repo, revision):
            """Discover selectable components in the supplied Hugging Face source."""
            try:
                catalog = hf_inventory(repo.strip(), revision.strip(), HF_CACHE)
                folders = sorted({g["folder"] for g in catalog["sets"]})
                choices = [(f or "Repository root", f or ".") for f in folders]
                component = choices[0][1] if len(choices) == 1 else None
                sets = [(g["stem"], g["stem"]) for g in catalog["sets"] if g["folder"] == ("" if component == "." else component)]
                message = f"Commit `{catalog['commit']}`. " + ("Offline retained metadata. " if catalog["offline"] else "")
                message += "Choose a component and weight set; conversion checks space before downloading."
                log_console("Source", f"Listed {repo.strip()} at {catalog['commit'][:12]}: {len(folders)} components")
                return catalog, gr.update(choices=choices, value=component), gr.update(choices=sets, value=sets[0][1] if len(sets) == 1 else None), message
            except Exception as error:
                message = exception_message(error)
                log_console("Error", message)
                return {}, gr.update(choices=[], value=None), gr.update(choices=[], value=None), message

        def select_hf_component(component, catalog):
            """Apply the selected Hugging Face component to the conversion inputs."""
            folder = "" if component == "." else component
            sets = [(g["stem"], g["stem"]) for g in catalog.get("sets", []) if g["folder"] == folder]
            return gr.update(choices=sets, value=sets[0][1] if len(sets) == 1 else None)

        hf_list.click(list_hf_components, [hf_repo, hf_revision], [hf_catalog, hf_component, hf_set, hf_status])
        hf_component.input(select_hf_component, [hf_component, hf_catalog], hf_set, queue=False)
        def update_profile_options(selected_profile, selected_folder, src, general, model, formats, extra, kind="local", protections=True, fmt="float8_e4m3fn"):
            """Refresh the profile details for the selected input and output format."""
            selected_profile = canonical_ui_profile(selected_profile)
            kind = choice_value(SOURCE_CHOICES, kind)
            fmt = choice_value(FORMAT_CHOICES, fmt)
            if fmt == "repack":
                return ("Repack copies source tensor bytes and metadata on CPU. Only component removal applies.",
                        gr.update(interactive=False), gr.update(interactive=False))
            if fmt in UNQUANTIZED_FORMATS:
                description = ("Original precision export retains tensor dtypes and values." if fmt == "original" else
                               f"{fmt.upper()} export casts all floating tensors, including protected layers, norms and biases; non-floating buffers retain their dtypes and values. FP16 overflow fails without publishing output.")
                return (description + " Canonical layout adaptation still applies. Quantization policies and precision rules are inactive.",
                        gr.update(interactive=False), gr.update(interactive=False))
            general = bool(general and protections)
            model = bool(model and protections)
            protection_status = ("All layer protections are off. " if not protections else
                                 f"General protection: {'on' if general else 'off'}. Model-specific protection: {'on' if model else 'off'}. ")
            try:
                if selected_profile == "auto":
                    if kind == "huggingface":
                        return (protection_status + "Automatic policy is resolved from canonical keys after source acquisition. Select a model policy manually to enable optional rules before downloading. For Star Qwen overrides choose Qwen VLM text encoder.",
                                gr.update(interactive=False), gr.update(interactive=False))
                    if not src:
                        return ("Select a source model to show available profile rules.",
                                gr.update(interactive=False), gr.update(interactive=False))
                    actual = local_source(src, selected_folder)
                    tensors, _, layout = inspect_canonical(actual, detect=True)
                    origin = provenance(actual) or {}
                    selected_profile = resolve_detected_profile(layout["detected_profile"], fmt, origin.get("repo", ""))
                    if bonsai_source(tensors, origin.get("repo", ""), actual):
                        selected_profile = "star:Bonsai Image 4B"
                    identity = ministral_identity(tensors) or qwen3vl_identity(tensors)
                    if gemma2_prefix(tensors) is not None:
                        identity = {"label": gemma2_label(origin, actual)}
                else:
                    identity = None
                reference = ReferenceProtection(selected_profile, {})
            except (ValueError, OSError) as error:
                return ("Profile availability: " + exception_message(error),
                        gr.update(value=False, interactive=False), gr.update(value=False, interactive=False))
            extra_available = bool(model and reference.extra_available)
            format_available = bool(protections and reference.format_overrides_available)
            extra_status = "Available" if extra_available else "Not available for this profile" if model else "Model-specific protection is off"
            recipe_status = ("Off while layer protections are disabled" if not protections else
                             "On" if formats and format_available else
                             "Available; enable below to use it" if format_available else "No format overrides defined")
            label = (identity['label'] + ' · ' if identity else '') + profile_label(selected_profile)
            rules = (profile_description(selected_profile) if model else
                     "The identified profile's layer-preservation rules are not applied. Tensor types and format dimensions still apply.")
            description = (f"**{label}**: {protection_status}{rules}\n\n"
                           f"Extra protection: {extra_status}. Profile format recipe: {recipe_status}.")
            return (description, gr.update(value=bool(extra and extra_available), interactive=extra_available),
                    gr.update(value=bool(formats and format_available), interactive=format_available))

        control_inputs = [profile, folder, source, protect_general, protect_model, profile_formats, pruned_protection, source_kind, protect_layers, format]
        control_outputs = [profile_help, pruned_protection, profile_formats]
        profile.change(update_profile_options, control_inputs, control_outputs, queue=False)
        source.change(update_profile_options, control_inputs, control_outputs, queue=False)
        format.change(update_profile_options, control_inputs, control_outputs, queue=False)
        protect_model.input(update_profile_options, control_inputs, control_outputs, queue=False)
        protect_general.input(update_profile_options, control_inputs, control_outputs, queue=False)
        protect_layers.change(update_profile_options, control_inputs, control_outputs, queue=False)
        def update_protection_controls(enabled):
            """Update available profile protection and override controls."""
            return gr.update(interactive=enabled), gr.update(interactive=enabled)
        protect_layers.change(update_protection_controls, protect_layers, [protect_general, protect_model], queue=False)
        panel.load(update_protection_controls, protect_layers, [protect_general, protect_model], queue=False)
        source_kind.change(update_profile_options, control_inputs, control_outputs, queue=False)
        panel.load(update_profile_options, control_inputs, control_outputs, queue=False)
    return [(panel, "Model Converter", "model_converter")]


script_callbacks.on_ui_tabs(build_tab)
