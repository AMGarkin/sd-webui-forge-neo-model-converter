"""Calibrate an unmodified Forge Neo denoiser on short text-to-image trajectories."""

from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path

from .capture import capture_activations
from .forge_calibration import deferred_verifier, matching_projections, release_capture_models
from .layouts import inspect_canonical


def selected_checkpoint():
    """Return the checkpoint currently selected in Forge, without loading it."""
    from modules.sd_models import model_data

    info = model_data.forge_loading_parameters.get("checkpoint_info")
    if not getattr(info, "filename", None):
        raise ValueError("Select the original diffusion checkpoint in Forge first.")
    return Path(info.filename).resolve(strict=True)


def diffusion_key(name):
    """Match standalone diffusion weights under Forge's supported wrapper prefixes."""
    for prefix in ("model.diffusion_model.", "diffusion_model.", "net."):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _probe_outputs(modules, reference, replay, seed, cancelled):
    """Measure relative denoiser response to a seeded perturbation of one projection at a time."""
    import torch

    scores = {}
    reference = reference.float().clone()
    energy = reference.square().mean().clamp_min(1e-20)
    for index, (name, module) in enumerate(modules.items()):
        cancelled()
        if diffusion_key(name).startswith("llm_adapter."):
            continue
        generator = torch.Generator().manual_seed(seed + index)
        observed = False

        def perturb(layer, args, output):
            """Inject five percent RMS noise without changing weights or the global RNG."""
            nonlocal observed
            observed = True
            noise = torch.randn(output.shape, generator=generator, dtype=torch.float32, device="cpu").to(output.device)
            return (output.float() + noise * (.05 * output.float().square().mean().sqrt())).to(output.dtype)

        with module.register_forward_hook(perturb):
            changed = replay()
        if observed:
            gain = ((changed.float() - reference).square().mean() / (energy * .05**2)).item()
            if not math.isfinite(gain):
                raise ValueError(f"Non-finite denoiser sensitivity at {name}")
            scores[name] = gain
        if index % 10 == 0:
            print(f"[Model Converter] Denoiser sensitivity {index + 1}/{len(modules)}", flush=True)
    return scores


def capture_trajectory(source, output, network, examples, sigmas, initialize, predict, *, seed,
                       provenance, cancelled, rows=2048, adapter=None, verify_deferred=None, measure=False):
    """Stream evenly budgeted Euler steps through the verified activation recorder."""
    import torch

    if (sigmas.ndim != 1 or not 3 <= len(sigmas) <= 65 or sigmas[-1] != 0
            or not torch.isfinite(sigmas).all() or not (sigmas[:-1] > sigmas[1:]).all()):
        raise ValueError("Expected 2–64 descending positive noise levels followed by zero")
    steps = len(sigmas) - 1
    if not 1 <= len(examples) <= 64 or steps * len(examples) > rows:
        raise ValueError("Reduce prompts or steps to fit the activation row budget.")
    tensors, _, _ = inspect_canonical(source)
    modules = matching_projections([network], tensors, normalize=diffusion_key)
    adapter_weights = {name: spec for name, spec in tensors.items()
                       if diffusion_key(name).startswith("llm_adapter.") and name not in modules}
    if adapter_weights and adapter is not None:
        modules.update(matching_projections([adapter], adapter_weights,
                       normalize=lambda name: diffusion_key(name).removeprefix("llm_adapter.")))
    if adapter_weights:
        provenance = {**provenance, "anima_adapter": adapter is not None}
    metadata = {**provenance, "target": "diffusion", "sampler": "Euler", "steps": steps,
                "sigmas": sigmas.tolist(), "count": len(examples), "seed": seed,
                "sample_sha256": hashlib.sha256(json.dumps(examples, ensure_ascii=False).encode()).hexdigest()}
    latent = None
    probing = False
    sensitivity = {} if measure else None
    if measure:
        metadata["sensitivity_probe"] = {"prompt_index": 0, "step_index": steps // 2, "relative_rms": .05}

    def advance(index):
        """Keep only the current latent and reset the hook quota at each noise level."""
        nonlocal latent, probing
        prompt, step = divmod(index, steps)
        if step == 0:
            latent = initialize(examples[prompt], seed + prompt, sigmas[:1])
        sigma = sigmas[step:step + 1]
        denoised = predict(latent, sigma, prompt, step)
        if denoised.shape != latent.shape:
            raise ValueError("Unexpected denoiser output shape")
        if measure and prompt == 0 and step == steps // 2:
            probing = True
            try:
                sensitivity.update(_probe_outputs(modules, denoised,
                    lambda: predict(latent.clone(), sigma, prompt, step), seed, cancelled))
            finally:
                probing = False
        latent = latent + (latent - denoised) * ((sigmas[step + 1] - sigma) / sigma)
        if not torch.isfinite(latent).all():
            raise ValueError(f"Non-finite latent at prompt {prompt + 1}, step {step + 1}")

    with ExitStack() as stack:
        # Forge's fused FP16 helper otherwise bypasses Linear.forward and its hooks.
        for module in modules.values():
            if "_full_precision_mm" in vars(module):
                stack.callback(setattr, module, "_full_precision_mm", module._full_precision_mm)
            else:
                stack.callback(delattr, module, "_full_precision_mm")
            module._full_precision_mm = True
        result = capture_activations(source, output, modules, range(len(examples) * steps), advance,
                                     rows=rows, provenance=metadata, cancelled=cancelled, verify_deferred=verify_deferred,
                                     recording=lambda: not probing, sensitivity=sensitivity)
    return {**result, "examples": metadata}


def capture_loaded_diffusion(source, output, prompts, *, provenance=None, steps=8, size=512,
                             cfg=1., seed=42, prompt_limit=4, measure=False):
    """Use Forge's loaded conditioner, predictor, Simple schedule and memory manager."""
    import torch
    from backend.sampling.condition import compile_conditions
    from backend.sampling.sampling_function import sampling_cleanup, sampling_function_inner, sampling_prepare
    from modules import shared
    from modules.call_queue import queue_lock
    from modules.prompt_parser import SdConditioning
    from modules.sd_models import forge_model_reload
    from modules.sd_schedulers import simple_scheduler

    if (type(steps) is not int or not 2 <= steps <= 64 or type(size) is not int or size not in (256, 512, 768, 1024)
            or type(prompt_limit) is not int or not 1 <= prompt_limit <= 32
            or type(seed) is not int or not 0 <= seed < 2**32
            or type(cfg) not in (float, int) or not math.isfinite(cfg) or not 1 <= cfg <= 20):
        raise ValueError("Invalid diffusion calibration steps, resolution, prompt count, seed or CFG.")
    examples = list(dict.fromkeys(line.strip() for line in prompts if line.strip()))[:prompt_limit]
    if not examples or any(len(text) > 4096 for text in examples):
        raise ValueError("Enter representative prompts of at most 4096 characters each.")
    metadata = {**(provenance or {"kind": "manual_prompts"}), "resolution": size, "cfg": cfg,
                "scheduler": "Simple", "negative_prompt": "empty"}
    if "row_indices" in metadata:
        metadata["row_indices"] = metadata["row_indices"][:len(examples)]
    source = Path(source).resolve(strict=True)
    state = shared.state
    with queue_lock, torch.inference_mode(), ExitStack() as stack:
        if source != selected_checkpoint():
            raise ValueError("Select the same original checkpoint in Forge and as the local converter source.")
        state.begin("Diffusion GPTQ capture")
        stack.callback(state.end)
        loaded, _ = forge_model_reload()
        if Path(loaded.sd_checkpoint_info.filename).resolve() != source:
            raise ValueError("Loaded checkpoint does not match the selected source.")
        if loaded.is_inpaint or loaded.ref_latents or loaded.ini_latent is not None:
            raise ValueError("Use a text-to-image workflow without image references or inpainting.")
        previous = loaded.forge_objects
        stack.callback(setattr, loaded, "forge_objects", previous)
        loaded.forge_objects = loaded.forge_objects_original.shallow_copy()
        unet = loaded.forge_objects.unet
        clip = loaded.forge_objects.clip
        stack.callback(release_capture_models, unet, getattr(clip, "patcher", None))
        qwen = getattr(getattr(clip, "cond_stage_model", None), "qwen3_06b", None)
        adapter = getattr(getattr(qwen, "transformer", None), "llm_adapter", None)
        if unet.has_online_lora() or unet.controlnet_linked_list is not None:
            raise ValueError("Remove LoRA and ControlNet patches before calibration.")
        predictor = unet.model.predictor
        sigmas = simple_scheduler(steps, None, None, predictor, shared.device)
        vae = loaded.forge_objects.vae
        ratio = vae.upscale_ratio if isinstance(vae.upscale_ratio, int) else 8
        shape = (1, vae.latent_channels, *((1,) if loaded.is_wan else ()), size // ratio, size // ratio)
        state.job_count = len(examples)
        state.sampling_steps = steps
        conditioning = negative = None
        prepared = False

        def cancelled():
            """Abort capture before publication when Forge interrupts the job."""
            if state.interrupted or state.skipped or state.stopping_generation:
                raise RuntimeError("Diffusion GPTQ capture interrupted.")

        def initialize(text, sample_seed, sigma):
            """Encode one prompt and create its reproducible starting noise."""
            nonlocal conditioning, negative, prepared
            if prepared:
                prepared = False
                sampling_cleanup(unet)
            prompt = SdConditioning([text], width=size, height=size)
            conditioning = compile_conditions(loaded.get_learned_conditioning(prompt))
            if cfg != 1 or unet.model_options.get("disable_cfg1_optimization"):
                empty = SdConditioning([""], is_negative_prompt=True, width=size, height=size)
                negative = compile_conditions(loaded.get_learned_conditioning(empty))
            noise = torch.randn(shape, generator=torch.Generator().manual_seed(sample_seed)).to(shared.device)
            prepared = True
            sampling_prepare(unet, noise)
            return predictor.noise_scaling(sigma, noise, torch.zeros_like(noise))

        def predict(x, sigma, prompt, step):
            """Run Forge conditioning and CFG at the requested noise level."""
            state.job_no, state.sampling_step = prompt, step
            return sampling_function_inner(unet.model, x, sigma, negative, conditioning, cfg,
                                           unet.model_options.copy(), seed + prompt)

        try:
            return capture_trajectory(source, output, unet.model.diffusion_model, examples, sigmas,
                                      initialize, predict, seed=seed, provenance=metadata, cancelled=cancelled,
                                      adapter=adapter, verify_deferred=deferred_verifier(unet, getattr(clip, "patcher", None)),
                                      measure=measure)
        finally:
            conditioning = negative = None
            if prepared:
                sampling_cleanup(unet)
