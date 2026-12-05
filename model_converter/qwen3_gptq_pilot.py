"""Run a bounded, standalone Qwen3 4B / Z-Image calibration experiment."""

import argparse
from contextlib import ExitStack, closing
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

import torch
from transformers import AutoTokenizer, Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding

from .backend import versions
from .core import validate_output
from .devices import resolve_device
from .gptq_nvfp4 import decode, quantize_gptq
from .huggingface import local_lease
from .io import StreamWriter
from .layouts import CanonicalReader, input_files, inspect_canonical
from .optimization import DEFAULT_STEPS, quantize_optimized, validate_settings


PROJECTIONS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)
SHARED_INPUT = {"self_attn.k_proj": "self_attn.q_proj", "self_attn.v_proj": "self_attn.q_proj",
                "mlp.up_proj": "mlp.gate_proj"}
DEFAULT_TARGETS = ("0:self_attn.q_proj", "17:self_attn.o_proj", "34:mlp.down_proj")
MODES = ("balanced", "thorough", "gptq")
MAX_PROMPTS = 64
MAX_TOKENS = 256
TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"


def _load_prompts(path, tokenizer):
    """Load calibration and held-out prompt lists for the experiment."""
    path = Path(path)
    if path.stat().st_size > 512 * 1024:
        raise ValueError("Prompt JSON exceeds 512 KiB")
    raw = path.read_bytes()
    groups = json.loads(raw)
    if not isinstance(groups, dict) or set(groups) != {"calibration", "evaluation"}:
        raise ValueError("Prompt JSON requires calibration and evaluation lists")
    tokenized = []
    seen = set()
    for key in ("calibration", "evaluation"):
        prompts = groups[key]
        if not isinstance(prompts, list) or not 1 <= len(prompts) <= MAX_PROMPTS:
            raise ValueError(f"{key} requires 1–{MAX_PROMPTS} prompts")
        split = []
        for prompt in prompts:
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Invalid {key} prompt")
            ids = tuple(tokenizer.encode(TEMPLATE.format(prompt.strip()), add_special_tokens=False))
            if not 1 <= len(ids) <= MAX_TOKENS:
                raise ValueError(f"{key} prompt exceeds {MAX_TOKENS} tokens or is empty")
            if ids in seen:
                raise ValueError("Calibration and evaluation prompts must be distinct after tokenization")
            seen.add(ids)
            split.append(torch.tensor(ids, dtype=torch.long))
        tokenized.append(split)
    calibration, evaluation = tokenized
    return calibration, evaluation, hashlib.sha256(raw).hexdigest()


def _targets(values, depth):
    """Select the Qwen3 projections covered by the pilot."""
    result = {}
    for value in values:
        layer, _, projection = value.partition(":")
        if not layer.isdecimal() or projection not in PROJECTIONS or not 0 <= int(layer) < depth - 1:
            raise ValueError(f"Invalid conditioning projection: {value}")
        if int(layer) in result or len(result) == 3:
            raise ValueError("Select up to three projections, one per layer")
        result[int(layer)] = projection
    return result


def _read(tensors, name):
    """Read one tensor from the source checkpoint."""
    with CanonicalReader(tensors[name]) as reader:
        return reader.get_tensor(name)


def _blocks(config, tensors):
    """Build Qwen3 decoder blocks and verify the source weight shapes."""
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        blocks = [Qwen3DecoderLayer(config, index).eval() for index in range(config.num_hidden_layers)]
    expected = {"model.embed_tokens.weight": (config.vocab_size, config.hidden_size),
                "model.norm.weight": (config.hidden_size,)}
    for index, block in enumerate(blocks):
        expected.update({f"model.layers.{index}.{key}": tuple(value.shape)
                         for key, value in block.state_dict().items()})
    if "lm_head.weight" in tensors:
        expected["lm_head.weight"] = expected["model.embed_tokens.weight"]
    if set(expected) != set(tensors):
        raise ValueError(f"Expected a standalone Qwen3 checkpoint; missing {sorted(set(expected) - set(tensors))[:4]}, "
                         f"unexpected {sorted(set(tensors) - set(expected))[:4]}")
    for key, shape in expected.items():
        if list(shape) != tensors[key]["shape"] or tensors[key]["dtype"] != "BF16":
            raise ValueError(f"Expected BF16 Qwen3 tensor {key} with shape {shape}")
    return blocks


def _forward(block, inputs, rotary, device):
    """Run Qwen3 conditioning for a prompt batch."""
    outputs = []
    for hidden in inputs:
        hidden = hidden.to(device).unsqueeze(0)
        positions = torch.arange(hidden.shape[1], device=device).unsqueeze(0)
        output = block(hidden, position_ids=positions, position_embeddings=rotary(hidden, positions))
        if not torch.isfinite(output).all():
            raise FloatingPointError("Non-finite Qwen3 block output")
        outputs.append(output[0].cpu())
    return outputs


def _scores(reference, candidate):
    """Compare conditioning tensors with the original-precision reference."""
    squared_error = reference_energy = 0.
    per_prompt = []
    count = 0
    for original, changed in zip(reference, candidate, strict=True):
        original = original.float()
        error = (changed.float() - original).square().sum(dtype=torch.float64).item()
        per_prompt.append(error / original.numel())
        squared_error += error
        reference_energy += original.square().sum(dtype=torch.float64).item()
        count += original.numel()
    return {"mse": squared_error / count, "relative_rmse": (squared_error / max(reference_energy, 1e-30)) ** .5,
            "per_prompt_mse": per_prompt}


def _capture_inputs(block, targets, calibrating, reference, rotary, device):
    """Capture linear inputs from the selected Qwen3 layers."""
    inputs = {SHARED_INPUT.get(target, target): [] for target in targets}
    with ExitStack() as hooks:
        for projection, samples in inputs.items():
            def capture(_, args, collected=samples):
                """Collect inputs supplied to the current Qwen3 projection."""
                collected.append(args[0][0].cpu())

            handle = block.get_submodule(projection).register_forward_pre_hook(capture)
            hooks.callback(handle.remove)
        before = time.monotonic()
        next_calibration = _forward(block, calibrating, rotary, device)
        calibration_seconds = time.monotonic() - before
        before = time.monotonic()
        next_reference = _forward(block, reference, rotary, device)
        reference_seconds = time.monotonic() - before
    counts = len(calibrating), len(reference)
    for projection, samples in inputs.items():
        if len(samples) != sum(counts):
            raise ValueError(f"Unexpected number of input activations for {projection}")
        inputs[projection] = (torch.cat(samples[:counts[0]]), torch.cat(samples[counts[0]:]))
    return next_calibration, next_reference, inputs, calibration_seconds, reference_seconds


def _quantize_projection(weight, name, samples, device, thorough_steps, progress):
    """Quantize and evaluate one projection with the selected experiment mode."""
    states, baseline_reports, timings = {}, {}, {}
    for mode in ("balanced", "thorough"):
        progress(f"{mode.capitalize()} NVFP4: {name}")
        before = time.monotonic()
        options = dict(mode=mode, optimizer="adamw", use_speed=False, steps=thorough_steps, seed=0)
        with torch.inference_mode(False), torch.enable_grad():
            states[mode], _, report = quantize_optimized(
                lambda first, last: weight[first:last].clone(),
                weight.shape, name, "nvfp4", device, options)
        baseline_reports[mode] = {
            "weight_mse": report["final_weight_mse"], "fallbacks": report["fallbacks"],
            "actual_steps": report["actual_steps"],
        }
        timings[mode] = time.monotonic() - before
    progress(f"GPTQ on the NVFP4 grid: {name}")
    before = time.monotonic()
    states["gptq"], report = quantize_gptq(weight, states["balanced"], name, *samples)
    timings["gptq"] = time.monotonic() - before
    return states, {"projection": name, **report, "baselines": baseline_reports, "seconds": timings}


@torch.inference_mode()
def run_pilot(tensors, config, calibration, evaluation, targets, device, thorough_steps, progress, *,
              write_projection=None):
    """Run the Qwen3 calibration comparison and collect its measurements."""
    validate_settings("thorough", "adamw", False, thorough_steps, 0)
    targets = {index: (names,) if isinstance(names, str) else names for index, names in targets.items()}
    blocks = _blocks(config, tensors)
    rotary = Qwen3RotaryEmbedding(config, device=device)
    embedding = _read(tensors, "model.embed_tokens.weight")
    calibrating = [embedding[ids] for ids in calibration]
    reference = [embedding[ids] for ids in evaluation]
    del embedding
    candidates = {}
    selected = {}
    records = []
    replay = dict.fromkeys(("bf16", *MODES), 0.)
    final_calibration_layer = max(targets)
    conditioning_layer = len(blocks) - 2
    layer_count = max(conditioning_layer, final_calibration_layer) + 1
    calibration_seconds = 0.
    for index, block in enumerate(blocks[:layer_count]):
        progress(f"Qwen3 layer {index + 1}/{layer_count}")
        prefix = f"model.layers.{index}."
        block.load_state_dict({key: _read(tensors, prefix + key).to(device)
                               for key in block.state_dict()}, assign=True)
        projections = targets.get(index)
        if projections:
            next_calibration, next_reference, inputs, cal_time, ref_time = _capture_inputs(
                block, projections, calibrating, reference, rotary, device)
            calibration_seconds += cal_time
            replay["bf16"] += ref_time
            calibrating = next_calibration if index < final_calibration_layer else None
            block_states = {}
            for target in projections:
                name = prefix + target + ".weight"
                weight = block.get_submodule(target).weight
                states, report = _quantize_projection(
                    weight, name, inputs[SHARED_INPUT.get(target, target)], device, thorough_steps, progress)
                records.append(report)
                if write_projection is None:
                    selected[name] = states["gptq"]
                else:
                    for mode, state in states.items():
                        write_projection(mode, state)
                block_states[target] = states
            del inputs, weight, states
            if index <= conditioning_layer:
                for mode in MODES:
                    for target, states in block_states.items():
                        linear = block.get_submodule(target)
                        name = prefix + target + ".weight"
                        weight = decode(states[mode], name, linear.weight.shape, device, linear.weight.dtype)
                        linear.weight = torch.nn.Parameter(weight, requires_grad=False)
                    before = time.monotonic()
                    candidates[mode] = _forward(block, candidates.get(mode, reference), rotary, device)
                    replay[mode] += time.monotonic() - before
                del states, weight, linear
            del block_states
        else:
            if index < final_calibration_layer:
                before = time.monotonic()
                calibrating = _forward(block, calibrating, rotary, device)
                calibration_seconds += time.monotonic() - before
            before = time.monotonic()
            next_reference = _forward(block, reference, rotary, device)
            elapsed = time.monotonic() - before
            replay["bf16"] += elapsed
            for mode in MODES:
                if mode in candidates:
                    before = time.monotonic()
                    candidates[mode] = _forward(block, candidates[mode], rotary, device)
                    replay[mode] += time.monotonic() - before
                else:
                    replay[mode] += elapsed
        reference = next_reference
        if index == conditioning_layer:
            conditioning_scores = {mode: _scores(reference, candidates.get(mode, reference)) for mode in MODES}
        block.to("meta")
    return selected, {
        "projections": records,
        "held_out_conditioning": conditioning_scores,
        "replay_seconds": replay,
        "calibration_forward_seconds": calibration_seconds,
    }


def _export_plan(tensors, metadata, selected):
    """Build the checkpoint validation plan for quantized pilot layers."""
    return {
        "request": {"format": "nvfp4"}, "source_metadata": metadata,
        "layers": [{"name": name, **entry, "action": "quantize" if name in selected else "preserve"}
                   for name, entry in tensors.items()],
    }


def _export(output, tensors, metadata, selected):
    """Write and validate the pilot checkpoint."""
    plan = _export_plan(tensors, metadata, selected)
    writer = StreamWriter(output, metadata=metadata)
    try:
        for name in tensors:
            state = selected.get(name)
            if state is None:
                writer.add(name, _read(tensors, name))
            else:
                for key, value in state.items():
                    writer.add(key, value)
        writer.finish(lambda path: validate_output(path, plan), lambda: None)
    finally:
        writer.close()


def main():
    """Parse and run the standalone Qwen3 experiment command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="BF16 Z-Image Qwen3 4B safetensors file or shard index")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Local Z-Image tokenizer directory")
    parser.add_argument("--prompts", type=Path, required=True, help="JSON with calibration and evaluation lists")
    output_args = parser.add_mutually_exclusive_group()
    output_args.add_argument("--output", type=Path, help="Optional GPTQ NVFP4 checkpoint. Refuses existing files.")
    output_args.add_argument("--output-dir", type=Path, help="Write all three NVFP4 variants to an existing directory")
    parser.add_argument("--device", default="auto")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--projection", action="append", help="Layer:projection, repeat for up to three different layers")
    selection.add_argument("--full", action="store_true", help="Quantize all 252 eligible Qwen3 4B projections")
    parser.add_argument("--thorough-steps", type=int, default=DEFAULT_STEPS["adamw"])
    args = parser.parse_args()
    started = time.monotonic()
    config = Qwen3Config(vocab_size=151936, hidden_size=2560, intermediate_size=9728, num_hidden_layers=36,
                         num_attention_heads=32, num_key_value_heads=8, head_dim=128, rope_theta=1_000_000.,
                         rms_norm_eps=1e-6, attention_bias=False, use_cache=False)
    targets = ({index: PROJECTIONS for index in range(config.num_hidden_layers)} if args.full
               else _targets(args.projection or DEFAULT_TARGETS, config.num_hidden_layers))
    selected = {f"model.layers.{index}.{projection}.weight"
                for index, projections in targets.items()
                for projection in ((projections,) if isinstance(projections, str) else projections)}
    device = torch.device(resolve_device(args.device))
    if device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        torch.cuda.reset_peak_memory_stats(device)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer.resolve(strict=True), local_files_only=True)
    calibration, evaluation, digest = _load_prompts(args.prompts, tokenizer)
    if any(ids.max() >= config.vocab_size for ids in (*calibration, *evaluation)):
        raise ValueError("Tokenizer contains IDs outside the Qwen3 4B vocabulary")
    source = Path(args.source).resolve(strict=True)
    outputs = {"gptq": args.output.resolve()} if args.output else {}
    if args.output_dir:
        directory = args.output_dir.resolve()
        coverage = "full" if args.full else "pilot"
        outputs = {mode: directory / f"zimage-qwen3-4b-{mode}-nvfp4-{coverage}.safetensors" for mode in MODES}
    with local_lease(source), ExitStack() as stack:
        tensors, metadata, _ = inspect_canonical(source)
        for output in outputs.values():
            if output.suffix != ".safetensors" or not output.parent.is_dir():
                raise ValueError("Output requires an existing directory and .safetensors suffix")
            if output.exists() or any(str(output) in input_files(entry) for entry in tensors.values()):
                raise FileExistsError(output)

        def progress(message):
            """Report progress for the current comparison stage."""
            print(message, file=sys.stderr, flush=True)

        writers = {mode: stack.enter_context(closing(StreamWriter(output, metadata=metadata)))
                   for mode, output in outputs.items()}

        def write_projection(mode, state):
            """Write a quantized projection to the current experiment output."""
            if mode in writers:
                for name, value in state.items():
                    writers[mode].add(name, value)

        _, report = run_pilot(tensors, config, calibration, evaluation, targets, device, args.thorough_steps,
                              progress, write_projection=write_projection)
        if writers:
            plan = _export_plan(tensors, metadata, selected)
            for name in (name for name in tensors if name not in selected):
                value = _read(tensors, name)
                for writer in writers.values():
                    writer.add(name, value)
                del value
            for mode, writer in writers.items():
                progress(f"Validating and publishing {mode} NVFP4: {outputs[mode]}")
                writer.finish(lambda path: validate_output(path, plan), lambda: None)

    timings = {mode: sum(layer["seconds"][mode] for layer in report["projections"]) for mode in MODES}
    timings["gptq_with_balanced_and_calibration"] = timings["gptq"] + timings["balanced"] + report["calibration_forward_seconds"]
    report.update({
        "source": str(source), "output": str(outputs["gptq"]) if "gptq" in outputs else None, "device": str(device),
        "outputs": {mode: {"path": str(path), "bytes": path.stat().st_size} for mode, path in outputs.items()},
        "quantized_projections": len(selected), "preserved_tensors": len(tensors) - len(selected),
        "total_phase_seconds": timings,
        "versions": {**versions(), "transformers": version("transformers")},
        "validation": {"checkpoint_structure": bool(outputs), "target_loader": False, "generation": False},
        "prompt_sha256": digest, "tokenizer": str(args.tokenizer.resolve()), "thorough_step_budget": args.thorough_steps,
        "calibration_prompts": len(calibration), "calibration_tokens": sum(x.numel() for x in calibration),
        "held_out_prompts": len(evaluation), "held_out_tokens": sum(x.numel() for x in evaluation),
        "elapsed_seconds": time.monotonic() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
    })
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
