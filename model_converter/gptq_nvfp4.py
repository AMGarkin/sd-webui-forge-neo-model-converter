"""Experimental GPTQ rounding on the existing Kitchen NVFP4 storage grid."""

from . import noop
import math

import comfy_kitchen as ck
import torch
from comfy_kitchen.tensor import TensorCoreNVFP4Layout

from .formats import roundup
from .gptq import _fixed_grid, _inverse_factor, _projection_sse, _round_columns, validate_samples
from .optimization import _encode, _levels


FORMAT = "nvfp4"
ROW_TILE_ELEMENTS = 4 * 1024 * 1024


def decode(state, name, shape, device, dtype):
    """Decode an NVFP4 candidate using its stored scales."""
    with ck.use_backend("eager"):
        weight = ck.dequantize_nvfp4(
            state[name].to(device),
            state[name + "_scale_2"].to(device),
            state[name + "_scale"].to(device),
            dtype,
        )
    return weight[:shape[0], :shape[1]]


@torch.inference_mode()
def quantize_gptq(weight, balanced, name, calibration, evaluation):
    """Run activation-guided NVFP4 rounding for an in-memory weight."""
    def read_rows(start, stop):
        """Return the requested rows of the in-memory weight matrix."""
        return weight[start:stop]

    return quantize_gptq_rows(read_rows, weight.shape, balanced,
                              name, calibration, weight.device, evaluation=evaluation)


@torch.inference_mode()
def quantize_gptq_rows(read_rows, shape, balanced, name, calibration, device, *,
                       evaluation=None, checkpoint=noop, progress=noop, damping=.01):
    """Use fixed Balanced scales and audit the final codes on calibration inputs."""
    rows, width = shape
    for samples in ((calibration,) if evaluation is None else (calibration, evaluation)):
        validate_samples(samples, width, name)
    factor = _inverse_factor(calibration, device, checkpoint, damping=damping)
    packed = balanced[name].clone()
    result = {**balanced, name: packed}
    tile_rows = max(128, ROW_TILE_ELEMENTS // width // 128 * 128)
    calibration_sse = dict(balanced=0., gptq=0.)
    evaluation_sse = dict(balanced=0., gptq=0.)
    weight_sse = dict(balanced=0., gptq=0.)
    retained = 0
    global_scale = balanced[name + "_scale_2"].to(device)
    for start in range(0, rows, tile_rows):
        stop = min(start + tile_rows, rows)
        checkpoint("Read GPTQ weight tile")
        weight = read_rows(start, stop).to(device)
        original = weight.float()
        count = stop - start
        padded_rows = roundup(count, 16)
        blocked = balanced[name + "_scale"][start:start + roundup(count, 128)].to(device)
        scales = ck.from_blocked(blocked, padded_rows, roundup(width, 16) // 16)[:count].float() * global_scale
        # Zero stored scales decode to zero regardless of code. Keep those codes at zero.
        nearest = _fixed_grid(scales, _levels(FORMAT, original.device), 16)
        codes = _round_columns(original, factor, nearest, checkpoint)
        codes = _encode(torch.nn.functional.pad(codes, (0, roundup(width, 16) - width, 0, padded_rows - count)), FORMAT)
        params = TensorCoreNVFP4Layout.Params(
            scale=global_scale, orig_dtype=weight.dtype, orig_shape=(count, width), block_scale=blocked)
        with ck.use_backend("eager"):
            base = TensorCoreNVFP4Layout.dequantize(balanced[name][start:start + padded_rows].to(device),
                                                    params)[:count, :width].float()
            candidate = TensorCoreNVFP4Layout.dequantize(codes, params)[:count, :width].float()
        base_difference = base - original
        candidate_difference = candidate - original
        if not torch.isfinite(candidate).all():
            raise FloatingPointError("GPTQ NVFP4 reconstruction produced non-finite values")
        base_error = _projection_sse(calibration, base_difference)
        candidate_error = _projection_sse(calibration, candidate_difference)
        if candidate_error < base_error:
            packed[start:start + padded_rows].copy_(codes.cpu())
        else:
            candidate_difference, candidate_error = base_difference, base_error
            retained += 1
        calibration_sse["balanced"] += base_error
        calibration_sse["gptq"] += candidate_error
        if evaluation is not None:
            evaluation_sse["balanced"] += _projection_sse(evaluation, base_difference)
            evaluation_sse["gptq"] += _projection_sse(evaluation, candidate_difference)
        weight_sse["balanced"] += base_difference.square().sum(dtype=torch.float64).item()
        weight_sse["gptq"] += candidate_difference.square().sum(dtype=torch.float64).item()
        progress(stop / rows, "GPTQ activation-guided rounding")
    if not all(math.isfinite(error) for errors in (calibration_sse, evaluation_sse, weight_sse)
               for error in errors.values()):
        raise FloatingPointError("Non-finite GPTQ pilot metrics")
    return result, {
        "calibration_output_mse": {key: value / (len(calibration) * rows) for key, value in calibration_sse.items()},
        "held_out_output_mse": ({key: value / (len(evaluation) * rows) for key, value in evaluation_sse.items()}
                                if evaluation is not None else None),
        "decoded_weight_mse": {key: value / (rows * width) for key, value in weight_sse.items()},
        "tiles_retained_from_balanced": retained,
        "tiles": (rows + tile_rows - 1) // tile_rows,
    }
