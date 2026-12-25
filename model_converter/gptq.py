"""Activation-guided rounding using the exporter's fixed quantization scales."""

from . import noop
import math

import torch

from .formats import GROUPED_INT8_BITS
from .optimization import _encode, _grouped_grid, _levels, _rotate, _units


TOKEN_TILE = 256


def _inverse_factor(samples, device, checkpoint=noop, *, format=None, group=256, damping=.01):
    """Build the inverse factor used for column compensation."""
    if not 0 < damping <= 1:
        raise ValueError("Invalid GPTQ damping fraction")
    width = samples.shape[1]
    hessian = torch.zeros((width, width), dtype=torch.float32, device=device)
    for batch in samples.split(TOKEN_TILE):
        checkpoint("Accumulate GPTQ activation covariance")
        # ConvRot applies the same symmetric orthogonal basis to inputs and weights.
        batch = _rotate(batch.to(device=device, dtype=torch.float32), format, group)
        hessian.addmm_(batch.T, batch, alpha=1 / len(samples))
    diagonal = hessian.diagonal()
    damp = diagonal.mean() * damping
    if not torch.isfinite(damp) or damp <= 0:
        raise ValueError("Calibration activations have zero or non-finite energy")
    diagonal.add_(damp)
    checkpoint("Factor GPTQ activation covariance")
    factor = torch.linalg.cholesky(hessian)
    del hessian
    inverse = torch.cholesky_inverse(factor)
    del factor
    return torch.linalg.cholesky(inverse, upper=True)


def _round_columns(weight, factor, nearest, checkpoint, block_size=128):
    """Round columns sequentially and propagate their residual error."""
    work = weight.clone()
    codes = torch.empty_like(work)
    for start in range(0, work.shape[1], block_size):
        checkpoint("GPTQ column compensation")
        stop = min(start + block_size, work.shape[1])
        block = work[:, start:stop].contiguous()
        errors = torch.empty_like(block)
        for local, index in enumerate(range(start, stop)):
            value = block[:, local].contiguous()
            codes[:, index], rounded = nearest(value, index)
            error = (value - rounded) / factor[index, index]
            errors[:, local] = error
            block[:, local + 1:].addcmul_(error[:, None], factor[index, index + 1:stop], value=-1)
        if not torch.isfinite(errors).all():
            raise FloatingPointError("GPTQ block compensation produced non-finite values")
        work[:, stop:].addmm_(errors, factor[start:stop, stop:], alpha=-1)
    return codes


def _fixed_grid(scales, levels, group_size):
    """Build a nearest-level selector for a fixed quantization grid."""
    thresholds = (levels[1:] + levels[:-1]) * .5

    def nearest(value, index):
        """Return the nearest fixed-grid value for each column element."""
        scale = scales[:, index // group_size]
        code = levels[torch.bucketize(value / scale.clamp_min(torch.finfo(torch.float32).tiny), thresholds)]
        code.masked_fill_(scale == 0, 0)
        return code, code * scale

    return nearest


def _projection_sse(samples, difference):
    """Measure the squared projection error on captured inputs."""
    error = 0.
    for batch in samples.split(TOKEN_TILE):
        values = batch.to(device=difference.device, dtype=torch.float32) @ difference.T
        error += values.square().sum(dtype=torch.float64).item()
    return error


def validate_samples(samples, width, name):
    """Validate the dimensions and values of captured layer inputs."""
    if samples.ndim != 2 or samples.shape[1] != width or not len(samples) or not torch.isfinite(samples).all():
        raise ValueError(f"Invalid GPTQ activation matrix for {name}")


class CalibratedRounding:
    """Refine and audit each Balanced tile while retaining its original layout parameters."""

    def __init__(self, samples, shape, name, format, group, device, checkpoint, damping=.01):
        """Prepare the activation-derived factor for calibrated rounding."""
        validate_samples(samples, shape[1], name)
        self.samples = samples
        self.format = format
        self.group = group
        self.checkpoint = checkpoint
        self.factor = _inverse_factor(samples, device, checkpoint, format=format, group=group, damping=damping)
        self.sse = dict(balanced=0., gptq=0.)

    def refine(self, weight, layout, codes, params, balanced):
        """Refine a tile and retain Balanced if calibration error fails to improve."""
        format = self.format
        rows, width = weight.shape
        target = _rotate(weight, format, self.group)
        if format in GROUPED_INT8_BITS:
            from comfy_kitchen.tensor.w4a8_packed import _pack_codes

            bits = GROUPED_INT8_BITS[format]
            ids, levels = _grouped_grid(params, bits)
            levels = levels.reshape(rows, -1, len(ids)).transpose(0, 1).contiguous()
            thresholds = (levels[:, :, 1:] + levels[:, :, :-1]) * .5

            def nearest(value, index):
                """Select code IDs and decoded levels for the current channel group."""
                group = index // params.group_size
                selected = torch.searchsorted(thresholds[group], value[:, None])
                return ids[selected[:, 0]], levels[group].gather(1, selected)[:, 0]

            candidate = _pack_codes(_round_columns(target, self.factor, nearest, self.checkpoint).to(torch.int32), bits)
        else:
            scales = _units(params, format)
            if format == "mxfp8":
                scales, group_size = scales[:rows], 32
            else:
                scales, group_size = scales.reshape(-1, 1).expand(rows, 1), width
            nearest = _fixed_grid(scales, _levels(format, weight.device), group_size)
            values = _round_columns(target, self.factor, nearest, self.checkpoint)
            if format == "mxfp8":
                values = torch.nn.functional.pad(values, (0, codes.shape[1] - width, 0, codes.shape[0] - rows))
            candidate = _encode(values, format)
        decoded = layout.dequantize(candidate, params).float()[:rows, :width]
        if not torch.isfinite(decoded).all():
            raise FloatingPointError("GPTQ reconstruction produced non-finite values")
        before = _projection_sse(self.samples, balanced - weight)
        after = _projection_sse(self.samples, decoded - weight)
        if not math.isfinite(before) or not math.isfinite(after):
            raise FloatingPointError("Non-finite GPTQ calibration error")
        self.sse["balanced"] += before
        self.sse["gptq"] += min(before, after)
        return (candidate, decoded, False) if after < before else (codes, balanced, True)
