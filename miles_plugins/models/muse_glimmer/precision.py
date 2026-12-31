"""Glimmer 1.5 packed activation and KV reference for trainer and conversion checks."""

import torch
import torch.distributed as dist


def shared_amax(x: torch.Tensor, *, rowwise: bool, process_group=None) -> torch.Tensor:
    """Reduce across the K partitions only. Replicated rows need no collective."""
    if x.ndim != 2 or x.size(1) == 0 or x.dtype != torch.bfloat16:
        raise ValueError("Expected a two-dimensional Glimmer BF16 projection input with K > 0")
    if rowwise:
        peak = x.abs().amax(dim=1).float()
    elif not x.numel():
        raise ValueError("Cannot calibrate an empty weight")
    else:
        peak = x.abs().amax().float().reshape(1)
    if process_group is not None and peak.numel():
        dist.all_reduce(peak, op=dist.ReduceOp.MAX, group=process_group)
    return peak


def _global_scales(x, mode, scale, process_group):
    if mode in ("online", "weight"):
        if scale is not None and process_group is not None:
            raise ValueError("Supply either the shared peak or the reduction group")
        if scale is None:
            scale = shared_amax(x, rowwise=mode == "online", process_group=process_group)
        peak = scale.reshape(-1).clamp_min(1.0e-12)
        # Tensor/Tensor division avoids a rounded reciprocal times 2688 on CUDA.
        encode = torch.div(torch.full_like(peak, 2688.0), peak)
        return encode, torch.reciprocal(encode)
    if process_group is not None:
        raise ValueError("Only dynamically scaled inputs reduce their maxima")
    if mode == "unit" and scale is None:
        unit = x.new_ones((1,), dtype=torch.float32)
        return unit, unit
    if mode == "static" and scale is not None:
        return torch.reciprocal(scale.reshape(1)), scale.reshape(1)
    raise ValueError("Use unit KV, a static calibration factor or dynamic Glimmer quantization")


def _pack_e2m1(x):
    # At each midpoint choose the code with even low bit.
    p = x.abs()
    c = (p > 0.25).to(torch.uint8)
    for boundary in (0.75, 1.75, 3.5):
        c += p >= boundary
    for boundary in (1.25, 2.5, 5.0):
        c += p > boundary
    c |= torch.signbit(x).to(torch.uint8) << 3
    return c[..., ::2] | (c[..., 1::2] << 4)


def nvfp4_pack(x: torch.Tensor, *, mode: str, scale: torch.Tensor | None = None, process_group=None):
    """Return linear E2M1 bytes, E4M3 blocks and FP32 secondary factors.

    For static activations, scale is the checkpoint's decode scale. For online
    activations or weights it can be a previously reduced FP32 maximum.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.size(1) or x.size(1) % 16:
        raise ValueError("Glimmer FP4 requires a BF16 matrix with 16-wide blocks")
    m, k = x.shape
    if scale is not None and (scale.dtype != torch.float32 or scale.device != x.device or scale.numel() != (m if mode == "online" else 1)):
        raise ValueError("Invalid Glimmer FP32 scale layout")
    encode, decode = _global_scales(x, mode, scale, process_group)
    tiles = x.float().reshape(m, k // 16, 16)
    unrounded = tiles.abs().amax(dim=-1) * (encode[:, None] * (1.0 / 6.0))
    blocks = unrounded.clamp(min=2**-9, max=448.0).to(torch.float8_e4m3fn)
    inv = (blocks.float() * decode[:, None]).reciprocal()
    packed = _pack_e2m1((tiles * inv[..., None]).reshape(m, k))
    return packed, blocks, decode


def nvfp4_unpack(codes: torch.Tensor, blocks: torch.Tensor, decode: torch.Tensor):
    """Unpack the little-endian pairs before a single BF16 rounding."""
    if codes.ndim != 2 or codes.dtype != torch.uint8 or codes.size(1) % 8:
        raise ValueError("Expected packed NVFP4 bytes")
    m, h = codes.shape
    if blocks.dtype != torch.float8_e4m3fn or blocks.shape != (m, h // 8):
        raise ValueError("Expected one E4M3 scale per block of 16 elements")
    if decode.dtype != torch.float32 or decode.numel() not in (1, m):
        raise ValueError("Expected a scalar or rowwise FP32 secondary factor")
    nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(m, h // 8, 16)
    mag = (nibbles & 7).float()
    values = torch.where(mag <= 4, mag * 0.5, torch.where(mag == 7, 6.0, mag - 2.0))
    signed = torch.where(nibbles >= 8, -values, values)
    return ((signed * blocks.float()[..., None]).reshape(m, h * 2) * decode.reshape(-1, 1)).bfloat16()


class _StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rounded):
        return rounded

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def kv_for_attention(x: torch.Tensor) -> torch.Tensor:
    """Straight-through round trip on the global K/V head dimension."""
    flat = x.reshape(-1, x.shape[-1])
    qdq = nvfp4_unpack(*nvfp4_pack(flat.detach(), mode="unit")).reshape_as(x)
    return _StraightThrough.apply(x, qdq) if x.requires_grad else qdq
