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
    if scale is not None and (
        scale.dtype != torch.float32 or scale.device != x.device or scale.numel() != (m if mode == "online" else 1)
    ):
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


def _mxfp8_pack(x: torch.Tensor):
    from miles.utils.mxfp8 import mxfp8_quantize

    codes, scales = mxfp8_quantize(x)
    return codes.view(torch.float8_e4m3fn).contiguous(), scales.view(torch.uint8).reshape(x.size(0), -1).contiguous()


def _mxfp8_unpack(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    blocks = torch.ldexp(torch.ones_like(scales, dtype=torch.float32), scales.int() - 127)
    m, k = codes.shape
    return (codes.float().reshape(m, k // 32, 32) * blocks[..., None]).reshape(m, k).bfloat16()


def _interleave(scales: torch.Tensor) -> torch.Tensor:
    from flashinfer import block_scale_interleave

    return block_scale_interleave(scales.view(torch.uint8).contiguous())


class _ScaledLinear(torch.autograd.Function):
    """Rollout projection arithmetic with straight-through BF16 gradients.

    The gradients use the dequantized operands, so they follow the forward
    pass that the sampled actions were scored with.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, kind, peak):
        import flashinfer

        flat = x.reshape(-1, x.size(-1)).contiguous()
        weight = weight.contiguous()
        if kind == "mx":
            w, ws = _mxfp8_pack(weight)
            a, xs = _mxfp8_pack(flat)
            xq, wq = _mxfp8_unpack(a, xs), _mxfp8_unpack(w, ws)
            out = flashinfer.mm_mxfp8(
                a, w.t(), _interleave(xs), _interleave(ws), out_dtype=torch.float32, batch_invariant=True
            )
            # The bias joins the FP32 sum before the only rounding.
            out = (out if bias is None else out + bias).to(x.dtype)
        else:
            w, ws, wi = nvfp4_pack(weight, mode="weight", scale=peak)
            wq = nvfp4_unpack(w, ws, wi)
            if kind == "nv":
                if bias is not None:
                    raise ValueError("NVFP4 text projections have no bias")
                a, xs, xi = nvfp4_pack(flat, mode="online")
                xq = nvfp4_unpack(a, xs, xi)
                out = flashinfer.mm_fp4(
                    a, w.t(), _interleave(xs), _interleave(ws), alpha=xi * wi, out_dtype=x.dtype, batch_invariant=True
                )
            else:
                xq = flat
                out = flashinfer.mm_bf16(flat, wq.t(), bias=bias, backend="auto", batch_invariant=True)
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(xq, wq)
        ctx.has_bias = bias is not None
        ctx.shape = x.shape
        return out.view(*x.shape[:-1], out.size(-1))

    @staticmethod
    def backward(ctx, grad):
        xq, wq = ctx.saved_tensors
        flat = grad.reshape(-1, grad.size(-1))
        need_x, need_w, need_b = ctx.needs_input_grad[:3]
        dx = (flat @ wq).view(ctx.shape) if need_x else None
        dw = flat.t() @ xq if need_w else None
        db = flat.sum(0) if need_b and ctx.has_bias else None
        return dx, dw, db, None, None


def _scaled_linear(x, weight, bias, kind):
    if bias is not None and not bias.numel():
        # Transformer Engine keeps an empty tensor when bias is disabled.
        bias = None
    peak = None if kind == "mx" else shared_amax(weight.detach(), rowwise=False)
    return _ScaledLinear.apply(x, weight, bias, kind, peak)


def _projection_forward(module, kind):
    def forward(x, *args, **kwargs):
        return _scaled_linear(x, module.weight, module.bias, kind), None

    return forward


def _vision_forward(module, kind):
    return lambda x: _scaled_linear(x, module.weight, module.bias, kind)


def _output_forward(module, kind):
    def forward(input, weight, bias=None, *args, **kwargs):
        return _scaled_linear(input, weight, bias, kind)

    return forward


def _embedding_forward(module):
    def forward(ids):
        weight = module.weight
        flat = ids.reshape(-1)
        rows = weight.index_select(0, flat)
        peak = shared_amax(weight.detach(), rowwise=False)
        # The secondary scale belongs to the full matrix. Every row packs independently after that.
        rounded = nvfp4_unpack(*nvfp4_pack(rows.detach().contiguous(), mode="weight", scale=peak))
        out = _StraightThrough.apply(rows, rounded) if rows.requires_grad else rounded
        return out.view(*ids.shape, -1)

    return forward


def install_online_precision(model, recipe: str) -> dict[str, int]:
    """Run the BF16 trainer with the rollout engine's online NVFP4 or MXFP8 forward.

    The optimizer still owns the BF16 weights. Every forward packs the current
    values, so there is no separate quantized copy to synchronize.
    """
    if recipe not in ("online", "mxfp8"):
        raise ValueError(f"Expected online or mxfp8 Glimmer precision, got {recipe!r}")
    config = model.config
    if config.tensor_model_parallel_size != 1:
        raise NotImplementedError("Online Glimmer precision needs shared weight peaks above TP1")
    if not config.batch_invariant_mode:
        raise ValueError("Online Glimmer precision requires batch-invariant training")
    counts = {"mx": 0, "nv": 0, "w4a16": 0, "embedding": 0}
    attention, mlp = ("mx", "mx") if recipe == "mxfp8" else ("w4a16", "nv")

    def replace(module, kind, build):
        if module.weight.dtype != torch.bfloat16:
            raise TypeError(f"Expected BF16 Glimmer weights, got {module.weight.dtype}")
        module.forward = build(module, kind)
        counts[kind] += 1

    for layer in model.decoder.layers:
        for host in (layer.self_attention, layer.mlp):
            if any(name.startswith("lora_") for name, _ in host.named_children()):
                raise NotImplementedError("Online Glimmer precision does not cover trainer LoRA yet")
        replace(layer.self_attention.linear_qkv, attention, _projection_forward)
        replace(layer.self_attention.linear_proj, attention, _projection_forward)
        replace(layer.mlp.linear_fc1, mlp, _projection_forward)
        replace(layer.mlp.linear_fc2, mlp, _projection_forward)
    if recipe == "online":
        embedding = model.embedding.word_embeddings
        embedding.forward = _embedding_forward(embedding)
        counts["embedding"] = 1
        head = model.output_layer
        head._forward_impl = _output_forward(head, "w4a16")
        counts["w4a16"] += 1
    for layer in model.vision_tower.layers:
        for module in (layer.attn.q_proj, layer.attn.k_proj, layer.attn.v_proj, layer.attn.proj, layer.mlp.fc2):
            replace(module, "mx", _vision_forward)
        replace(layer.mlp.fc1, "w4a16" if recipe == "online" else "mx", _vision_forward)
    return counts
