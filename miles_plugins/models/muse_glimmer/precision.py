"""Glimmer 1.5 packed activation and KV reference for trainer and conversion checks."""

import copy
from enum import Enum

import torch
import torch.distributed as dist

_NVFP4_MAX = 448.0 * 6.0
_FP32_MAX = torch.finfo(torch.float32).max


class _RolloutLogSoftmax(torch.autograd.Function):
    """FlashInfer's batch-invariant log-softmax, which the SGLang rollout also runs, with the usual log-softmax derivative."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor) -> torch.Tensor:
        # Only the Glimmer rollout contract requires the FlashInfer fork.
        try:
            from flashinfer.sampling import log_softmax
        except (ImportError, OSError) as exc:
            raise RuntimeError("Glimmer FP32 replay needs FlashInfer with batch-invariant log_softmax") from exc

        log_probs = log_softmax(logits.contiguous(), batch_invariant=True)
        ctx.save_for_backward(log_probs)
        return log_probs

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        (log_probs,) = ctx.saved_tensors
        return grad - log_probs.exp() * grad.sum(dim=-1, keepdim=True)


def glimmer_log_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Match the FP32 CUDA kernel used to sample Glimmer rollouts."""
    return _RolloutLogSoftmax.apply(logits)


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
    if mode in ("per_token", "weight"):
        if scale is not None and process_group is not None:
            raise ValueError("Supply either the shared peak or the reduction group")
        if scale is None:
            scale = shared_amax(x, rowwise=mode == "per_token", process_group=process_group)
        peak = scale.reshape(-1)
        if mode == "weight":
            peak = peak.clamp_min(1.0e-12)
        # Tensor/Tensor division avoids a rounded reciprocal times 2688 on CUDA.
        encode = torch.div(torch.full_like(peak, _NVFP4_MAX), peak).clamp_max(_FP32_MAX)
        return encode, encode.reciprocal()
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

    For static activations, scale is the checkpoint's decode scale. For per-token
    activations or weights it can be a previously reduced FP32 maximum.
    CUDA projections use the same FlashInfer quantizers as the rollout.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.size(1) or x.size(1) % 16:
        raise ValueError("Glimmer FP4 requires a BF16 matrix with 16-wide blocks")
    m, k = x.shape
    if scale is not None and (
        scale.dtype != torch.float32 or scale.device != x.device or scale.numel() != (m if mode == "per_token" else 1)
    ):
        raise ValueError("Invalid Glimmer FP32 scale layout")
    if x.is_cuda and mode == "per_token" and scale is None and process_group is None:
        from flashinfer import SfLayout, nvfp4_quantize

        codes, blocks, decode = nvfp4_quantize(
            x, 1.0 / _NVFP4_MAX, sfLayout=SfLayout.layout_linear, per_token_activation=True, batch_invariant=True
        )
        return codes, blocks.view(torch.float8_e4m3fn), decode

    encode, decode = _global_scales(x, mode, scale, process_group)
    if x.is_cuda and mode == "weight":
        from flashinfer import SfLayout, nvfp4_quantize

        codes, blocks = nvfp4_quantize(x, encode, sfLayout=SfLayout.layout_linear, batch_invariant=True)
        return codes, blocks.view(torch.float8_e4m3fn), decode

    # CPU checks and K-sharded rows with a supplied maximum follow FlashInfer's
    # scale chain. A small block can round to zero even when its row is nonzero.
    tiles = x.float().reshape(m, k // 16, 16)
    unrounded = tiles.abs().amax(dim=-1) * (encode[:, None] * (1.0 / 6.0))
    floor = 2**-9 if mode in ("unit", "static") else 0.0
    blocks = unrounded.clamp(min=floor, max=448.0).to(torch.float8_e4m3fn)
    inv = (torch.ones_like(unrounded) / (blocks.float() * decode[:, None])).clamp_max(_FP32_MAX)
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


def _nvfp4_kv(x: torch.Tensor) -> torch.Tensor:
    blocks = x.float().unflatten(-1, (-1, 16))
    scales = (blocks.abs().amax(-1, keepdim=True) * (1.0 / 6.0)).clamp(2**-9, 448.0).to(torch.float8_e4m3fn).float()
    # The rollout cache divides by the block scale and stores no negative zero.
    scaled = (blocks / scales).clamp(-6.0, 6.0)
    mag = scaled.abs()
    step = torch.where(mag < 2.0, 0.5, torch.where(mag < 4.0, 1.0, 2.0))
    rounded = (mag / step).round() * step * scaled.sign()
    return (rounded * scales).flatten(-2).to(x.dtype) + 0.0


def kv_for_attention(x: torch.Tensor, kv_cache_dtype: str) -> torch.Tensor:
    """The values attention reads back from the rollout KV cache, with straight-through gradients."""
    if kv_cache_dtype == "auto":
        return x
    stored = x.detach()
    if kv_cache_dtype == "fp8_e4m3":
        stored = stored.to(torch.float8_e4m3fn).to(x.dtype)
    elif kv_cache_dtype == "fp4_e4m3_block16":
        stored = _nvfp4_kv(stored)
    else:
        raise ValueError(f"Unknown Glimmer KV cache dtype {kv_cache_dtype!r}")
    return _StraightThrough.apply(x, stored) if x.requires_grad else stored


def _mxfp8_pack(x: torch.Tensor):
    from flashinfer import mxfp8_quantize

    codes, scales = mxfp8_quantize(x, is_sf_swizzled_layout=False, batch_invariant=True)
    return codes, scales.view(x.size(0), x.size(1) // 32)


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
            lhs = _mxfp8_pack(flat)
            rhs = _mxfp8_pack(weight)
            a, xs = lhs
            w, ws = rhs
            out = flashinfer.mm_mxfp8(
                a,
                w.t(),
                _interleave(xs),
                _interleave(ws),
                out_dtype=x.dtype if bias is None else torch.float32,
                batch_invariant=True,
            )
            # The bias joins the FP32 sum before the only rounding.
            if bias is not None:
                out = (out + bias).to(x.dtype)
        else:
            rhs = nvfp4_pack(weight, mode="weight", scale=peak)
            if kind == "nv":
                if bias is not None:
                    raise ValueError("NVFP4 text projections have no bias")
                lhs = nvfp4_pack(flat, mode="per_token")
                a, xs, xi = lhs
                w, ws, wi = rhs
                out = flashinfer.mm_fp4(
                    a, w.t(), _interleave(xs), _interleave(ws), alpha=xi * wi, out_dtype=x.dtype, batch_invariant=True
                )
            else:
                lhs = (flat,)
                wq = nvfp4_unpack(*rhs)
                out = flashinfer.mm_bf16(flat, wq.t(), bias=bias, backend="auto", batch_invariant=True)
        # Keep packed operands until their gradient GEMMs. Frozen weights need
        # only the right operand. W4A16 still uses BF16 weights in its forward.
        need_x, need_w = ctx.needs_input_grad[:2]
        ctx.save_for_backward(*(lhs if need_w else ()), *(rhs if need_x else ()))
        ctx.lhs_count = len(lhs) if need_w else 0
        ctx.kind = kind
        ctx.shape = x.shape
        return out.view(*x.shape[:-1], out.size(-1))

    @staticmethod
    def backward(ctx, grad):
        saved = ctx.saved_tensors
        lhs, rhs = saved[: ctx.lhs_count], saved[ctx.lhs_count :]
        unpack = _mxfp8_unpack if ctx.kind == "mx" else nvfp4_unpack
        flat = grad.reshape(-1, grad.size(-1))
        need_x, need_w, need_b = ctx.needs_input_grad[:3]
        dx = (flat @ unpack(*rhs)).view(ctx.shape) if need_x else None
        dw = None
        if need_w:
            xq = lhs[0] if ctx.kind == "w4a16" else unpack(*lhs)
            dw = flat.t() @ xq
        db = flat.sum(0) if need_b else None
        return dx, dw, db, None, None


def _scaled_linear(x, weight, bias, kind):
    if bias is not None and not bias.numel():
        # Transformer Engine keeps an empty tensor when bias is disabled.
        bias = None
    if kind == "nv" and bias is not None:
        raise ValueError("NVFP4 text projections have no bias")
    if not x.numel():
        return torch.nn.functional.linear(x, weight, bias)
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
        if not flat.numel():
            return rows.view(*ids.shape, weight.size(1))
        peak = shared_amax(weight.detach(), rowwise=False)
        # The secondary scale belongs to the full matrix. Every row packs independently after that.
        rounded = nvfp4_unpack(*nvfp4_pack(rows.detach().contiguous(), mode="weight", scale=peak))
        out = _StraightThrough.apply(rows, rounded) if rows.requires_grad else rounded
        return out.view(*ids.shape, weight.size(1))

    return forward


class _NormRope(torch.autograd.Function):
    """Treat the BF16 output cast as straight through and differentiate the rotation used in forward."""

    @staticmethod
    def forward(ctx, query, key, positions, eps, base, rotate, cos_sin=None):
        from sglang.kernels.ops.attention.fused_qknorm_rope import fused_qk_norm_rope, neox_rope_factors

        heads, dim = query.size(1), query.size(2)
        if rotate and cos_sin is None:
            cos_sin = neox_rope_factors(positions, dim, base)
        if not rotate:
            cos_sin = None
        ctx.eps = eps
        ctx.save_for_backward(query, key, cos_sin)
        # The kernel works in place and takes an affine norm. Glimmer's norms have no gain.
        out = torch.cat((query, key), dim=1)
        gain = out.new_ones(dim)
        # NeoX needs a rotated region, so layers without RoPE take the other variant with zero width.
        fused_qk_norm_rope(
            out.flatten(1), heads, key.size(1), 0, dim, eps, gain, gain, base, rotate, positions,
            1.0, 0.0, 0.0, 1.0, rotary_dim=dim if rotate else 0, cos_sin=cos_sin,
        )  # fmt: skip
        return out[:, :heads].contiguous(), out[:, heads:].contiguous()

    @staticmethod
    def backward(ctx, grad_query, grad_key):
        query, key, cos_sin = ctx.saved_tensors
        x = torch.cat((query, key), dim=1).float()
        grad = torch.cat((grad_query, grad_key), dim=1).float()
        if cos_sin is not None:
            cos, sin = cos_sin.unsqueeze(1).chunk(2, dim=-1)
            a, b = grad.chunk(2, dim=-1)
            grad = torch.cat((a * cos + b * sin, b * cos - a * sin), dim=-1)
        inverse = (x.square().mean(-1, keepdim=True) + ctx.eps).rsqrt()
        unit = x * inverse
        grad = (inverse * (grad - unit * (unit * grad).mean(-1, keepdim=True))).to(query.dtype)
        return grad[:, : query.size(1)], grad[:, query.size(1) :], None, None, None, None, None


class _InRolloutKernel(torch.nn.Identity):
    """Stands in for a Q or K norm that the fused kernel applies."""

    def __init__(self, rotate):
        super().__init__()
        self.rotate = rotate


def _boundaries(offsets):
    if not isinstance(offsets, torch.Tensor) or offsets.ndim != 1 or offsets.dtype not in (torch.int32, torch.int64):
        raise ValueError("Glimmer packed boundaries must be an integer vector")
    values = offsets.tolist()
    if not values or values[0] != 0 or any(a > b for a, b in zip(values[:-1], values[1:], strict=True)):
        raise ValueError("Invalid Glimmer packed boundaries")
    return values


class _PackedBatch:
    """Snapshot one self-attention layout. Remove padding before either kernel sees the tokens."""

    def __init__(self, packed, tokens, device):
        q, k = packed.cu_seqlens_q, packed.cu_seqlens_kv
        qp, kp = packed.cu_seqlens_q_padded, packed.cu_seqlens_kv_padded
        logical = _boundaries(q)
        if k is not None and k is not q and _boundaries(k) != logical:
            raise ValueError("Glimmer self-attention requires matching Q and KV lengths")
        padded = qp if qp is not None else kp
        physical = _boundaries(padded) if padded is not None else logical
        if kp is not None and kp is not padded and _boundaries(kp) != physical:
            raise ValueError("Glimmer self-attention requires matching Q and KV padding")
        if len(physical) != len(logical) or physical[-1] > tokens or packed.total_tokens not in (None, tokens):
            raise ValueError("Packed boundaries do not match the Glimmer QKV storage")
        if physical[-1] < tokens and packed.total_tokens != tokens:
            raise ValueError("Trailing tokens must be accounted for by the packed layout")
        lengths = [b - a for a, b in zip(logical[:-1], logical[1:], strict=True)]
        if any(n > b - a for n, a, b in zip(lengths, physical[:-1], physical[1:], strict=True)):
            raise ValueError("Glimmer padding overlaps the next sequence")

        # Drop zero-length samples too. No token refers to them and some kernels require positive lengths.
        ends = [0] + [end for end, length in zip(logical[1:], lengths, strict=True) if length]
        bounds = torch.tensor(ends, device=device, dtype=torch.int32)
        indices = torch.arange(ends[-1], device=device, dtype=torch.int32)
        segments = torch.bucketize(indices, bounds[1:], right=True)
        self.positions = indices - bounds[segments]
        self.keep = None
        if physical != logical or physical[-1] != tokens:
            starts = [p for p, length in zip(physical[:-1], lengths, strict=True) if length]
            self.keep = self.positions.long() + torch.tensor(starts, device=device, dtype=torch.long)[segments]
        self.tokens = tokens
        self.factors = {}
        # The caller can refill its descriptors before backward. FA4 and FlashInfer must retain this snapshot.
        self.params = copy.copy(packed)
        self.params.cu_seqlens_q = self.params.cu_seqlens_kv = bounds
        self.params.cu_seqlens_q_padded = self.params.cu_seqlens_kv_padded = None
        self.params.max_seqlen_q = self.params.max_seqlen_kv = max(lengths, default=0)
        self.params.total_tokens = ends[-1]
        self.params.pad_between_seqs = False
        self.params.seq_idx = None
        if hasattr(packed, "cu_seqlens_host"):  # config-access-exempt: Miles extends MCore's packed batch type
            self.params.cu_seqlens_host = tuple(ends)

    def compact(self, x):
        return x if self.keep is None else x.index_select(0, self.keep)

    def restore(self, x):
        if self.keep is None:
            return x
        out = x.new_zeros(self.tokens, *x.shape[1:])
        return out.index_copy_(0, self.keep, x)

    def rotation(self, dim, base):
        from sglang.kernels.ops.attention.fused_qknorm_rope import neox_rope_factors

        if (dim, base) not in self.factors:
            self.factors[dim, base] = neox_rope_factors(self.positions, dim, base)
        return self.factors[dim, base]


def _offset_key(offsets):
    if offsets is None:
        return None
    # NumPy and other writers can refill shared CPU storage without advancing
    # the PyTorch version. Keep CUDA offsets on device on the per-layer fast path.
    if offsets.device.type == "cpu":
        return id(offsets), tuple(_boundaries(offsets))
    return id(offsets), offsets._version


class _PackedPositions:
    """Share one layout between layers while the caller's offset tensors remain unchanged."""

    def __init__(self):
        self.packed = self.cache_key = self.batch = None

    def __call__(self, packed, tokens, device):
        offsets = (packed.cu_seqlens_q, packed.cu_seqlens_kv, packed.cu_seqlens_q_padded, packed.cu_seqlens_kv_padded)
        # Inference tensors have no version counters, so never cache by their identity.
        tracked = all(x is None or (isinstance(x, torch.Tensor) and not x.is_inference()) for x in offsets)
        key = (
            (
                tokens,
                packed.total_tokens,
                device,
                # Even ordinary input descriptors can generate inference-only
                # gather indices and RoPE factors that backward cannot save.
                torch.is_inference_mode_enabled(),
                tuple(_offset_key(x) for x in offsets),
            )
            if tracked
            else None
        )
        if not tracked or self.packed is not packed or self.cache_key != key:
            batch = _PackedBatch(packed, tokens, device)
            self.packed, self.cache_key, self.batch = packed, key, batch
            self.offsets = offsets  # Retain tensors so their IDs cannot be recycled.
        return self.batch


class _FullAttention:
    """Plan FlashInfer for the exact compact layout, device, head geometry and dtypes."""

    def __init__(self, softmax_scale):
        self.softmax_scale = softmax_scale
        self.device = self.inference = self.wrapper = self.planned = None

    def _new_wrapper(self, device):
        from flashinfer import BatchPrefillWithRaggedKVCacheWrapper

        workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        return BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD", batch_invariant=True)

    def __call__(self, batch, query, key, value):
        # plan() reuses mutable workspace. An inference allocation cannot be
        # updated in place after leaving inference mode.
        inference = torch.is_inference_mode_enabled()
        if self.device != query.device or self.inference != inference:
            self.wrapper = self._new_wrapper(query.device)
            self.device, self.inference, self.planned = query.device, inference, None
        signature = (
            batch,
            query.shape,
            key.shape,
            value.shape,
            query.dtype,
            key.dtype,
            value.dtype,
            self.softmax_scale,
        )
        if self.planned != signature:
            offsets = batch.params.cu_seqlens_q
            self.planned = None
            self.wrapper.plan(
                offsets,
                offsets,
                query.size(1),
                key.size(1),
                query.size(2),
                causal=True,
                sm_scale=self.softmax_scale,
                q_data_type=query.dtype,
                kv_data_type=key.dtype,
                o_data_type=query.dtype,
            )
            self.planned = signature
        return self.wrapper.run(query, key, value)


class _RolloutAttention(torch.autograd.Function):
    """Forward through the rollout kernel, backward through the module's own attention."""

    @staticmethod
    def forward(ctx, query, key, value, rollout, attend):
        ctx.attend = attend
        ctx.save_for_backward(query, key, value)
        return rollout(query, key, value).flatten(1)

    @staticmethod
    def backward(ctx, grad):
        inputs = [x.detach().requires_grad_() for x in ctx.saved_tensors]
        with torch.enable_grad():
            out = ctx.attend(*inputs)
        return *torch.autograd.grad(out, inputs, grad.view_as(out)), None, None


def _rollout_attention_forward(attention, positions, norm_rope, kv_cache_dtype, full_attention):
    # Reinstalling a KV recipe must replace the previous wrapper.
    forward = type(attention).forward.__get__(attention)

    def attend_normalized(
        query,
        key,
        value,
        attention_mask=None,
        attn_mask_type=None,
        attention_bias=None,
        packed_seq_params=None,
        **kwargs,
    ):
        # FlashInfer always uses causal segments. Extra masks would apply only during the FA4 backward.
        # Sliding-window attention also receives compacted rows, so a raw storage mask cannot be forwarded.
        if attention_mask is not None or attention_bias is not None:
            raise ValueError("Glimmer packed attention does not support a separate mask or bias")
        if attn_mask_type is not None and (
            not isinstance(attn_mask_type, Enum)
            or attn_mask_type.name not in ("causal", "padding_causal", "causal_bottom_right")
        ):
            raise ValueError("Glimmer rollout attention requires causal self-attention")
        if packed_seq_params is None or packed_seq_params.qkv_format != "thd" or query.ndim != 3:
            raise NotImplementedError("Glimmer rollout attention needs packed THD batches")
        if key.shape != value.shape or key.ndim != 3 or query.size(0) != key.size(0) or query.size(2) != key.size(2):
            raise ValueError("Mismatched Glimmer QKV shapes")
        if not (query.device == key.device == value.device and query.dtype == key.dtype == value.dtype):
            raise ValueError("Glimmer QKV must use one device and dtype")
        batch = positions(packed_seq_params, query.size(0), query.device)
        query, key, value = map(batch.compact, (query, key, value))
        if not query.size(0):
            return batch.restore((query + key.sum() + value.sum()).flatten(1))

        def attend(q, k, v):
            return forward(
                q,
                k,
                v,
                attention_mask,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=batch.params,
                **kwargs,
            )

        query, key = norm_rope(query, key, batch)
        if full_attention is None:
            return batch.restore(attend(query, key, value))
        key, value = (kv_for_attention(x, kv_cache_dtype) for x in (key, value))

        def rollout(q, k, v):
            return full_attention(batch, q, k, v)

        return batch.restore(_RolloutAttention.apply(query, key, value, rollout, attend))

    return attend_normalized


def install_rollout_attention(model, kv_cache_dtype: str = "auto") -> None:
    """Attend as SGLang does with this --kv-cache-dtype.

    Every layer normalizes and rotates Q and K with SGLang's fused kernel.
    Full-attention layers then use the rollout's FlashInfer kernel and KV cache dtype.
    Sliding-window layers keep FlashAttention 4 and BF16, so a quantized rollout
    cache needs --kv-cache-dtype-skip-layers sliding_window.
    """
    from megatron.core.transformer.utils import is_layer_window_attention

    if kv_cache_dtype not in ("auto", "fp8_e4m3", "fp4_e4m3_block16"):
        raise ValueError(f"Unsupported Glimmer rollout KV cache dtype {kv_cache_dtype!r}")
    config = model.config
    if config.context_parallel_size != 1:
        raise NotImplementedError("Glimmer rollout attention does not support context parallelism")
    if config.qk_scale_factor is not None:
        raise ValueError("Glimmer rollout attention expects the query scale in softmax_scale")
    full_attention, positions = _FullAttention(config.softmax_scale), _PackedPositions()
    # The kernel rotates Q and K, so Megatron must not. Checkpoint export still reads the model's own config.
    unrotated = copy.copy(config)
    unrotated.no_rope_freq = [1] * config.num_layers

    def norm_rope_for(rotate):
        def norm_rope(query, key, batch):
            factors = batch.rotation(query.size(2), model.rotary_base) if rotate else None
            return _NormRope.apply(
                query, key, batch.positions, config.layernorm_epsilon, model.rotary_base, rotate, factors
            )

        return norm_rope

    for layer in model.decoder.layers:
        host, number = layer.self_attention, layer.layer_number
        if not isinstance(host.q_layernorm, _InRolloutKernel):
            rotate = not (config.no_rope_freq and config.no_rope_freq[number - 1])
            host.q_layernorm, host.k_layernorm = _InRolloutKernel(rotate), _InRolloutKernel(rotate)
            host.config = unrotated
        attention = host.core_attention
        windowed = is_layer_window_attention(config.window_size, config.window_attn_skip_freq, number)
        attention.forward = _rollout_attention_forward(
            attention,
            positions,
            norm_rope_for(host.q_layernorm.rotate),
            kv_cache_dtype,
            None if windowed else full_attention,
        )


def install_precision(model, recipe: str) -> dict[str, int]:
    """Run the BF16 trainer with the rollout engine's NVFP4 or MXFP8 forward.

    The optimizer still owns the BF16 weights. Every forward packs the current
    values, so there is no separate quantized copy to synchronize.
    """
    if recipe not in ("nvfp4", "mxfp8"):
        raise ValueError(f"Expected nvfp4 or mxfp8 Glimmer precision, got {recipe!r}")
    config = model.config
    if config.tensor_model_parallel_size != 1:
        raise NotImplementedError("Glimmer NVFP4 and MXFP8 need shared weight peaks above TP1")
    if not config.batch_invariant_mode:
        raise ValueError("Glimmer NVFP4 and MXFP8 require batch-invariant training")
    if any(part.startswith("lora_") for name, _ in model.named_parameters() for part in name.split(".")):
        raise NotImplementedError("Glimmer NVFP4 and MXFP8 do not cover trainer LoRA yet")
    if vars(model).get("_glimmer_precision_recipe", recipe) != recipe:
        raise ValueError("Use a fresh BF16 Glimmer model when changing precision recipes")

    # Stage all replacements. A late error must not leave the trainer partially converted.
    updates = []
    counts = {"mx": 0, "nv": 0, "w4a16": 0, "embedding": 0}
    attention, mlp = ("mx", "mx") if recipe == "mxfp8" else ("w4a16", "nv")

    def replace(module, kind, forward, attribute="forward"):
        if module.weight.dtype != torch.bfloat16:
            raise TypeError(f"Expected BF16 Glimmer weights, got {module.weight.dtype}")
        if kind == "nv" and module.bias is not None and module.bias.numel():
            raise ValueError("NVFP4 text projections have no bias")
        updates.append((module, attribute, forward))
        counts[kind] += 1

    for layer in model.decoder.layers:
        attn = layer.self_attention
        for module in (attn.linear_qkv, attn.linear_proj):
            replace(module, attention, _projection_forward(module, attention))
        for module in (layer.mlp.linear_fc1, layer.mlp.linear_fc2):
            replace(module, mlp, _projection_forward(module, mlp))
    if recipe == "nvfp4":
        embedding = model.embedding.word_embeddings
        replace(embedding, "embedding", _embedding_forward(embedding))
        head = model.output_layer
        replace(head, "w4a16", _output_forward(head, "w4a16"), "_forward_impl")
    for layer in model.vision_tower.layers:
        for module in (layer.attn.q_proj, layer.attn.k_proj, layer.attn.v_proj, layer.attn.proj, layer.mlp.fc2):
            replace(module, "mx", _vision_forward(module, "mx"))
        kind = "w4a16" if recipe == "nvfp4" else "mx"
        replace(layer.mlp.fc1, kind, _vision_forward(layer.mlp.fc1, kind))

    for module, attribute, forward in updates:
        setattr(module, attribute, forward)
    model._glimmer_precision_recipe = recipe
    return counts
