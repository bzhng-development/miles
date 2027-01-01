"""Check the real FlashInfer forward and TE/FA4 backward against dense FP64 GQA."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from miles_plugins.models.muse_glimmer.precision import (
    _FullAttention,
    _PackedPositions,
    _rollout_attention_forward,
)

_SCALE = 3.87 / 128**0.5
_HEADS = (32, 2, 2)


def _stored_values(source, dtype):
    """Round by enumerating the E2M1 grid. This reference does not use Miles' KV helpers."""
    if dtype == "auto":
        return source
    if dtype == "fp8_e4m3":
        return source.float().to(torch.float8_e4m3fn).bfloat16()
    groups = source.float().view(-1, 16)
    scale = (groups.abs().amax(1, keepdim=True) / 6).clamp(min=2**-9, max=448).to(torch.float8_e4m3fn).float()
    # List even codes first to break exact ties independently of the arithmetic rounding rule.
    grid = torch.tensor([0.0, 1.0, 2.0, 4.0, 0.5, 1.5, 3.0, 6.0])
    nearest = (groups.abs()[:, :, None] - scale[:, :, None] * grid).abs().argmin(-1)
    return (groups.sign() * grid[nearest] * scale).reshape_as(source).bfloat16()


def _dense(q, k, v):
    """One sequence, standard causal grouped-query attention, with no production kernels."""
    length = q.shape[0]
    groups = k.shape[1]
    split = q.view(length, groups, -1, 128)
    scores = torch.einsum("tghd,sgd->ghts", split, k) * _SCALE
    scores = scores.masked_fill(torch.ones(length, length, dtype=torch.bool).triu(1), -torch.inf)
    return torch.einsum("ghts,sgd->tghd", scores.softmax(-1), v).flatten(1)


def _reference(inputs, upstream, spans, dtype):
    # Differentiate at the read-back KV values. The storage cast has a straight-through gradient.
    x = [t.detach().cpu() for t in inputs]
    x = [x[0], _stored_values(x[1], dtype), _stored_values(x[2], dtype)]
    q, k, v = [t.double().requires_grad_() for t in x]
    result = torch.zeros(q.shape[0], q.shape[1] * 128, dtype=torch.float64)
    for indices in spans:
        result[indices] = _dense(q[indices], k[indices], v[indices])
    grads = torch.autograd.grad(result, (q, k, v), upstream.cpu().double())
    return result.detach(), *grads


def _stats(actual, expected):
    error = actual.detach().cpu().double() - expected
    return dict(
        relative_l2=float(error.norm() / expected.norm()),
        max_abs=float(error.abs().max()),
        max_relative_to_peak=float(error.abs().max() / expected.abs().max()),
    )


class _TrainerAttention:
    def __init__(self):
        from transformer_engine.pytorch.attention import DotProductAttention

        self.attention = (
            DotProductAttention(
                num_attention_heads=32,
                kv_channels=128,
                num_gqa_groups=2,
                qkv_format="thd",
                attn_mask_type="padding_causal",
                softmax_scale=_SCALE,
                attention_dropout=0.0,
                layer_number=4,
            )
            .cuda()
            .train()
        )

    def forward(self, q, k, v, attention_mask, *, attn_mask_type, attention_bias, packed_seq_params):
        assert attention_mask is attention_bias is None
        p = packed_seq_params
        return self.attention(
            q,
            k,
            v,
            cu_seqlens_q=p.cu_seqlens_q,
            cu_seqlens_kv=p.cu_seqlens_kv,
            max_seqlen_q=p.max_seqlen_q,
            max_seqlen_kv=p.max_seqlen_kv,
            pad_between_seqs=p.pad_between_seqs,
            num_splits=1,
        )


def _inputs(n, device):
    g = torch.Generator().manual_seed(411)
    tensors = [torch.randn((n, h, 128), generator=g).bfloat16().to(device).requires_grad_() for h in _HEADS]
    gradient = torch.randn((n, 32 * 128), generator=g).bfloat16().to(device)
    return tensors, gradient


def test_independent_gqa_reference():
    tensors, grad = _inputs(9, "cpu")
    spans = (slice(0, 2), slice(4, 8))
    for mode in ("auto", "fp4_e4m3_block16", "fp8_e4m3"):
        output, dq, dk, dv = _reference(tensors, grad, spans, mode)
        assert not output[2:4].count_nonzero() and not output[-1].count_nonzero()
        for g in (dq, dk, dv):
            assert g.norm() > 0 and g.isfinite().all() and not g[2:4].count_nonzero()
        # At a causal sequence start only one value is visible and Q and K cannot change its weight.
        assert not dq[4].count_nonzero()
        value = _stored_values(tensors[2][4].detach(), mode)
        assert torch.equal(output[4].view(32, 128), value.repeat_interleave(16, 0).double())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="B300 rollout and TE/FA4 kernels")
@pytest.mark.parametrize("dtype", ["auto", "fp4_e4m3_block16", "fp8_e4m3"])
@pytest.mark.parametrize("lengths,padded", [((1, 3, 7), (3, 5, 8)), ((17, 129), (32, 160))])
def test_flashinfer_forward_fa4_backward(dtype, lengths, padded):
    from megatron.core.transformer.enums import AttnMaskType
    from transformer_engine.pytorch.attention.dot_product_attention import backends

    n = sum(padded)
    bounds = torch.tensor([0, *lengths], dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)
    offsets = torch.tensor([0, *padded], dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)
    spans = [slice(sum(padded[:i]), sum(padded[:i]) + length) for i, length in enumerate(lengths)]
    meta = SimpleNamespace(
        qkv_format="thd",
        cu_seqlens_q=bounds,
        cu_seqlens_kv=bounds,
        cu_seqlens_q_padded=offsets,
        cu_seqlens_kv_padded=offsets,
        total_tokens=n,
    )
    inputs, upstream = _inputs(n, "cuda")
    expected = _reference(inputs, upstream, spans, dtype)
    runner = _FullAttention(_SCALE)
    cache = _PackedPositions()
    run = _rollout_attention_forward(_TrainerAttention(), cache, lambda q, k, batch: (q, k), dtype, runner)
    with torch.inference_mode():
        evaluated = run(*inputs, None, attn_mask_type=AttnMaskType.causal, packed_seq_params=meta)
        inference_wrapper = runner.wrapper
    out = run(*inputs, None, attn_mask_type=AttnMaskType.causal, packed_seq_params=meta)
    assert runner.wrapper is not inference_wrapper
    assert torch.equal(out, evaluated)
    assert runner.wrapper.__class__.__name__ == "BatchPrefillWithRaggedKVCacheWrapper"
    assert out.shape == expected[0].shape
    active = torch.zeros(n, device="cuda", dtype=torch.bool)
    for span in spans:
        active[span] = True
    assert not out[~active].count_nonzero()
    isolated = torch.zeros_like(active)
    isolated[spans[-1]] = True
    with torch.no_grad():
        other = [t.detach().clone() for t in inputs]
        for x in other:
            x[~isolated] = 0
        with patch.object(runner.wrapper, "plan", wraps=runner.wrapper.plan) as planner:
            altered = run(*other, None, attn_mask_type=AttnMaskType.padding_causal, packed_seq_params=meta)
            assert not planner.called
        assert torch.equal(out[isolated], altered[isolated])
    # Deliberately refill both boundary arrays before backward. Query gradients must use the old ones.
    bounds[1] += 1
    offsets[1] += 1
    with patch.object(backends, "flash_attn_varlen_func_v4", wraps=backends.flash_attn_varlen_func_v4) as fa4:
        local = torch.autograd.grad(out, inputs, upstream * isolated[:, None], retain_graph=True)
        for g in local:
            assert not g[~isolated].count_nonzero()
        grads = torch.autograd.grad(out, inputs, upstream)
        assert fa4.call_count == 2
    for g in grads:
        assert not g[~active].count_nonzero()
    for name, got, want in zip(("out", "dQ", "dK", "dV"), (out, *grads), expected, strict=True):
        metrics = _stats(got, want)
        print("ATTENTION", dtype, lengths, name, metrics, flush=True)
        assert metrics["relative_l2"] < 1 / 64 and metrics["max_relative_to_peak"] < 1 / 32
