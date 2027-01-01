"""Packed Glimmer self-attention must never depend on other sequences or padding."""

from types import SimpleNamespace

import pytest
import torch

from miles_plugins.models.muse_glimmer.precision import (
    _FullAttention,
    _PackedPositions,
    _rollout_attention_forward,
)


def _metadata(logical=(0, 2, 5), physical=(0, 4, 8)):
    cu = torch.tensor(logical, dtype=torch.int32)
    padded = torch.tensor(physical, dtype=torch.int32)
    return SimpleNamespace(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        cu_seqlens_q_padded=padded,
        cu_seqlens_kv_padded=padded,
        total_tokens=physical[-1],
        cu_seqlens_host=logical,
    )


def _uniform(q, k, v, offsets):
    # Uniform causal attention gives the running mean. Boundaries alone determine its values.
    chunks = []
    for a, b in zip(offsets[:-1], offsets[1:], strict=True):
        counts = torch.arange(1, b - a + 1, dtype=v.dtype)[:, None, None]
        chunks.append(v[a:b].cumsum(dim=0) / counts)
    return torch.cat(chunks) + q * 0 + k * 0


class _Recorder:
    def __init__(self):
        self.plans = []

    def plan(self, q, k, nq, nk, d, **kwargs):
        assert torch.equal(q, k)
        self.plans.append((q.tolist(), nq, nk, d, kwargs["q_data_type"]))

    def run(self, q, k, v):
        return _uniform(q, k, v, self.plans[-1][0])


class _LocalAttention:
    def forward(self, q, k, v, *, packed_seq_params):
        params = packed_seq_params
        assert params.cu_seqlens_q_padded is params.cu_seqlens_kv_padded is None
        assert params.cu_seqlens_host == tuple(params.cu_seqlens_q.tolist())
        return _uniform(q, k, v, params.cu_seqlens_host).flatten(1)


def _identity(q, k, batch):
    return q, k


@pytest.mark.parametrize("full", [False, True])
def test_pad_removal_isolation_and_snapshot_before_backward(full):
    recorder = _Recorder()
    plan = _FullAttention(1.0)
    plan._new_wrapper = lambda device: recorder
    positions = _PackedPositions()
    run = _rollout_attention_forward(_LocalAttention(), positions, _identity, "auto", plan if full else None)
    packed = _metadata()
    v = torch.tensor([10.0, 14.0, 99.0, 99.0, 1.0, 3.0, 5.0, 99.0]).view(8, 1, 1).requires_grad_()
    q, k = [torch.zeros_like(v, requires_grad=True) for _ in range(2)]
    out = run(q, k, v, packed_seq_params=packed)
    assert out.flatten().tolist() == [10, 12, 0, 0, 1, 2, 3, 0]
    assert positions.batch.positions.tolist() == [0, 1, 0, 1, 2]
    assert positions.batch.keep.tolist() == [0, 1, 4, 5, 6]
    changed = v.detach().clone()
    changed[:4] = 500
    changed[7] = -500
    other = run(q, k, changed, packed_seq_params=packed)
    assert torch.equal(out[4:], other[4:])
    assert len(recorder.plans) == int(full)
    packed.cu_seqlens_q[1] = 3
    packed.cu_seqlens_q_padded[1] = 3
    next_batch = run(q, k, v, packed_seq_params=packed)
    assert next_batch.flatten().tolist() == [10, 12, 41, 99, 50, 0, 0, 0]
    assert positions.batch.positions.tolist() == [0, 1, 2, 0, 1]
    if full:
        assert [p[0] for p in recorder.plans] == [[0, 2, 5], [0, 3, 5]]
    out[6].sum().backward()
    torch.testing.assert_close(v.grad.view(-1), torch.tensor([0.0, 0.0, 0.0, 0.0, 1 / 3, 1 / 3, 1 / 3, 0.0]))
    assert q.grad.count_nonzero() == k.grad.count_nonzero() == 0


def test_replan_on_replacement_or_geometry_change():
    plan = _FullAttention(0.125)
    recorder = _Recorder()
    plan._new_wrapper = lambda device: recorder
    p = _metadata()
    cache = _PackedPositions()
    device = torch.device("cpu")
    batch = cache(p, 8, device)
    for dtype, heads, dim in [
        (torch.float32, 1, 2),
        (torch.float32, 1, 2),
        (torch.float32, 2, 2),
        (torch.float32, 2, 4),
        (torch.float64, 2, 4),
    ]:
        x = torch.zeros((5, heads, dim), dtype=dtype)
        plan(batch, x, x, x)
    assert len(recorder.plans) == 4
    p.cu_seqlens_q = p.cu_seqlens_kv = torch.tensor([0, 3, 5], dtype=torch.int32)
    new = cache(p, 8, device)
    assert new is not batch
    plan(new, x, x, x)
    assert len(recorder.plans) == 5
    with torch.inference_mode():
        meta = _metadata()
        a = cache(meta, 8, device)
        meta.cu_seqlens_q_padded[1] = 3
        b = cache(meta, 8, device)
        assert b.keep.tolist() != a.keep.tolist()


def test_empty_sequences_and_trailing_storage():
    p = _metadata(logical=(0, 0, 2, 2, 5), physical=(0, 1, 4, 5, 8))
    p.total_tokens = 10
    batch = _PackedPositions()(p, 10, torch.device("cpu"))
    assert batch.keep.tolist() == [1, 2, 5, 6, 7]
    assert batch.params.cu_seqlens_q.tolist() == [0, 2, 5]
    assert batch.positions.tolist() == [0, 1, 0, 1, 2]
    for physical in ((0, 0), (0, 3)):
        packed = _metadata((0, 0), physical)
        run = _rollout_attention_forward(_LocalAttention(), _PackedPositions(), _identity, "auto", None)
        x = torch.ones((physical[-1], 1, 2), requires_grad=True)
        out = run(x, x, x, packed_seq_params=packed)
        assert out.shape == (physical[-1], 2) and not out.count_nonzero()
        out.sum().backward()
        assert not x.grad.count_nonzero()


@pytest.mark.parametrize(
    "field,bad",
    [
        ("cu_seqlens_q", [1, 2, 5]),
        ("cu_seqlens_kv", [0, 3, 5]),
        ("cu_seqlens_q_padded", [0, 1, 8]),
        ("cu_seqlens_kv_padded", [0, 4, 9]),
        ("cu_seqlens_q", [0, 4, 3]),
        ("cu_seqlens_q", [0.0, 2.0, 5.0]),
    ],
)
def test_malformed_layout(field, bad):
    meta = _metadata()
    setattr(meta, field, torch.tensor(bad))
    with pytest.raises(ValueError):
        _PackedPositions()(meta, 8, torch.device("cpu"))
