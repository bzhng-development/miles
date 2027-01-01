"""Trainer K and V take the values the rollout reads back from its KV cache."""

import cmath

import pytest
import torch

from miles_plugins.models.muse_glimmer.precision import _NormRope, kv_for_attention

# A maximum of 6 gives an NVFP4 block scale of 1, so the E2M1 grid is visible.
_BLOCK = [6.0, 5.0, 3.5, 3.0, 2.5, 1.75, 1.25, 0.75, 0.25, -0.25, -0.5, -1.5, -2.5, -5.5, -6.0, 0.0]


@pytest.mark.parametrize(
    "dtype,expected",
    [
        ("auto", _BLOCK),
        # Ties go to the even code, and a negative value that rounds to zero loses its sign.
        ("fp4_e4m3_block16", [6, 4, 4, 3, 2, 2, 1, 1, 0, 0, -0.5, -1.5, -2, -6, -6, 0]),
        ("fp8_e4m3", _BLOCK),
    ],
)
def test_kv_values(dtype, expected):
    got = kv_for_attention(torch.tensor([_BLOCK], dtype=torch.bfloat16), dtype)
    want = torch.tensor([expected], dtype=torch.bfloat16)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_fp8_rounds_to_e4m3():
    x = torch.tensor([1.0625, 1.1875, -3.3125], dtype=torch.bfloat16)
    assert kv_for_attention(x, "fp8_e4m3").tolist() == [1.0, 1.25, -3.25]


@pytest.mark.parametrize("dtype", ["fp8_e4m3", "fp4_e4m3_block16"])
def test_gradients_pass_straight_through(dtype):
    x = torch.randn(3, 32, dtype=torch.bfloat16, requires_grad=True)
    kv_for_attention(x, dtype).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def _rotation(positions, *, base=500_000.0):
    # Independent scalar angles and complex arithmetic. Never call the forward or backward helper here.
    return torch.tensor(
        [[cmath.rect(1.0, p / base ** (j / 64)) for j in range(64)] for p in positions],
        dtype=torch.complex128,
    )[:, None, :]


def _reference(x, rotation):
    unit = x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-5)
    if rotation is None:
        return unit
    pair = torch.complex(*unit.chunk(2, dim=-1)) * rotation
    return torch.cat((pair.real, pair.imag), dim=-1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the rollout kernel needs a GPU")
@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize("ids", [[0, 1, 2047, 8191], [0, 1, 2047, 131071], [0, 1, 0, 65535, 1048575, 0]])
def test_norm_rope_matches_its_formula_and_gradient(rotate, ids):
    torch.manual_seed(0)
    positions = torch.tensor(ids, dtype=torch.int32, device="cuda")
    qk = [
        torch.randn(len(ids), heads, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for heads in (32, 2)
    ]
    grads = [torch.randn_like(x) for x in qk]
    got = _NormRope.apply(*qk, positions, 1e-5, 500_000.0, rotate)
    rotation = _rotation(ids) if rotate else None
    _check_forward_and_backward(qk, grads, got, rotation)


def _check_forward_and_backward(qk, grads, got, rotation):
    reference = [x.detach().cpu().double().requires_grad_() for x in qk]
    want = [_reference(x, rotation) for x in reference]
    for x, y in zip(got, want, strict=True):
        torch.testing.assert_close(x.cpu().double(), y, rtol=2**-7, atol=2**-5)
    torch.autograd.backward(got, grads)
    torch.autograd.backward(want, [g.cpu().double() for g in grads])
    for x, y in zip(qk, reference, strict=True):
        torch.testing.assert_close(x.grad.cpu().double(), y.grad, rtol=2**-7, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the rollout kernel needs a GPU")
def test_norm_rope_uses_supplied_rotation_in_both_directions():
    # Deliberately pass factors for different positions. Recomputing angles in backward must fail.
    torch.manual_seed(1)
    rotation = _rotation([131071, 8191, 0, 1])
    table = torch.cat((rotation.real, rotation.imag), dim=-1).squeeze(1).float().cuda()
    positions = torch.arange(4, dtype=torch.int32, device="cuda")
    qk = [torch.randn(4, heads, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for heads in (32, 2)]
    grads = [torch.randn_like(x) for x in qk]
    got = _NormRope.apply(*qk, positions, 1e-5, 500_000.0, True, table)
    _check_forward_and_backward(qk, grads, got, rotation)
