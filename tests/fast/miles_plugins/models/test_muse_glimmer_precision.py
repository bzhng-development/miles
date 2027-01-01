"""Small CPU fixtures for the scaling rules in Glimmer's projection kernels."""

import pytest
import torch

from miles_plugins.models.muse_glimmer.precision import _scaled_linear, nvfp4_pack, nvfp4_unpack, shared_amax


def _bytes(x):
    return x.contiguous().view(torch.uint8)


def test_tiny_blocks_round_to_zero():
    x = torch.zeros(3, 32, dtype=torch.bfloat16)
    x[1, 0] = 1.0
    x[1, 16:] = 1.0e-6
    x[2] = 1.0e-14
    codes, blocks, factors = nvfp4_pack(x, mode="per_token")
    # A nonzero row can contain a block below half the smallest E4M3 subnormal.
    assert blocks.float().tolist() == [[0, 0], [448, 0], [448, 448]]
    assert factors[0] == torch.tensor(1.0 / torch.finfo(torch.float32).max)
    assert factors[1] == torch.tensor(1.0 / 2688)
    assert factors[2] == 1 / (2688 / x[2, 0].float())
    decoded = nvfp4_unpack(codes, blocks, factors)
    x[1, 16:] = 0
    assert torch.equal(decoded, x)


def test_zero_weight_keeps_a_finite_secondary_factor():
    x = torch.zeros(2, 32, dtype=torch.bfloat16)
    codes, blocks, factors = nvfp4_pack(x, mode="weight")
    # The server rounds the encode factor to FP32 before taking its reciprocal.
    encode = torch.tensor([2688.0]) / torch.tensor([1.0e-12])
    assert torch.equal(factors, encode.reciprocal())
    assert not _bytes(blocks).any() and not codes.any()
    assert torch.equal(nvfp4_unpack(codes, blocks, factors), x)


@pytest.mark.parametrize("rows", [0, 1, 5])
def test_shared_row_peaks_match_unsharded_packing(rows):
    x = torch.randn(rows, 128, generator=torch.Generator().manual_seed(7)).bfloat16()
    x[::2, :64] *= 1e-8
    x[1::2, 64:] *= 1e-8
    peak = shared_amax(x, rowwise=True)
    codes, blocks, factors = nvfp4_pack(x, mode="per_token")
    for offset, part in enumerate(x.chunk(2, dim=1)):
        c, b, f = nvfp4_pack(part, mode="per_token", scale=peak)
        assert torch.equal(_bytes(c), _bytes(codes.chunk(2, dim=1)[offset]))
        assert torch.equal(_bytes(b), _bytes(blocks.chunk(2, dim=1)[offset]))
        assert torch.equal(_bytes(f), _bytes(factors))


@pytest.mark.parametrize("kind", ["mx", "nv", "w4a16"])
def test_empty_projection_has_zero_gradients(kind):
    x = torch.empty(0, 3, 32, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.ones(8, 32, dtype=torch.bfloat16, requires_grad=True)
    y = _scaled_linear(x, weight, None, kind)
    assert y.shape == (0, 3, 8)
    y.sum().backward()
    assert x.grad.shape == x.shape
    assert torch.equal(weight.grad, torch.zeros_like(weight))
