"""Small CPU fixtures for the scaling rules in Glimmer's projection kernels."""

from types import SimpleNamespace

import pytest
import torch

from miles_plugins.models.muse_glimmer.precision import (
    _scaled_linear,
    install_precision,
    kv_for_attention,
    nvfp4_pack,
    nvfp4_unpack,
    shared_amax,
)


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


def _tiny_model():
    nn = torch.nn
    model = nn.Module()
    model.config = SimpleNamespace(tensor_model_parallel_size=1, batch_invariant_mode=True)
    model.embedding = nn.Module()
    model.embedding.word_embeddings = nn.Embedding(8, 32)
    model.output_layer = nn.Linear(32, 8)
    model.decoder = nn.Module()
    model.decoder.layers = nn.ModuleList([nn.Module(), nn.Module()])
    for layer in model.decoder.layers:
        layer.self_attention = nn.Module()
        layer.self_attention.linear_qkv = nn.Linear(32, 96)
        layer.self_attention.linear_proj = nn.Linear(32, 32)
        layer.mlp = nn.Module()
        layer.mlp.linear_fc1 = nn.Linear(32, 64, bias=False)
        layer.mlp.linear_fc2 = nn.Linear(64, 32, bias=False)
    model.vision_tower = nn.Module()
    model.vision_tower.layers = nn.ModuleList()
    return model.bfloat16()


@pytest.mark.parametrize("recipe", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("failure", ["adapter", "nested", "dtype"])
def test_failed_recipe_leaves_all_projections_intact(recipe, failure):
    model = _tiny_model()
    last = model.decoder.layers[-1].mlp
    if failure == "adapter":
        last.lora_fc1_adapter = torch.nn.Linear(32, 4)
    elif failure == "nested":
        last.linear_fc2.lora_A = torch.nn.Parameter(torch.zeros(4, 64))
    else:
        last.linear_fc2.float()
    original = [module.forward for module in model.modules()]
    with pytest.raises(TypeError if failure == "dtype" else NotImplementedError):
        install_precision(model, recipe)
    assert [module.forward for module in model.modules()] == original


def test_cannot_mix_recipes_or_silently_substitute_fp4():
    model = _tiny_model()
    counts = install_precision(model, "nvfp4")
    assert counts == {"mx": 0, "nv": 4, "w4a16": 5, "embedding": 1}
    with pytest.raises(ValueError, match="fresh BF16"):
        install_precision(model, "mxfp8")
    with pytest.raises(ValueError, match="KV cache dtype"):
        kv_for_attention(torch.ones(1, 16), "unknown")
    emb = model.embedding.word_embeddings
    out = emb(torch.empty(2, 0, dtype=torch.int64))
    assert out.shape == (2, 0, 32)
    out.sum().backward()
    assert emb.weight.grad is not None and not emb.weight.grad.any()


def test_nvfp4_rejects_mlp_bias_before_installation():
    model = _tiny_model()
    last = model.decoder.layers[-1].mlp.linear_fc2
    last.bias = torch.nn.Parameter(last.weight.new_zeros(last.out_features))
    original = [module.forward for module in model.modules()]
    with pytest.raises(ValueError, match="bias"):
        install_precision(model, "nvfp4")
    assert [module.forward for module in model.modules()] == original


def test_empty_nvfp4_projection_checks_bias_before_taking_the_empty_path():
    x = torch.empty(0, 32, dtype=torch.bfloat16)
    weight = torch.ones(8, 32, dtype=x.dtype)
    with pytest.raises(ValueError, match="bias"):
        _scaled_linear(x, weight, torch.ones(8, dtype=x.dtype), "nv")
    placeholder = torch.empty(0, dtype=x.dtype)
    assert _scaled_linear(x, weight, placeholder, "nv").shape == (0, 8)
    for kind in ("mx", "w4a16"):
        assert _scaled_linear(x, weight, torch.ones(8, dtype=x.dtype), kind).shape == (0, 8)
