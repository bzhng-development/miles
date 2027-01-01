"""The Glimmer sampling kernel is opt-in. The default scorer must run without FlashInfer."""

import sys
from argparse import Namespace

import pytest
import torch

from miles.backends.training_utils.loss.hub import math_utils
from miles.backends.training_utils.loss.hub.logit_processors import _glimmer_logprobs
from miles_plugins.models.muse_glimmer import MODEL_PROVIDER
from miles_plugins.models.muse_glimmer.precision import glimmer_log_softmax


def test_only_glimmer_fp32_selects_the_rollout_kernel():
    fields = dict(
        train_backend="megatron",
        true_on_policy_mode=True,
        true_on_policy_fp32_logprobs=True,
        custom_model_provider_path=Namespace(path=MODEL_PROVIDER),
    )
    assert _glimmer_logprobs(Namespace(**fields))
    for override in (
        {"custom_model_provider_path": Namespace(path="other")},
        {"custom_model_provider_path": None},
        {"true_on_policy_fp32_logprobs": False},
        {"true_on_policy_mode": False},
        {"train_backend": "fsdp"},
    ):
        assert not _glimmer_logprobs(Namespace(**(fields | override)))


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
)
def test_default_masked_scores_and_entropy_without_flashinfer(monkeypatch, device):
    monkeypatch.setitem(sys.modules, "flashinfer.sampling", None)
    x = torch.linspace(-1, 1, steps=24, device=device).reshape(3, 8).requires_grad_()
    tokens = torch.tensor([2, 4, 0], device=device)
    mask = torch.tensor([[True, False, True, True, True, False, False, False]], device=device).expand_as(x)
    masked = x[:, :5].masked_fill(~mask[:, :5], -torch.inf)
    want = masked.log_softmax(dim=-1)
    target = want.gather(-1, tokens[:, None]).flatten()
    full = math_utils.true_on_policy_full_log_probs(x, None, vocab_size=5, sampling_mask=mask)
    direct = math_utils.compute_log_probs(x, tokens, None, vocab_size=5, true_on_policy_mode=True, sampling_mask=mask)
    chosen, entropy = math_utils.calculate_log_probs_and_entropy(
        x, tokens, None, with_entropy=True, chunk_size=2, true_on_policy=True, vocab_size=5, sampling_mask=mask
    )
    for actual, expected in ((full, want), (direct, target), (chosen, target)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    all_log_probs = x[:, :5].log_softmax(dim=-1)
    torch.testing.assert_close(entropy, -(all_log_probs * all_log_probs.exp()).sum(-1))
    (grad,) = torch.autograd.grad(chosen.sum(), x)
    (ref,) = torch.autograd.grad(target.sum(), x)
    torch.testing.assert_close(grad, ref)
    assert not grad[~mask].count_nonzero()
    for flag in (False, True):
        empty = math_utils.true_on_policy_full_log_probs(x[:0], None, vocab_size=5, glimmer_logprobs=flag)
        assert tuple(empty.shape) == (0, 5)
        score = math_utils.compute_log_probs(x[:0], tokens[:0], None, true_on_policy_mode=True, glimmer_logprobs=flag)
        assert tuple(score.shape) == (0,)
    with pytest.raises(RuntimeError, match="Glimmer FP32 replay needs"):
        glimmer_log_softmax(x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires FlashInfer on CUDA")
def test_glimmer_mask_and_gradients():
    from flashinfer.sampling import log_softmax

    x = torch.randn(
        (5, 202048), device="cuda", generator=torch.Generator(device="cuda").manual_seed(7), requires_grad=True
    )
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[:, ::3] = False
    tokens = torch.tensor([1, 2, 4, 8, 10], device=x.device)
    lp, entropy = math_utils.calculate_log_probs_and_entropy(
        x,
        tokens,
        None,
        with_entropy=True,
        true_on_policy=True,
        glimmer_logprobs=True,
        chunk_size=2,
        sampling_mask=mask,
    )
    expected = log_softmax(x.detach().masked_fill(~mask, -torch.inf), batch_invariant=True)
    torch.testing.assert_close(lp, expected.gather(1, tokens[:, None]).flatten(), rtol=0, atol=0)
    assert torch.isfinite(entropy).all()
    (g,) = torch.autograd.grad(lp.sum(), x)
    reference = x.detach().double().requires_grad_()
    p = reference.masked_fill(~mask, -torch.inf).log_softmax(-1)
    (dg,) = torch.autograd.grad(p.gather(1, tokens[:, None]).sum(), reference)
    torch.testing.assert_close(g, dg.float(), atol=1.2e-7, rtol=5e-6)
    assert not g[~mask].count_nonzero()
