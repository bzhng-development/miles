from argparse import Namespace

import pytest
import torch

from miles.backends.training_utils.loss.hub.logit_processors import get_responses


class TestResponsePrecision:
    @pytest.mark.parametrize(
        "true_on_policy,bf16,fp16,fp32_logprobs,expected_dtype,expected_scale",
        [
            (True, True, False, False, torch.bfloat16, 2.0),
            (True, True, False, True, torch.float32, 2.0),
            (True, False, True, False, torch.float16, 2.0),
            (True, True, True, False, torch.bfloat16, 2.0),
            (True, False, False, False, torch.float32, 2.0),
            (False, True, False, False, torch.float32, 1.0),
        ],
    )
    def test_response_chunks_apply_temperature_before_configured_training_precision(
        self,
        native_single_rank: None,
        true_on_policy: bool,
        bf16: bool,
        fp16: bool,
        fp32_logprobs: bool,
        expected_dtype: torch.dtype,
        expected_scale: float,
    ) -> None:
        """On-policy chunks scale and cast logits while ordinary scoring preserves them."""
        logits = torch.tensor([[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]])
        if fp32_logprobs:
            logits = logits.bfloat16()
        args = Namespace(
            true_on_policy_mode=true_on_policy,
            true_on_policy_fp32_logprobs=fp32_logprobs,
            backend=Namespace(bf16=bf16, fp16=fp16),
            rollout_temperature=0.7 if fp32_logprobs else 0.5,
            qkv_format="thd",
            allgather_cp=False,
        )

        [(response_logits, response_tokens)] = list(
            get_responses(
                logits,
                args=args,
                unconcat_tokens=[torch.tensor([0, 1, 0])],
                total_lengths=[3],
                response_lengths=[2],
            )
        )

        assert response_logits.dtype == expected_dtype
        expected = logits[0, :2].float() / 0.7 if fp32_logprobs else logits[0, :2] * expected_scale
        torch.testing.assert_close(response_logits, expected.to(expected_dtype), rtol=0, atol=0)
        assert response_tokens.tolist() == [1, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer's log-softmax needs a GPU")
class TestRolloutLogSoftmax:
    def test_values_ignore_the_batch_and_gradients_match_torch(self) -> None:
        from miles.backends.training_utils.loss.hub.math_utils import _true_on_policy_log_softmax

        torch.manual_seed(0)
        logits = (3 * torch.randn(9, 202048, device="cuda")).requires_grad_()
        weight = torch.randn_like(logits)
        log_probs = _true_on_policy_log_softmax(logits, glimmer_logprobs=True)
        (grad,) = torch.autograd.grad((log_probs * weight).sum(), logits)
        want = torch.log_softmax(logits.detach().double().requires_grad_(), dim=-1)
        torch.testing.assert_close(log_probs.double(), want, rtol=1e-6, atol=1e-5)
        expected = weight.double() - want.exp() * weight.double().sum(-1, keepdim=True)
        torch.testing.assert_close(grad.double(), expected, rtol=1e-5, atol=1e-5)
        alone = torch.cat(
            [_true_on_policy_log_softmax(row[None].clone(), glimmer_logprobs=True) for row in logits.detach().flip(0)]
        )
        assert torch.equal(alone.flip(0), log_probs)
