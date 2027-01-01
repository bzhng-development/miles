# Muse Glimmer 1.5 on Miles with BF16, NVFP4 and MXFP8

Miles replays SGLang rollouts of `meta-models/Muse-Glimmer-1.5-30B` with Megatron. The trainer keeps BF16 weights and reproduces the selected forward arithmetic for BF16, NVFP4 or MXFP8.

**Correction of 1 January 2027.** The commands below pin the earlier, pre-fused-RoPE build used by jobs 10502–10511. I checked the saved logs, requests, scores, benchmark records and return codes for each job. All eight batch-invariant single-GPU replays matched 256 sampled log-probabilities each. The BF16 control on the NVFP4 rollout disagreed on 256/256. The original wrapper could return success after a trainer failure. Its exit status alone is unreliable. The old records lack per-score token IDs, so alignment can only be checked as far as those records allow.

The later shared QK kernel passed the short serving and replay comparisons below. It failed the forward comparison against the PyTorch factors at position 131,071 in job 10522. Two of 16,384 elements exceeded 0.03125 absolute error, with a maximum of 0.044832. A test ending at position 8,191 left that failure unresolved. Treat long-position gradients, padded packs and activation blocks near NVFP4 underflow as open issues on that build.

**Execution order** SGLang rollout with FP32 log-probabilities → packed replay in Miles → sampled score check → loss, backward and optimizer step → BF16 weight sync → SGLang repacks to NVFP4 or MXFP8.

Serving recipes, speed and accuracy are in the [SGLang branch](https://github.com/bzhng-development/sglang/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md). This file covers the trainer.

## Quantized forward

W4A16 means NVFP4 weights with BF16 activations. The layer formats of each recipe are listed in the SGLang file.

| Format | Used by | Scaling | Batch-invariant GEMM |
| --- | --- | --- | --- |
| NVFP4 (W4A4) | `nvfp4` text MLP | FP32 global scale per weight tensor and per activation token, E4M3 block scale per 16 elements | FlashInfer `mm_fp4` with per-token `alpha` |
| W4A16 | `nvfp4` text attention, embedding, LM head, vision `fc1` | Same weight scaling, weights dequantized to BF16 | FlashInfer `mm_bf16`. The embedding is a lookup |
| MXFP8 | All `mxfp8` layers, other `nvfp4` vision layers | E8M0 scale per 32 elements | FlashInfer `mm_mxfp8` with FP32 output. The bias is added before the only rounding to BF16 |

- **Packing:** the current BF16 weights are packed in every forward, so there is no second weight copy to keep in sync.
- **Gradients:** straight-through estimator. The backward GEMMs use the dequantized activations and weights from the forward.
- **Log-softmax:** the FP32 true-on-policy loss calls FlashInfer's `log_softmax(..., batch_invariant=True)`, the same kernel as the rollout. Its backward uses the log-softmax derivative. This applies to all three recipes.

## Results

### What matched on the shared QK kernel

These measurements used the code in SGLang `363ce135ec` and Miles `0109519a7b`. The runs used one B300 except for the TP 2 comparison. The model revision was `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`. KV formats apply to the 13 global layers. The other 39 layers kept BF16 KV.

| Test | Weight and KV pairs | Result per pair | Jobs |
| --- | --- | --- | --- |
| Solo vs mixed and reversed batches, base model and five BF16 LoRA adapters | BF16/BF16, NVFP4/NVFP4, MXFP8/FP8 | 0 differences in 29,094,912 FP32 logits, 144 positions including repeated comparisons | 10524–10526 |
| Same serving test at TP 2 vs TP 1 | BF16/BF16 | Same logits, tokens and sampled scores | 10530 vs 10524 |
| Full vocabulary, rollout vs trainer | BF16/BF16, NVFP4/NVFP4, MXFP8/FP8 | 0 differences in 7,273,728 logits, max KL 0. The backward pass reported no missing or nonfinite gradients | 10544–10546 |
| Sampled actions, four screenshots | BF16/BF16, NVFP4/BF16, MXFP8/FP8 | 132 actions × 64 sampled log-probabilities, 0 of 8,448 differ | 10527–10529 and 10541–10543 |
| One dense optimizer update and sync | MXFP8/FP8 | 48 × 64 sampled log-probabilities. 0 of 3,072 differ after the sync and 3,070 differ with stale weights | 10547 |

The full-vocabulary comparison used one text and one image prompt, six positions each, alone and in two packed orders. The 36 positions include repeats. KL was computed from the 202,048 raw logits per position with FP64 normalization. The BF16 trainer controls on six text positions gave max KL 0.11550 against NVFP4/NVFP4 and 0.00417 against MXFP8/FP8. Sampled log-probabilities test only the chosen tokens. Exact agreement between two callers of a shared kernel provides no independent evidence about the kernel's arithmetic or derivative.

### Earlier coverage

These are historical results from different builds. They do not extend the matrix above to an untested combination.

- The earlier full-vocabulary replays matched all 36 positions with BF16 KV for all three weight formats (10345–10347), with NVFP4 KV for BF16 and NVFP4 weights (10293 and 10350), and with FP8 KV for all three (10385–10387). Using FP8 KV on every layer had failed on 36/36 positions with both NVFP4 and MXFP8 weights (10348–10349). Keep the sliding-window layers in BF16.
- Full-vocabulary serving matched TP 1 for BF16 at TP 2 and 4, NVFP4 at TP 4, and MXFP8/FP8 and NVFP4/NVFP4 at TP 8 (10337 and 10409–10412). Job 10511 compared sampled and top-20 log-probabilities for NVFP4/BF16 at TP 2.
- Job 10382 matched 8,448 sampled log-probabilities for NVFP4/NVFP4. Jobs 10495–10497 matched 8,448 each for BF16/BF16, NVFP4/BF16 and MXFP8/FP8.
- BF16/BF16 and NVFP4/BF16 matched 3,072 sampled log-probabilities each after a weight sync. The stale weights differed on 3,069 in job 10405 and 3,070 in 10499. The older NVFP4 run 10402 had 3,072 stale differences. The counts come from distinct runs. The historical action and update files lack explicit token IDs alongside each log-probability.

### Historical BF16 step time

One GPU, rank-32 LoRA, three seeds with 21 timed updates in total. Each update samples 32 actions with about 524 input tokens and 1 output token each. `Default` uses the stock kernels on both sides. `Batch invariant` used the earlier FlashAttention-4 path on the 15 December image. These timings predate the change to FlashInfer on global layers.

| Kernels | Rollout, s | Train, s | Weight sync, s | Step, s | Step throughput | Peak memory, GiB | Actions with a log-probability mismatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 1.222 | 2.887 | 0.086 | 4.195 | 100% | 160.1 | 1,056 of 1,056 |
| Batch invariant | 1.297 | 2.882 | 0.088 | 4.267 | 98.3% | 159.6 | 0 of 1,056 |

Rollout throughput alone is 94.2% of default. These are short prompts, so the split between rollout and training will differ for long contexts.

### Historical BF16 training checks

- **Resume:** ten updates in one run match five updates, a restart and five more. Weights and optimizer state are bit-identical, for LoRA and for full-weight training.
- **Learning:** over 100 updates on two repeated tasks, successes per ten updates rose from 21 to 135 of 160 with frozen vision and from 18 to 134 of 160 with trainable vision.
- **Generalization:** not shown. On 128 held-out rule tasks the base model solved 0, the frozen-vision run 2 and the trainable-vision run 3.

This was a small functional test. Each task is two saved screenshots, and each action is one token that picks a numbered button, so the gain only shows that the model learned four fixed answers. The tasks and their training loop are not part of this branch. Each NVFP4 or MXFP8 update test covered one optimizer step.

## 1. Environment

| Component | Version |
| --- | --- |
| Docker image | `radixark/miles:dev-202612311231` |
| Image digest | `sha256:c6039da3211f20743ac41834b31a2b37050011749c0076daaf46acc6dc37e828` |
| Miles | `380a5d3d9e7dfe79349f2d400a44a768038f111b` |
| Megatron-Bridge | `7ec93daf3a741398b2b74901e3bfab01bd210b44` |
| Megatron-LM | `935fd60fc6234ab98c92437e20f91296e3be5e6a`, the Bridge submodule |
| SGLang | `b1a8e260b7e60b2b2f2341b133f61b9d7e9fb4fb` |
| FlashInfer | `012a6d6145c2f8a7403769801854f2a92c8751f1`, based on v0.7.8.post1 |
| Transformer Engine / Transformers | 2.22.0 / 5.23.0 |
| Runtime | Python 3.12.16, Torch 2.15.0+cu134, CUDA 13.4 |
| Checkpoint revision | `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` |

Run on the host, in the directory that holds `glimmer-repro` from the SGLang recipe:

```bash
export REPRO_HOST="$PWD/glimmer-repro"
export IMAGE='radixark/miles@sha256:c6039da3211f20743ac41834b31a2b37050011749c0076daaf46acc6dc37e828'
docker run --name glimmer-train --gpus all --ipc=host --network host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$REPRO_HOST:/repro" -w /repro -it --entrypoint bash "$IMAGE"
```

## 2. Sources

Run the remaining commands in Bash inside the container. This reuses the SGLang, FlashInfer and Transformer Engine directories from the SGLang recipe and adds the trainer.

```bash setup
set -euo pipefail
export REPRO=/repro
export P=/opt/sglang/bin/python3
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/miles.git "$REPRO/miles"
git -C "$REPRO/miles" checkout --detach 380a5d3d9e7dfe79349f2d400a44a768038f111b
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/Megatron-Bridge.git "$REPRO/bridge"
git -C "$REPRO/bridge" checkout --detach 7ec93daf3a741398b2b74901e3bfab01bd210b44
git -C "$REPRO/bridge" submodule update --init --depth 1 3rdparty/Megatron-LM

uv pip install --python "$P" --target "$REPRO/deps" --no-deps transformers==5.23.0
(cd "$REPRO/flashinfer" && FLASHINFER_BUILD_NO_PIP=1 \
  uv pip install --python "$P" --no-deps --no-build-isolation .)
# The image ships FlashInfer 0.7.7. Its precompiled kernels must match the fork's version to be used.
uv pip uninstall --python "$P" flashinfer-cubin flashinfer-jit-cache flashinfer-jit-cache-sm{80,89,90a,100a,103a,107a,120f}
uv pip install --python "$P" --no-deps --index-url https://flashinfer.ai/whl flashinfer-cubin==0.7.8.post1
uv pip install --python "$P" --no-deps --index-url https://flashinfer.ai/whl/cu134 \
  flashinfer-jit-cache==0.7.8.post1+cu134 flashinfer-jit-cache-sm103a==0.7.8.post1+cu134
```

## 3. Sampled-score replay

The previous scorer could silently truncate a comparison. The [archived command](https://github.com/bzhng-development/miles/blob/0109519a7bad3cbedecc15727bec4c58520bfd03/MUSE_GLIMMER_1_5.md) explains the historical data. Do not use its exit code as a validation gate. Require all eight distinct prompts, exactly 32 output tokens and scores per prompt, aligned token IDs and finite scores. Check the recipe, KV and checkpoint on both sides. A BF16 trainer reading the NVFP4/BF16 KV rollout should fail specifically on a nonzero score difference after all 256 tokens are checked. Crashes or incomplete outputs invalidate the control.

## 4. Unit tests

```bash test
cd "$REPRO/miles"
"$P" -m pytest -q tests/fast/backends/megatron_utils/lora/native/test_muse_glimmer.py \
  tests/fast/backends/training_utils/loss/hub/test_response_precision.py \
  tests/fast/backends/training_utils/test_true_on_policy_data_log_dtype.py \
  tests/fast/miles_plugins/models/test_muse_glimmer_kv_cache.py
```

This historical test selection predates the shared fused QK path. It omits the long-position regression described above.

## 5. Launch flags for BF16 training

Add these to a normal Miles launch. LoRA targets are described in `docs/advanced/lora.md`.

```bash
--custom-model-provider-path miles_plugins.models.muse_glimmer.provider.muse_glimmer_model_provider \
--megatron-to-hf-mode raw --transformer-impl transformer_engine \
--sglang-rl-on-policy-target megatron --sglang-rl-on-policy-fp32-logprobs
```

`--hf-checkpoint` and `--ref-load` both point to the BF16 checkpoint. A full `train.py` run with these flags is untested. The step times above come from a smaller loop that calls the same Miles model, loss and weight-sync code.

## Limits

- `nvfp4` and `mxfp8` run at TP 1 without LoRA. `install_precision` raises an error otherwise, and Miles has no command-line flag for it yet.
- Each optimizer-step check used a single AdamW step at a learning rate of 1e-5 on 24 sampled actions with synthetic rewards, on 1 GPU, with weights synced through disk. It covers the update path, not learning.
- The global layers use FlashInfer's kernel in the forward pass and FlashAttention-4 in the backward pass. Matching replay scores alone does not establish that the mixed backward computes the right gradient. The step times and the BF16 training checks used FlashAttention-4 for both.
- The rollout attention forward does not support context parallelism.
- A rollout with a quantized KV cache needs `--kv-cache-dtype-skip-layers sliding_window`. The trainer does not match FP8 KV on the sliding-window layers.
- One host only.
- Megatron-Bridge is archived. The same model fixes for Megatron-LM are on its [own branch](https://github.com/bzhng-development/Megatron-LM/tree/glimmer/zero-kl-work), for when Miles moves to a newer Megatron-LM.
