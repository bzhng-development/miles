# Muse Glimmer 1.5 on Miles with BF16, NVFP4 and MXFP8

Miles replays SGLang rollouts of `meta-models/Muse-Glimmer-1.5-30B` with Megatron. The trainer keeps BF16 weights and reproduces the selected forward arithmetic for BF16, NVFP4 or MXFP8.

**Verification scope** The commands below pin the source trees. Results identify individual runs, hardware and precision settings. A successful process exit alone is insufficient to establish replay agreement.

**What the commands run** Section 3 compares the trainer with the rollout at 256 selected tokens. The gradient and weight synchronization results below come from separate experiments.

Serving recipes, speed and accuracy are in the [SGLang branch](https://github.com/bzhng-development/sglang/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md). This file covers the trainer.

## Quantized forward

W4A16 means NVFP4 weights with BF16 activations. The layer formats of each recipe are listed in the SGLang file.

| Format | Used by | Scaling | Batch-invariant GEMM |
| --- | --- | --- | --- |
| NVFP4 (W4A4) | `nvfp4` text MLP | FP32 global scale per weight tensor and per activation token, E4M3 block scale per 16 elements | FlashInfer `mm_fp4` with per-token `alpha` |
| W4A16 | `nvfp4` text attention, embedding, LM head, vision `fc1` | Same weight scaling, weights dequantized to BF16 | FlashInfer `mm_bf16`. The embedding is a lookup |
| MXFP8 | All `mxfp8` layers, other `nvfp4` vision layers | E8M0 scale per 32 elements | FlashInfer `mm_mxfp8` with FP32 output. The bias is added before the only rounding to BF16 |

- **Packing.** The current BF16 weights are packed in every forward, so there is no second weight copy to keep in sync.
- **Gradients.** Quantization uses a straight-through estimator. Backward matrix multiplications use the dequantized forward activations and weights.
- **Log-softmax.** In the shared loss code the Glimmer Megatron provider must explicitly opt in to FP32 true-on-policy scoring. Only nonempty FP32 CUDA tensors on that path use FlashInfer’s batch-invariant log-softmax. Missing FlashInfer raises an error on the opted-in path. Other models, CPU rows and empty inputs keep the PyTorch implementation. Job 10610 included regression tests for masking, gradients and packed inputs. Section 5 explains the limits of the training driver.
- **QK RMSNorm and RoPE.** The forward calls SGLang's `fused_qk_norm_rope`, the same kernel as the rollout. The backward pass uses the actual FP32 factors saved in the forward pass. The query scale is folded into the attention softmax scale on both sides. This applies to all three recipes in batch-invariant mode.

## Results

The replay, gradient and optimizer checks below answer different questions. The one-step update checks used synthetic advantages. The separate historical timings used an older image and FlashInfer 0.7.7.

### Independent numerical checks

A shared serving and training kernel can produce the same wrong answer twice. Job 10522 exposed two forward errors among 16,384 elements at position 131,071. Maximum absolute error was 0.044832 with an allowed 0.03125. The shorter 8,191 case missed this failure.

- **Text RoPE.** Job 10561 compared the rotation applied to basis vectors against FP64, then checked dQ and dK against the actual rotation. The old CUDA phases differed from FP64 by up to 0.011805 radians. The previous backward missed 361 query and 21 key elements over the four sparse rows. The new implementation forms angles in FP64, supplies FP32 factors to the fused kernel and saves those factors for backward. Error at 131,071 fell to 3.83469 × 10⁻⁸ radians. Across all sampled positions the maximum was 4.02028 × 10⁻⁸ at 65,535. All 13 tests passed at unchanged tolerances, including 8,191, 131,071, 1,048,575, packed resets and layers without rotation. Sparse high positions do not exercise an entire million-token training sequence.
- **Attention.** Job 10564 compared the FlashInfer forward and FA4 backward to an independent dense FP64 calculation. Worst relative L2 across the two layouts and three cache formats was 0.001707 forward, 0.005432 for dQ, 0.005516 for dK and 0.002210 for dV. The comparison uses a straight-through derivative for rounded K and V. Job 10566 checked paged cache writes, graph replay, isolation and rejected plans for all three formats. Worst relative L2 was 0.00175425.
- **Reusing a packed batch.** On the previous trainer revision, CPU writes through NumPy could change a split from [0, 2, 5] to [0, 3, 5] while the cached plan retained the old boundary. Going from inference mode to backward could also reuse inference-only tensors. Miles now compares CPU offset values directly and separates inference workspaces, indices and angles from those used for training. Five regression cases failed on the previous tree and passed on CPU here. CUDA metadata uses PyTorch version counters. Refill those buffers with tracked tensor writes.
- **Packing.** Job 10568 compared the two implementations over a range of input lengths and widths with output width 128. It covered tiny blocks and bias handling. Independent CPU references checked 12,071,092 NVFP4 bytes and 5,245,632 MXFP8 codes with 163,926 E8M0 scales, including all 65,280 finite BF16 peak bit patterns. They caught 18 of 18 deliberately altered MXFP8 fixtures. Job 10568 retained summary counts only.
- **Projection shapes.** Job 10616 checked 17 combinations of format and checkpoint shape, including the 39,936-wide gate and up projection. On SGLang `dd7f528` and Miles `b93150f`, the dense checks compared 144,879,616 serving outputs across batch shapes and 24,536,064 trainer outputs against serving. A separate signed-basis test checked 21,531,648 outputs and 30,077,440 gradient entries against a reference, including selected rows of the weight gradient. Unsupported NVFP4 bias was rejected at both zero and one input row.
- **Small weight blocks.** Job 10634 used the seed and call order of 10117. One of 84,078,592 block scales differed between the two scale floors. That changed 14 rounded weights and 11 outputs, reproducing the counts below. The two matrix multiplies agreed on all 75,589,888 outputs with identical rounded weights. These are new operands generated from the seed. The original arrays were unavailable. For the unmodified BF16 release, no unpadded block among 168,103,936 embedding and output-head blocks had a zero maximum or a scale that would round to zero under the tensor's TP1 scale.
- **Replicated KV heads.** Job 10632 used one B300 to simulate all 15 logical rank layouts for TP1, TP2, TP4 and TP8. Stored bytes matched for BF16, FP8 and NVFP4 KV. Against a global FP64 attention reference, maximum relative L2 was below 0.0021 across 768 head comparisons per format. A deliberate head mismatch gave errors above 1.74. The test excluded communication between devices.
- **Patch order.** On four grids with 6,332 patches, the SGLang and Bridge rotation code matched an independent CPU calculation on all 1,215,744 cosine and sine entries. Deliberately swapping height and width changed 1,185,408 entries. This checks how a given grid is indexed. Image preprocessing and screen grounding need separate tests.
- **Vision rotation.** On five layouts in job 10603, the stock Triton rotation differed from the trainer expression in 634 of 32,759,808 elements with FP fusion enabled and none with it disabled. The two FA4 attention forward paths agreed. Worst relative L2 against dense FP64 was 0.00233 for output and 0.00270 across dQ, dK and dV. The comparison used isolated tensors. The branch retains its original vision path.
- **Earlier W4A16 comparison.** Job 10117 compared the old weight packer with FlashInfer using synthetic data. At K=6,656 and N=202,112, 14 rounded weights differed. Eleven outputs differed at M=300. The other 19 output cases matched. The program logged the counts and exited successfully. A claim of equal bits at every shape was incorrect. These comparisons used the older kernels and a padded width. They provide no measure of task accuracy.
- **Adapter inputs.** The adapter uses the BF16 input x. MXFP8 rounds x to xq for the base projection. Given the rounded weight Wq and the adapter update Δ, a dense reference computes xq(Wq + Δ)ᵀ + (x − xq)Δᵀ. Omitting the last term changed 3,600 of 4,800 MXFP8 samples on text layer 3. In NVFP4 W4A16 attention xq = x. The CPU checks covered LoRA ranks 8 through 128 and all logical TP1, TP2, TP4 and TP8 partitions, with all 150 deliberate layout errors caught per recipe. They test factor routing and FP64 algebra. Requantizing a merged checkpoint introduces a different rounding operation.
- **Adapter lifecycle.** In jobs 10579, 10580 and 10590 the BF16, NVFP4 with FP4 KV, and MXFP8 with FP8 KV paths each matched a control on 130,927,104 scores. Per path there were eight loads, 13 adapter evictions, one base-slot removal and 15 expected errors. These are serving checks. The quantized trainer rejects LoRA.

### Agreement after correcting the rotation

The following runs used SGLang `33c49ac61af` and Miles `d3d3b721cef` on a single B300. Identifiers refer to the test worktrees. The corresponding organization trees are SGLang `55ba778635` and Miles `535e8c86a3`. Later input guards and the commands below have their own verification. In the table, global KV format follows the slash. The remaining 39 layers use BF16 KV.

| Comparison | Weights / global KV | Observations per setup | Jobs |
| --- | --- | --- | --- |
| Solo vs mixed and reversed batches | BF16/BF16, NVFP4/NVFP4, MXFP8/FP8 | Base plus five LoRA ranks. 29,094,912 FP32 scores matched | 10569–10571 |
| Trainer vs serving, whole vocabulary | BF16/BF16, NVFP4/NVFP4, MXFP8/FP8 | 7,273,728 logits matched, KL 0. All 1,228 trainable parameter tensors had finite gradients | 10573–10575 |
| Sampled actions, four screenshots | BF16/BF16, NVFP4/BF16, MXFP8/FP8, NVFP4/NVFP4 | 132 × 64 = 8,448 selected scores matched. Changing the cache to BF16 caused 7,542 differences for MXFP8/FP8 and 8,080 for NVFP4/NVFP4 | 10572, 10576–10578, 10583–10584, 10589, 10591 |
| Dense update with live sync | BF16/BF16, NVFP4/BF16, MXFP8/FP8 | 48 × 64 = 3,072 selected scores matched before and after the sync. Old weights disagreed at 3,068, 3,070 and 3,071 updated positions respectively | 10585, 10587, 10588 |

The full-vocabulary test covers 36 position comparisons, with repeats of six text and six image-conditioned positions. It normalizes 202,048 logits per position in FP64. A finite gradient may be zero. The smaller selected-token checks cannot establish distributional equality. The original trainer runs retained summaries. Later jobs preserved the corresponding raw trainer arrays and used an independent NumPy reader.

| Recheck using saved serving inputs | Result | Jobs |
| --- | --- | --- |
| Whole vocabulary | All 7,273,728 logits per setting matched. FP64 KL was zero for BF16, NVFP4 with NVFP4 KV and MXFP8 with FP8 KV. | 10615, 10611, 10664, 10703 |
| Sampled actions | All 8,448 selected scores per setting matched in the four configurations above. The wrong-weight BF16 control changed 8,130 and the two wrong-cache controls changed 7,542 and 8,080. | 10661, 10612, 10662, 10663 |
| Pre- and post-sync replay | Reloaded the three archived updates. All 3,072 selected scores per setting matched on each side of the sync. Using stale weights reproduced the three mismatch counts above. | 10666, 10613, 10667 |

Jobs 10611–10613 used Miles `7b6e7aa`, 10615 used `b93150f` and 10661–10664, 10666–10667 and 10703 used `d60c00e`. Job 10611 saved the logits without per-parameter gradient norms. Jobs 10615 (BF16), 10664 (MXFP8 with FP8 KV) and 10703 (NVFP4 with NVFP4 KV) recorded nonzero gradient norms for all 1,228 trainable parameter tensors. Each checked eight packed layouts. Changing one example changed its 12 designated positions in total and left the other 84 unchanged. No gradient leaked into padding. The earlier saved optimizer steps lack per-parameter norm traces.

### Forward replay at 8K and 128K

Job 10619 failed before scoring because the base server received a list containing a null adapter. After the harness omitted that argument, SGLang `dd7f528` and Miles `d60c00e` were compared on the final six predictors at positions 8,186–8,191 and 131,066–131,071. Cold prefill, warm prefix reuse and the trainer all agreed on 2,424,576 logits and 12 selected log-probabilities **per setting**. KL was zero at each tested position. All 20 decode steps per setting used CUDA graphs.

| Weights / global KV | Serving | Trainer |
| --- | ---: | ---: |
| BF16 / BF16 | 10660 | 10680 |
| NVFP4 / NVFP4 | 10691 | 10693 |
| MXFP8 / FP8 | 10692 | 10694 |

The trainer evaluated the full text prefix with gradients disabled and applied its output head to the final 128 hidden rows. The comparison covers forward replay at the stated positions. It leaves long-context backward accuracy, image inputs at those lengths and training memory unmeasured.

### Previous shared-kernel measurements

These jobs established agreement on the earlier rotation. Both sides shared the phase error above. Use the independent checks for arithmetic and derivative accuracy.

These measurements used the code in SGLang `363ce135ec` and Miles `0109519a7b`. The runs used one B300 except for the TP 2 comparison. The model revision was `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`. KV formats apply to the 13 global layers. The other 39 layers kept BF16 KV.

| Test | Weight and KV pairs | Result per pair | Jobs |
| --- | --- | --- | --- |
| Solo vs mixed and reversed batches, base model and five BF16 LoRA adapters | BF16/BF16, NVFP4/NVFP4, MXFP8/FP8 | 0 differences in 29,094,912 FP32 logits, 144 positions including repeated comparisons | 10524–10526 |
| Same serving test at TP 2 vs TP 1 | BF16/BF16 | Same logits, tokens and sampled scores | 10530 vs 10524 |
| Full vocabulary, rollout vs trainer | BF16/BF16, NVFP4/NVFP4, MXFP8/FP8 | 0 differences in 7,273,728 logits, max KL 0. The original scorer logged missing gradients without failing on them | 10544–10546 |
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

Jobs 9883, 9885–9887 and 9889–9890 ran two paths on one B300 with rank-32 LoRA. Both used SGLang ff36e702fa80, Miles 57b51378c832 and FlashAttention 4. Each path used three seeds, each with three warmup updates, seven timed updates and one final draw without an update. Each update sampled one token on each of 32 requests. Four screenshots repeated eight times. The 21 timed updates per path covered 351,960 input tokens and 672 actions.

| Path | Rollout, s | Reward and training, s | Weight sync, s | Step, s | Step throughput | Max sampled device use, GiB | Timed log-probability mismatches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 1.222 | 2.887 | 0.086 | 4.195 | 100% | 160.1 | 672/672 |
| Batch invariant | 1.297 | 2.882 | 0.088 | 4.267 | 98.3% | 159.6 | 0/672 |

Times are means over the timed updates. The ratio of mean durations gives 98.30% of native throughput for the whole step and 94.24% for rollout alone. The three paired seeds ranged from 97.97% to 98.71% for the whole step and 94.00% to 94.53% for rollout. Memory is the largest sample of total device memory minus free memory during these updates. Both paths reused repeated screenshots.

The earlier 1,056-action count also included 288 warmup and 96 final actions per path. Across all draws, selected FP32 log-probabilities differed in 1,056/1,056 native comparisons and 0/1,056 batch-invariant comparisons. In the timed subset the batch-invariant trainer and server matched all 135,776,256 FP32 logits.

The native learner used its own detached log-probability as the old policy in the loss. The batch-invariant learner used the serving value and checked exact agreement. The mismatch counts compare serving with training separately from this loss. The comparison measures two end-to-end paths. It cannot isolate the cost of one kernel or show improved learning. These runs predate the change to FlashInfer on the global layers.

### Historical BF16 training checks

The small training loop uses two repeated tasks, each with two saved screenshots and one token per action. Before the first update the correct button was already the unique highest-scoring token on all four screens in both runs. The sampled results measure concentration on four answers.

| Test | Result |
| --- | --- |
| Resume | The tested 5 + 5 and uninterrupted 10-update runs matched for LoRA and full weights. |
| Frozen vision | Jobs 9407 and 9422 rose from 21 to 135 successful episodes out of 160 over the first and last ten updates. Another 35 and 11 episodes solved just the first click. |
| Trainable vision | Jobs 9420 and 9425 rose from 18 to 134 of 160. Another 36 and 12 episodes solved just the first click. At step 24 the FP32 entropy differed from FP64 by 0.000100146 nats, above the 0.0001 threshold. |
| Transfer | On 128 held-out rule tasks, base, frozen and trainable vision solved 0, 2 and 3. All three solved 121 of 128 paired explicit tasks. Jobs 9426, 9427 and 9430 used different checkpoints from the precision tests. |

In each run all 100 pre-clip gradient norms exceeded 1.0. Half credit for a correct first click contributes to the reward, while success requires both clicks. The shared draw at step 10 counts once. The read-only draw after update 100 is excluded from the training windows. These tasks and their data are outside this repository. They measure four fixed answers and provide little evidence of transfer to new rules.

## 1. Environment

| Component | Version |
| --- | --- |
| Docker image | `radixark/miles:dev-202612311231` |
| Image digest | `sha256:c6039da3211f20743ac41834b31a2b37050011749c0076daaf46acc6dc37e828` |
| Miles | `a466ab3fdee011fcd532440c785795ab903c87d6` |
| Megatron-Bridge | `7ec93daf3a741398b2b74901e3bfab01bd210b44` |
| Megatron-LM | `935fd60fc6234ab98c92437e20f91296e3be5e6a`, the Bridge submodule |
| SGLang | `0bd77d49f258a459e62dbd979e24a4743b59cd4b` |
| FlashInfer | `220e7eb0f7d0028c137c200906c494b9736fff24`, based on v0.7.8.post1 |
| Transformer Engine / Transformers | 2.22.0 / 5.23.0 |
| Runtime | Python 3.12.16, Torch 2.15.0+cu134, CUDA 13.4 |
| Checkpoint revision | `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` |

Reuse `glimmer-repro` on the same host. Stop the serving process before using the same GPU in the trainer. On a shared cluster, run these steps inside the assigned allocation.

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
git -C "$REPRO/miles" checkout --detach a466ab3fdee011fcd532440c785795ab903c87d6
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/Megatron-Bridge.git "$REPRO/bridge"
git -C "$REPRO/bridge" checkout --detach 7ec93daf3a741398b2b74901e3bfab01bd210b44
git -C "$REPRO/bridge" submodule update --init --depth 1 3rdparty/Megatron-LM

uv pip install --python "$P" --target "$REPRO/deps" --no-deps transformers==5.23.0
test -f "$REPRO/flashinfer-site/flashinfer/_build_meta.py"


# The image ships FlashInfer 0.7.7. Its precompiled kernels must match the fork's version to be used.
uv pip uninstall --python "$P" flashinfer-cubin flashinfer-jit-cache flashinfer-jit-cache-sm{80,89,90a,100a,103a,107a,120f}
uv pip install --python "$P" --no-deps --index-url https://flashinfer.ai/whl flashinfer-cubin==0.7.8.post1
uv pip install --python "$P" --no-deps --index-url https://flashinfer.ai/whl/cu134 \
  flashinfer-jit-cache==0.7.8.post1+cu134 flashinfer-jit-cache-sm103a==0.7.8.post1+cu134
```

## 3. Check sampled token log-probabilities

Run the SGLang recipe with `TP=1` and the same `RECIPE` and `KV` first. Its batch-invariance check writes `rollout-$RECIPE-$KV.json`. Stop the server before starting the trainer on the same GPU.

The script checks the model config, index and 12 shards against the serving fingerprint, packs two requests per batch, replays the saved tokens and compares the FP32 log-probability of each one. `RECIPE` is `bf16`, `nvfp4` or `mxfp8`. `KV` is `auto`, `fp8_e4m3` or `fp4_e4m3_block16`. `install_rollout_attention` runs the 13 global layers on the rollout's FlashInfer attention kernel and rounds their K and V as the rollout stores them. It also runs QK RMSNorm and RoPE on the rollout's kernel in every layer. FlashAttention-4 computes their backward pass. The model provider already installs it with BF16 KV in batch-invariant mode, so only a quantized KV cache needs the explicit call.

```bash score
set -euo pipefail
export MODEL=${MODEL:-$REPRO/model} RECIPE=${RECIPE:-nvfp4} KV=${KV:-auto}
export ROLLOUT=${ROLLOUT:-$REPRO/rollout-$RECIPE-$KV.json}
export PYTHONPATH="$REPRO/flashinfer-site:$REPRO/deps:$REPRO/te:$REPRO/miles:$REPRO/bridge/src:$REPRO/bridge/3rdparty/Megatron-LM:$REPRO/sglang/python"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 MAMBA_DETERMINISTIC=1

cat > "$REPRO/score.py" <<'PY'
import hashlib, json, math, os, random, struct, sys, tempfile
from types import SimpleNamespace

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def unique(items):
    require(len(dict(items)) == len(items), "duplicate JSON key")
    return dict(items)


def fingerprint(model):
    from pathlib import Path
    root = Path(model)
    files = ["config.json", "model.safetensors.index.json"]
    index = json.loads((root / files[1]).read_text(), object_pairs_hook=unique)
    shards = sorted(set(index["weight_map"].values()))
    require(len(index["weight_map"]) == 1436 and len(shards) == 12
            and shards == sorted(f.name for f in root.glob("*.safetensors")), "checkpoint layout")
    hashes = {}
    for name in files + shards:
        with (root / name).open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    value = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    require(value == "899a1f90ce97baecc05b8dfc050fae8a8722447f31bbaf12bbc777128b520737", "wrong checkpoint contents")
    return value

def validate(doc, recipe, kv, control):
    require(recipe in ("bf16", "nvfp4", "mxfp8") and kv in ("auto", "fp8_e4m3", "fp4_e4m3_block16"),
            "unknown recipe or KV")
    require(type(control) is bool, "invalid mode")
    require(type(doc) is dict and doc.keys() == {"sha256", "data"}, "malformed receipt")
    data = doc["data"]
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(digest == doc["sha256"], "rollout changed")
    require(type(data) is dict and data.keys() == {
        "recipe", "kv", "tp", "rows", "checkpoint", "attention_backend", "dtype", "target", "fp32",
        "prefill_graph_disabled", "decode_graph_disabled", "decode_sizes", "skip_layers",
    }, "unexpected fields")
    require((data["recipe"], data["kv"], data["tp"]) == (recipe, kv, 1)
            and type(data["tp"]) is int, "wrong rollout source")
    require(data["checkpoint"] == "899a1f90ce97baecc05b8dfc050fae8a8722447f31bbaf12bbc777128b520737"
            and data["attention_backend"] == "fa4" and data["dtype"] == "bfloat16"
            and data["target"] == "megatron" and data["fp32"] is True
            and data["prefill_graph_disabled"] is True and data["decode_graph_disabled"] is False
            and all(type(n) is int for n in data["decode_sizes"])
            and data["decode_sizes"] == [1, 2, 4, 6, 8, 12, 16]
            and data["skip_layers"] == (None if kv == "auto" else ["sliding_window"]),
            "wrong checkpoint or backend")
    rng = random.Random(0)
    lengths = (17, 64, 129, 256, 511, 777, 1024, 2048)
    rows = data["rows"]
    require(type(rows) is list and len(rows) == len(lengths), "expected eight requests")
    for i, (n, row) in enumerate(zip(lengths, rows, strict=True)):
        require(row.keys() == {"rid", "prompt", "output", "lp_ids", "logprobs"}, "wrong fields")
        require(row["rid"] == f"solo-{i}" and all(type(t) is int for t in row["prompt"])
                and row["prompt"] == [rng.randrange(1000, 150000) for _ in range(n)], "wrong request")
        require(all(type(row[k]) is list for k in ("output", "lp_ids", "logprobs"))
                and len(row["output"]) == len(row["lp_ids"]) == len(row["logprobs"]) == 32,
                "wrong sample length")
        for t, j, lp in zip(row["output"], row["lp_ids"], row["logprobs"], strict=True):
            require(type(t) is type(j) is int and 0 <= t == j < 202048, "misaligned output")
            require(type(lp) in (int, float) and math.isfinite(lp) and lp <= 0
                    and struct.unpack("f", struct.pack("f", lp))[0] == lp, "invalid FP32 logprob")
    return rows, digest

def contrast(source, kv):
    # Change a single precision setting on the identical rollout and teacher-forced histories.
    if kv != "auto":
        return source, "auto"
    return ("nvfp4" if source == "bf16" else "bf16"), "auto"

model_path, recipe, rollout = os.environ["MODEL"], os.environ["RECIPE"], os.environ["ROLLOUT"]
require(sys.argv[1:] in ([], ["--precision-control"]), "unexpected arguments")
control = bool(sys.argv[1:])
with open(rollout) as f:
    receipt = json.load(f, object_pairs_hook=unique)
    rows, digest = validate(receipt, recipe, os.environ["KV"], control)
source, source_kv = recipe, os.environ["KV"]
recipe, kv = contrast(source, source_kv) if control else (source, source_kv)
require(fingerprint(model_path) == receipt["data"]["checkpoint"], "trainer weights differ")

import flashinfer
from pathlib import Path
require(Path(flashinfer.__file__).resolve().parent == (Path(os.environ["REPRO"]) / "flashinfer-site/flashinfer").resolve()
        and flashinfer.__version__ == "0.7.8.post1"
        and flashinfer.__git_commit__ == "220e7eb0f7d0028c137c200906c494b9736fff24", "wrong FlashInfer build")
print("FLASHINFER", flashinfer.__git_commit__, flush=True)
import torch
import torch.distributed as dist
from megatron.bridge import AutoBridge
from megatron.core import parallel_state, tensor_parallel
from megatron.core.transformer.custom_layers.batch_invariant_kernels import enable_batch_invariant_mode
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.module import Float16Module
from miles.backends.megatron_utils.checkpoint import _load_checkpoint_hf
from miles.backends.megatron_utils.parallel import get_packed_seq_params
from miles.backends.training_utils.loss.hub.math_utils import compute_log_probs
from miles_plugins.models.muse_glimmer import MODEL_PROVIDER
from miles_plugins.models.muse_glimmer.precision import install_precision, install_rollout_attention
from miles_plugins.models.muse_glimmer.provider import muse_glimmer_model_provider
torch.cuda.set_device(0)
store = tempfile.TemporaryDirectory()
dist.init_process_group("nccl", init_method=f"file://{store.name}/store", rank=0, world_size=1,
                        device_id=torch.device("cuda", 0))
torch.use_deterministic_algorithms(True)
parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
tensor_parallel.model_parallel_cuda_manual_seed(0)

config = AutoBridge.from_hf_pretrained(model_path).get_model_config()
backend = SimpleNamespace(**vars(config.transformer))
vars(backend).update(
    vocab_size=config.vocab_size, seed=0, transformer_impl="transformer_engine",
    attention_backend=AttnBackend.flash, flash_attention_version=4,
    batch_invariant_mode=True, batch_invariant_backend="triton",
    use_cpu_initialization=False, gradient_accumulation_fusion=False, masked_softmax_fusion=False,
    apply_rope_fusion=False, deterministic_mode=True, te_precision_config_file=None,
    decoder_first_pipeline_num_layers=None, decoder_last_pipeline_num_layers=None,
    fp8_param_gather=False, fp4_param_gather=False,
)
enable_batch_invariant_mode(backend.batch_invariant_backend, backend.batch_invariant_collective)
args = SimpleNamespace(
    qkv_format="thd", backend=backend, hf_checkpoint=model_path, megatron_to_hf_mode="raw",
    custom_model_provider_path=SimpleNamespace(path=MODEL_PROVIDER), routed_expert_qat=None,
    no_moe_permute_fusion=False, use_indexer_replay=False, use_rollout_indexer_replay=False,
    dsa_attention_backend="megatron", offload_train=False,
)
base = muse_glimmer_model_provider(args=args).cuda()
model = Float16Module(base.config, base).eval()
_load_checkpoint_hf([model], optimizer=None, args=args, load_path=model_path)
if recipe != "bf16":
    print("quantized layers", install_precision(base, recipe))
install_rollout_attention(base, kv)

require(config.vocab_size == 202048, "wrong vocabulary")
actual = []
different = numerical = total = 0
# Two requests of different length per pack, unlike any batch the server used.
for pack in zip(rows[::2], rows[1::2], strict=True):
    stream, bounds, spans = [], [0], []
    for row in pack:
        start = len(stream) + len(row["prompt"]) - 1
        spans.append(slice(start, start + len(row["output"])))
        stream += row["prompt"] + row["output"]
        bounds.append(len(stream))
    if len(stream) % 128:
        stream += [0] * (-len(stream) % 128)
        bounds.append(len(stream))
    tokens = torch.tensor([stream], device="cuda")
    mask = torch.zeros_like(tokens, dtype=torch.float32)
    for span in spans:
        mask[0, span] = 1
    packed = dict(
        cu_seqlens=torch.tensor(bounds, dtype=torch.int32, device="cuda"), cu_seqlens_host=tuple(bounds),
        max_seqlen=max(b - a for a, b in zip(bounds, bounds[1:])),
    )
    with torch.no_grad():
        logits = model(input_ids=tokens, position_ids=None, attention_mask=None, labels=None, loss_mask=mask,
                       packed_seq_params=get_packed_seq_params(packed, args), fp32_output=False)
    for row, span in zip(pack, spans, strict=True):
        chosen = compute_log_probs(
            logits[0, span].float(), torch.tensor(row["output"], device="cuda"), None,
            true_on_policy_mode=True, vocab_size=config.vocab_size, glimmer_logprobs=True,
        ).cpu()
        require(chosen.dtype == torch.float32 and chosen.shape == (32,) and torch.isfinite(chosen).all()
                and (chosen <= 0).all(),
                "invalid trainer log probabilities")
        target = torch.tensor(row["logprobs"], dtype=torch.float32)
        different += int((chosen.view(torch.int32) != target.view(torch.int32)).sum())
        numerical += int((chosen != target).sum())
        total += len(row["output"])
        actual.append(dict(rid=row["rid"], tokens=row["output"], lp=chosen.tolist()))
require(total == 256, "incomplete replay")
dist.destroy_process_group()
store.cleanup()
evidence = dict(rollout_sha256=digest, recipe=recipe, kv=kv, control=control, rows=actual)
with open(rollout + (".control.json" if control else ".trainer.json"), "x") as f:
    json.dump(evidence, f, allow_nan=False)
print(f"{recipe}: {different} of {total} log probabilities differ", flush=True)
if control:
    require(different >= numerical > 0, "missing numerical mismatch")
    print(f"CONTROL_MISMATCH {source}-{source_kv} {recipe}-{kv} {different}/256 {digest}", flush=True)
    raise SystemExit(42)
require(different == 0, "positive replay failed")
print("MATCHED", recipe, kv, total, digest, flush=True)
PY
"$P" "$REPRO/score.py"
```

The positive run must exit successfully with `0 of 256 log probabilities differ` and `MATCHED` for the exact rollout digest. Use the same shell for this control. It replays every saved token. A compressed KV cache changes to BF16 while keeping weights fixed. With BF16 KV, the control switches BF16 weights to NVFP4 or quantized weights to BF16.

The subprocess must exit 42 with the expected recipe, mismatch count and input digest. The wrapper recomputes both counts from the saved `.trainer.json` and `.control.json` predictions. It demands a numerical change and rejects crashes or incomplete evidence. The wrapper itself exits successfully only if these checks pass. Use a fresh output path for each run.

```bash negative
set -euo pipefail
# Repeat the positive test with one precision setting changed, keeping the source rollout fixed.
export RECIPE=${RECIPE:-nvfp4} KV=${KV:-auto} MODEL=${MODEL:-$REPRO/model}
export ROLLOUT=${ROLLOUT:-$REPRO/rollout-$RECIPE-$KV.json}
control_log=$(mktemp)
rc=0
"$P" "$REPRO/score.py" --precision-control > "$control_log" 2>&1 || rc=$?
cat "$control_log"
test "$rc" = 42
"$P" - "$control_log" "$ROLLOUT" "$RECIPE" "$KV" <<'PY'
import hashlib, json, math, struct, sys
def demand(ok):
    if not ok:
        raise SystemExit("invalid positive or control values")

def unique(items):
    demand(len(items) == len(dict(items)))
    return dict(items)

def read(suffix):
    with open(sys.argv[2] + suffix) as f:
        return json.load(f, object_pairs_hook=unique)

receipt = read("")
data = receipt["data"]
digest = hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
demand(digest == receipt["sha256"])
recipe, kv = sys.argv[3:]
demand(recipe in ("bf16", "nvfp4", "mxfp8") and kv in ("auto", "fp8_e4m3", "fp4_e4m3_block16"))
demand((data["recipe"], data["kv"], data["tp"]) == (recipe, kv, 1) and type(data["tp"]) is int and len(data["rows"]) == 8)
alternate = recipe if kv != "auto" else ("nvfp4" if recipe == "bf16" else "bf16")

def differences(control):
    observed = read(".control.json" if control else ".trainer.json")
    demand(observed.keys() == {"recipe", "kv", "control", "rollout_sha256", "rows"}
           and type(observed["rows"]) is list and len(observed["rows"]) == 8)
    demand(observed["control"] is control and observed["kv"] == ("auto" if control else kv)
           and observed["recipe"] == (alternate if control else recipe)
           and observed["rollout_sha256"] == digest)
    changed = numerical = 0
    for i, (actual, source) in enumerate(zip(observed["rows"], data["rows"], strict=True)):
        demand(actual.keys() == {"rid", "tokens", "lp"} and type(actual["lp"]) is list and type(actual["tokens"]) is list)
        demand(actual["rid"] == source["rid"] == f"solo-{i}" and len(actual["lp"]) == len(source["logprobs"]) == 32
               and actual["tokens"] == source["output"] == source["lp_ids"] and len(actual["tokens"]) == 32
               and all(type(t) is int and 0 <= t < 202048 for seq in (actual["tokens"], source["output"], source["lp_ids"]) for t in seq))
        for x, y in zip(actual["lp"], source["logprobs"], strict=True):
            demand(all(type(v) in (float, int) and math.isfinite(v) and v <= 0
                       and struct.unpack("f", struct.pack("f", v))[0] == v for v in (x, y)))
            changed += struct.pack("f", x) != struct.pack("f", y)
            numerical += x != y
    demand((numerical > 0) == control)
    return changed

lines = open(sys.argv[1]).read().splitlines()
demand(differences(False) == 0)
n = differences(True)
demand(0 < n <= 256)
demand([s for s in lines if s.startswith("CONTROL_MISMATCH ")] ==
       [f"CONTROL_MISMATCH {recipe}-{kv} {alternate}-auto {n}/256 {digest}"])
demand([s for s in lines if s.endswith("log probabilities differ")] ==
       [f"{alternate}: {n} of 256 log probabilities differ"])
demand(not any("Traceback (most recent call last)" in s for s in lines))
PY
echo "Expected precision mismatch verified"
```

In the eight positive replays, all 2,048 selected log-probabilities matched bit for bit. Each row below changes one precision setting while keeping the prompts and target tokens fixed.

| Job | Source weights | Global KV | Control weights | Control KV | FP32 differences |
| ---: | --- | --- | --- | --- | ---: |
| 10682 | `bf16` | `auto` | `nvfp4` | `auto` | 256/256 |
| 10689 | `bf16` | `fp4_e4m3_block16` | `bf16` | `auto` | 256/256 |
| 10688 | `bf16` | `fp8_e4m3` | `bf16` | `auto` | 256/256 |
| 10683 | `mxfp8` | `auto` | `bf16` | `auto` | 255/256 |
| 10686 | `mxfp8` | `fp8_e4m3` | `mxfp8` | `auto` | 256/256 |
| 10681 | `nvfp4` | `auto` | `bf16` | `auto` | 256/256 |
| 10687 | `nvfp4` | `fp4_e4m3_block16` | `nvfp4` | `auto` | 256/256 |
| 10685 | `nvfp4` | `fp8_e4m3` | `nvfp4` | `auto` | 256/256 |

The positive step exited successfully. Each control process exited with status 42. The wrapper verified the count and rollout digest before returning success.

Job 10681 used the saved NVFP4 rollout from serving job 10617. Only Miles changed between snapshots. Both replays produced byte-identical positive and control predictions. The totals count each prompt once.

## 4. Unit tests

```bash test
set -euo pipefail
export PYTHONPATH="$REPRO/flashinfer-site:$REPRO/deps:$REPRO/te:$REPRO/miles:$REPRO/bridge/src:$REPRO/bridge/3rdparty/Megatron-LM:$REPRO/sglang/python"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 MAMBA_DETERMINISTIC=1
export NVTE_FLASH_ATTN=1 NVTE_FLASH_ATTN_V2=0 NVTE_FLASH_ATTN_V3=0 NVTE_FLASH_ATTN_V4=1
export NVTE_UNFUSED_ATTN=0 NVTE_FUSED_ATTN=0
"$P" - <<'PYTHON'
import os
from pathlib import Path
from importlib.util import find_spec
from runpy import run_path
root = Path(os.environ["REPRO"]) / "flashinfer-site" / "flashinfer"
if Path(find_spec("flashinfer").origin).resolve() != (root / "__init__.py").resolve():
    raise RuntimeError("wrong FlashInfer package")
build = run_path(str(root / "_build_meta.py"))
if build["__version__"] != "0.7.8.post1" or build["__git_commit__"] != "220e7eb0f7d0028c137c200906c494b9736fff24":
    raise RuntimeError("wrong FlashInfer build")
print("FLASHINFER", build["__git_commit__"])
PYTHON
cd "$REPRO/miles"
"$P" -m pytest -q -p no:cacheprovider tests/fast/backends/megatron_utils/lora/native/test_muse_glimmer.py \
  tests/fast/backends/training_utils/loss/hub/test_response_precision.py \
  tests/fast/backends/training_utils/test_true_on_policy_data_log_dtype.py \
  tests/fast/miles_plugins/models/test_muse_glimmer_*.py
```

On CPU the pinned trainer tree passed 67 tests. Sixteen device-dependent tests were skipped. Job 10621 passed all 83 tests on one B300 with Miles `a466ab3fdee`.

## 5. Scope of the trainer test

Section 3 constructs `muse_glimmer_model_provider` directly. It enables batch invariance, loads the BF16 release and runs packed replay on one GPU. The control changes one precision setting. These commands do not update weights or launch the distributed training driver.

**Correction to the earlier launch instructions.** The previous `train.py` flags do not work on this stack. Miles and its pinned Megatron-LM dependency both register `--wandb-run-id`, which stops argument parsing. There is also a separate incompatibility. Miles requires true-on-policy mode for FP32 rollout log-probabilities, and this Megatron backend rejects that mode. Adding `--true-on-policy-mode` cannot fix the launch. The timing and replay experiments used direct calls to the model and loss functions.

For the update tests, jobs 10585, 10587 and 10588 each used six 64-token samples from each of four screenshots. The harness assigned advantages of −1 and +1 according to sample index, clipped the global gradient norm to 1 and took one AdamW step with FP32 master weights, learning rate 1e-5 and zero weight decay. It exported the resulting BF16 checkpoint and synced it to the server. The pre-sync and post-sync comparisons each used 48 sequences of 64 tokens. This tests the weight transfer. No task reward was measured.

A separate CPU check compared all 29,776,626,688 BF16 values in each export with the initial release. The changed fractions were 41.44% for BF16, 39.74% for NVFP4 and 41.11% for MXFP8 with FP8 KV. Each job changed the same 1,345 of 1,436 Hugging Face tensors. In each of 52 text layers the trainer packs Q, K, V and gate together and also packs the MLP gate and up projections together. This gives 1,137 changed tensors out of 1,228 in the trainer. The other 91 tensors retained their BF16 values. This file comparison cannot establish whether individual gradients were correct or whether task performance improved.

## Limits

- `nvfp4` and `mxfp8` run at TP 1 without LoRA. `install_precision` raises an error otherwise, and Miles has no command-line flag for it yet.
- The learning rate is a test parameter. No safe rate or preference for LoRA follows from this experiment.
- The 13 global layers use FlashInfer's kernel in the forward pass and FlashAttention-4 in the backward pass. Matching replay scores alone does not establish that the mixed backward computes the right gradient. The step times and the BF16 training checks used FlashAttention-4 for both.
- The rollout attention forward does not support context parallelism.
- A rollout with a quantized KV cache needs `--kv-cache-dtype-skip-layers sliding_window`. The trainer does not match FP8 KV on the sliding-window layers.
- One host only.
- Megatron-Bridge is archived. The same model fixes for Megatron-LM are on its [own branch](https://github.com/bzhng-development/Megatron-LM/tree/glimmer/zero-kl-work), for when Miles moves to a newer Megatron-LM.
