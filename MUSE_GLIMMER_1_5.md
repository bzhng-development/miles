# Muse Glimmer 1.5 on Miles: BF16, NVFP4 and MXFP8

RL training of `meta-models/Muse-Glimmer-1.5-30B` on Megatron with zero KL against the SGLang rollout. Weights and gradients stay in BF16. For `nvfp4` and `mxfp8`, `install_precision` replaces the forward of each quantized layer with the rollout's arithmetic. There is no PR or issue for this work yet.

**Status, 1 January 2027:** the serve, check, benchmark and trainer scoring commands ran as written on the 31 December nightly with the commits pinned below. The setup ran as written on an earlier commit of this branch. For these commits the checkouts were updated and FlashInfer was reinstalled.

**Pipeline:** SGLang rollout with FP32 log-probabilities → packed replay in Miles → KL check → loss, backward and optimizer step → BF16 weight sync → SGLang repacks to NVFP4 or MXFP8.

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
- **Log-softmax:** the FP32 true-on-policy loss calls FlashInfer's `log_softmax(..., batch_invariant=True)`, the same kernel as the rollout, with the exact gradient. This applies to all three recipes.

## Results

One host with B300 SXM6 GPUs. KL was measured on the image in section 1 for all three recipes. The multi-GPU trainer check and the step times were measured on the 15 December nightly with FlashInfer 0.7.7.

### KL against the rollout

The trainer replays the sampled tokens. Its FP32 log-probabilities over the full 202,048-token vocabulary are compared with the rollout bit for bit. Identical bits give a KL divergence of exactly 0.

| Check | `bf16` | `nvfp4` | `mxfp8` |
| --- | --- | --- | --- |
| Text and image prompts, separate and packed, 1 GPU | KL 0, 36 positions | KL 0, 36 positions | KL 0, 36 positions |
| The same prompts, FP8 KV on the 13 global layers | KL 0, 36 positions | KL 0, 36 positions | KL 0, 36 positions |
| The same prompts, NVFP4 KV on the 13 global layers | KL 0, 36 positions | KL 0, 36 positions | Not tested |
| 132 sampled actions on four real screenshots, 64 tokens each, packed in threes | 0 of 8,448 log-probabilities differ | 0 of 8,448 differ, also with NVFP4 KV | 0 of 8,448 differ, with FP8 KV |
| BF16 trainer on the same rollout (control) | | Max KL 0.0997 | Max KL 0.0039 |
| Trainer at TP 2, 4 and 8 | KL 0 on an earlier commit, before the global layers moved to FlashInfer | Not supported | Not supported |
| Backward pass | Finite gradients | Finite gradients for every trainable weight | Finite gradients for every trainable weight |
| One optimizer step on all weights, weight sync into the running server, then 48 new samples of 64 tokens | 0 of 3,072 log-probabilities differ | 0 of 3,072 differ | 0 of 3,072 differ, with FP8 KV |
| The same 48 samples, trainer with the weights from before the step (control) | 3,069 of 3,072 differ | 3,072 of 3,072 differ | 3,070 of 3,072 differ |
| Decoder LoRA | Supported. KL was last checked before the global layers moved to FlashInfer | Not supported | Not supported |

SGLang and Miles call the same FlashInfer GEMMs, attention and log-softmax. A KL of 0 therefore validates packing, scales and model code, but it is not an independent check of those kernels. RMSNorm is separate on each side: Transformer Engine in the trainer and FlashInfer's fused kernel in the rollout.

### BF16 step time

One GPU, rank-32 LoRA, three seeds with 21 timed updates in total. Each update samples 32 actions with about 524 input tokens and 1 output token each. `Default` uses the stock kernels on both sides. `Batch invariant` uses the kernels of this branch.

| Kernels | Rollout, s | Train, s | Weight sync, s | Step, s | Step throughput | Peak memory, GiB | Actions with a log-probability mismatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 1.222 | 2.887 | 0.086 | 4.195 | 100% | 160.1 | 1,056 of 1,056 |
| Batch invariant | 1.297 | 2.882 | 0.088 | 4.267 | 98.3% | 159.6 | 0 of 1,056 |

Rollout throughput alone is 94.2% of default. These are short prompts, so the split between rollout and training will differ for long contexts.

### BF16 training checks

- **Resume:** ten updates in one run match five updates, a restart and five more. Weights and optimizer state are bit-identical, for LoRA and for full-weight training.
- **Learning:** over 100 updates on two repeated tasks, successes per ten updates rose from 21 to 135 of 160 with frozen vision and from 18 to 134 of 160 with trainable vision.
- **Generalization:** not shown. On 128 held-out rule tasks the base model solved 0, the frozen-vision run 2 and the trainable-vision run 3.

This was a small functional test. Each task is two saved screenshots, and each action is one token that picks a numbered button, so the gain only shows that the model learned four fixed answers. The tasks and their training loop are not part of this branch. `nvfp4` and `mxfp8` have only run the single optimizer step in the table above.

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

## 3. Check KL against a rollout

Run the SGLang recipe with `TP=1` and the same `RECIPE` and `KV` first. Its batch-invariance check writes `rollout-$RECIPE-$KV.json`. Stop the server before starting the trainer on the same GPU.

The script packs two requests per batch, replays the sampled tokens and compares the FP32 log-probability of each one. `RECIPE` is `bf16`, `nvfp4` or `mxfp8`. `KV` is `auto`, `fp8_e4m3` or `fp4_e4m3_block16`. `install_rollout_attention` runs the 13 global layers on the rollout's FlashInfer attention kernel and rounds their K and V as the rollout stores them. FlashAttention-4 computes their backward pass. The model provider already installs it with BF16 KV in batch-invariant mode, so only a quantized KV cache needs the explicit call.

```bash score
export MODEL=${MODEL:-$REPRO/model} RECIPE=${RECIPE:-nvfp4} KV=${KV:-auto}
export ROLLOUT=${ROLLOUT:-$REPRO/rollout-$RECIPE-$KV.json}
export PYTHONPATH="$REPRO/deps:$REPRO/te:$REPRO/miles:$REPRO/bridge/src:$REPRO/bridge/3rdparty/Megatron-LM:$REPRO/sglang/python"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 MAMBA_DETERMINISTIC=1

cat > "$REPRO/score.py" <<'PY'
import json, os
from types import SimpleNamespace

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

model_path, recipe, rollout = os.environ["MODEL"], os.environ["RECIPE"], os.environ["ROLLOUT"]
torch.cuda.set_device(0)
dist.init_process_group("nccl", device_id=torch.device("cuda", 0))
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
install_rollout_attention(base, os.environ["KV"])

rows = json.load(open(rollout))
different = total = 0
# Two requests of different length per pack, unlike any batch the server used.
for pack in zip(rows[::2], rows[1::2]):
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
    for row, span in zip(pack, spans):
        chosen = compute_log_probs(
            logits[0, span].float(), torch.tensor(row["output"], device="cuda"), None,
            true_on_policy_mode=True, vocab_size=config.vocab_size,
        ).cpu()
        different += int((chosen != torch.tensor(row["logprobs"], dtype=torch.float32)).sum())
        total += len(row["output"])
print(f"{recipe}: {different} of {total} log probabilities differ")
dist.destroy_process_group()
raise SystemExit(different != 0)
PY
"$P" -m torch.distributed.run --standalone --nproc_per_node=1 "$REPRO/score.py"
```

Expected output is `0 of 256 log probabilities differ` for each recipe. As a control, score the NVFP4 rollout with the BF16 trainer:

```bash negative
RECIPE=bf16 KV=auto ROLLOUT="$REPRO/rollout-nvfp4-auto.json" \
  "$P" -m torch.distributed.run --standalone --nproc_per_node=1 "$REPRO/score.py"
```

This must report mismatches.

## 4. Unit tests

```bash test
cd "$REPRO/miles"
"$P" -m pytest -q tests/fast/backends/megatron_utils/lora/native/test_muse_glimmer.py \
  tests/fast/backends/training_utils/loss/hub/test_response_precision.py \
  tests/fast/backends/training_utils/test_true_on_policy_data_log_dtype.py \
  tests/fast/miles_plugins/models/test_muse_glimmer_kv_cache.py
```

26 tests pass on CPU. The log-softmax gradient test needs a GPU. It is skipped there and passes on B300.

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
- The optimizer-step check is one AdamW step at a learning rate of 1e-5 on 24 sampled actions with synthetic rewards, on 1 GPU, with weights synced through disk. It covers the update path, not learning.
- The global layers use FlashInfer's kernel in the forward pass and FlashAttention-4 in the backward pass. The optimizer-step check above uses that split. The step times and the BF16 training checks used FlashAttention-4 for both.
- The rollout attention forward does not support context parallelism.
- A rollout with a quantized KV cache needs `--kv-cache-dtype-skip-layers sliding_window`. The trainer does not match FP8 KV on the sliding-window layers.
- One host only.
- Megatron-Bridge is archived. The same model fixes for Megatron-LM are on its [own branch](https://github.com/bzhng-development/Megatron-LM/tree/glimmer/zero-kl-work), for when Miles moves to a newer Megatron-LM.
