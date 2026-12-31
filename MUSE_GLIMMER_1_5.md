# Muse Glimmer 1.5 training in Miles: BF16, NVFP4 and MXFP8

Train the BF16 checkpoint `meta-models/Muse-Glimmer-1.5-30B` with Megatron and score every sampled token with zero KL against the SGLang rollout. The weights and gradients stay in BF16. With `install_precision` the forward pass quantizes them the way the rollout engine does at load. There is no PR or issue for this work yet.

**Status, 31 December 2026:** moved to the 31 December nightly image. The commands below are being rerun on it.

**Pipeline:** SGLang samples and returns FP32 log probabilities → Miles replays the same tokens → scores match exactly → backward and optimizer in BF16/FP32 → the updated BF16 weights go back to SGLang, which quantizes them again.

The serving recipe, speed and accuracy results are in the [SGLang branch](https://github.com/bzhng-development/sglang/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md). This file covers the trainer.

## Results

All runs used B300 SXM6 GPUs in one host.

### KL against the rollout

FP32 log-probabilities over the full 202,048-token vocabulary are compared bit for bit. Identical bits give a KL divergence of exactly 0.

| Check | BF16 | `nvfp4` | `mxfp8` |
| --- | --- | --- | --- |
| Text and image prompts, separate and packed, 1 GPU | KL 0 | KL 0 with the previous kernels, 36 positions. Rerun queued | KL 0, 36 positions |
| Same prompts scored by the BF16 trainer (control) | | Max KL 0.0946 | Max KL 0.0086 |
| One backward pass | Finite gradients | Finite gradients for every trainable weight | Finite gradients for every trainable weight |
| 132 sampled training actions, 1/2/4/8 GPUs | KL 0, 264 positions each | Not supported yet | Not supported yet |
| Decoder LoRA training | Yes | Not supported yet | Not supported yet |

The NVFP4 and MXFP8 matrix multiplies call the same FlashInfer kernels as SGLang, so this check covers packing, scales and model code but does not test those kernels independently.

### BF16 step time on one GPU

Three seeds and 21 timed updates per row. Each update samples 32 one-token actions from four screens and trains a rank-32 adapter. `Native` uses ordinary SGLang and Miles kernels, and its scores differ between rollout and trainer.

| Path | Rollout, s | Train, s | Weight sync, s | Step, s | Step throughput | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 1.222 | 2.887 | 0.086 | 4.195 | 100% | 160.1 |
| Bit exact | 1.297 | 2.882 | 0.088 | 4.267 | 98.3% | 159.6 |

Rollout alone reached 94.2% of native. Weight sync took 2.1% of the step. All 1,056 sampled log probabilities matched in the bit-exact path and none matched in the native path.

### BF16 learning checks

- Ten updates run straight through matched five updates, a restart and five more, for LoRA and for full-weight training. Weights and optimizer state were identical.
- Over 100 updates on two repeated browser tasks, successes per ten updates rose from 21 to 135 of 160 with frozen vision and from 18 to 134 of 160 with trainable vision.
- On 128 held-out rule tasks the starting model solved 0, the frozen-vision run 2 and the trainable-vision run 3. The runs show that training works. They do not show general improvement.

The browser tasks and their training loop are not part of this branch. No training run has used NVFP4 or MXFP8 yet.

## 1. Environment

| Component | Version |
| --- | --- |
| Docker image | `radixark/miles:dev-202612311231` |
| Image digest | `sha256:c6039da3211f20743ac41834b31a2b37050011749c0076daaf46acc6dc37e828` |
| Miles | `5d16965903a824595dad0d0c460d5441ebe190ad` |
| Megatron-Bridge | `7ec93daf3a741398b2b74901e3bfab01bd210b44` |
| Megatron-LM | `935fd60fc6234ab98c92437e20f91296e3be5e6a`, the Bridge submodule |
| SGLang | `99d5fd69768f77c6731b1b488c4d0382b3412319` |
| FlashInfer | `733c30240b630fc63d6d0beaca2eb9250a14863b`, based on v0.7.8.post1 |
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
git -C "$REPRO/miles" checkout --detach 5d16965903a824595dad0d0c460d5441ebe190ad
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/Megatron-Bridge.git "$REPRO/bridge"
git -C "$REPRO/bridge" checkout --detach 7ec93daf3a741398b2b74901e3bfab01bd210b44
git -C "$REPRO/bridge" submodule update --init --depth 1 3rdparty/Megatron-LM

uv pip install --python "$P" --target "$REPRO/deps" --no-deps transformers==5.23.0
(cd "$REPRO/flashinfer" && FLASHINFER_BUILD_NO_PIP=1 \
  uv pip install --python "$P" --no-deps --no-build-isolation .)
# Precompiled kernels must match the fork's version to be used.
uv pip install --python "$P" --no-deps --index-url https://flashinfer.ai/whl flashinfer-cubin==0.7.8.post1
uv pip install --python "$P" --no-deps --index-url https://flashinfer.ai/whl/cu134 \
  flashinfer-jit-cache==0.7.8.post1+cu134 flashinfer-jit-cache-sm103a==0.7.8.post1+cu134
```

## 3. Compare the trainer with a saved rollout

First run the SGLang recipe with one GPU. Its check writes `rollout-$RECIPE.json`. Stop the server before starting the trainer on the same GPU.

```bash score
export MODEL=${MODEL:-$REPRO/model} RECIPE=${RECIPE:-nvfp4}
export ROLLOUT=${ROLLOUT:-$REPRO/rollout-$RECIPE.json}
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
from miles_plugins.models.muse_glimmer import MODEL_PROVIDER
from miles_plugins.models.muse_glimmer.precision import install_precision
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
        scores = torch.log_softmax(logits[0, span, : config.vocab_size].float(), dim=-1)
        chosen = scores.gather(1, torch.tensor(row["output"], device="cuda")[:, None])[:, 0].cpu()
        different += int((chosen != torch.tensor(row["logprobs"], dtype=torch.float32)).sum())
        total += len(row["output"])
print(f"{recipe}: {different} of {total} log probabilities differ")
dist.destroy_process_group()
raise SystemExit(different != 0)
PY
"$P" -m torch.distributed.run --standalone --nproc_per_node=1 "$REPRO/score.py"
```

Expected output is `0 of 256 log probabilities differ` for each recipe. To confirm that the check can fail, score the NVFP4 rollout with the BF16 trainer:

```bash negative
RECIPE=bf16 ROLLOUT="$REPRO/rollout-nvfp4.json" \
  "$P" -m torch.distributed.run --standalone --nproc_per_node=1 "$REPRO/score.py"
```

This should report differences.

## 4. Unit tests

```bash test
cd "$REPRO/miles"
"$P" -m pytest -q tests/fast/backends/megatron_utils/lora/native/test_muse_glimmer.py \
  tests/fast/backends/training_utils/loss/hub/test_response_precision.py \
  tests/fast/backends/training_utils/test_true_on_policy_data_log_dtype.py
```

20 tests passed, without using a GPU.

## 5. Training flags

BF16 training takes these flags on top of a normal Miles launch. See `docs/advanced/lora.md` for the LoRA targets.

```bash
--custom-model-provider-path miles_plugins.models.muse_glimmer.provider.muse_glimmer_model_provider \
--megatron-to-hf-mode raw --transformer-impl transformer_engine \
--sglang-rl-on-policy-target megatron --sglang-rl-on-policy-fp32-logprobs
```

`--hf-checkpoint` and `--ref-load` both point to the BF16 checkpoint. The timings above came from a smaller loop that calls the same Miles model, loss and weight-transfer code. A full `train.py` run with these flags is untested.

## Limits

- NVFP4 and MXFP8 training runs on one GPU without LoRA. `install_precision` raises an error otherwise, and Miles has no command-line flag for it yet.
- An NVFP4 or MXFP8 optimizer step followed by a weight sync to SGLang is untested.
- One host only.
- Megatron-Bridge is archived. The same fixes for Megatron-LM are on its [own branch](https://github.com/bzhng-development/Megatron-LM/tree/glimmer/zero-kl-work), for when Miles moves to a newer Megatron-LM.
