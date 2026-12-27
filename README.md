# TrainSmith

**Plan a distributed LLM training run before you book the GPUs.** TrainSmith models memory (weights, gradients, optimizer, activations, overhead) and compute (FLOPs, step time, tokens/sec) for Megatron-style 3D-parallel training, auto-searches TP/PP/ZeRO/recompute combinations that fit, explains why invalid configs fail, and emits the Megatron-LM flags to launch them.

[![CI](https://github.com/sbdhkfl/trainsmith/actions/workflows/ci.yml/badge.svg)](https://github.com/sbdhkfl/trainsmith/actions/workflows/ci.yml)
[![Pages](https://github.com/sbdhkfl/trainsmith/actions/workflows/pages.yml/badge.svg)](https://github.com/sbdhkfl/trainsmith/actions/workflows/pages.yml)
[![Live planner](https://img.shields.io/badge/demo-live-ef4444)](https://sbdhkfl.github.io/trainsmith/)

> Part of the **Mag 7 series** — one improved or goal-aligned open-source project per Magnificent Seven company.

---

## Why this exists (Mag 7 analysis: NVIDIA)

NVIDIA's most-watched open-source repos are about **scaling AI training/inference on GPUs** and the **agent/tooling ecosystem** around accelerated computing:

| Repository | Stars | What it is | NVIDIA's goal it serves |
| --- | ---: | --- | --- |
| [`NVIDIA/Megatron-LM`](https://github.com/NVIDIA/Megatron-LM) | ~18.9k | Framework for large-scale transformer training with TP/PP/DP/ZeRO | Train the largest models efficiently |
| [`NVIDIA/SkillSpector`](https://github.com/NVIDIA/SkillSpector) | ~30.8k | Security/analysis tooling for AI agent skills (per star-ranked API search) | Trustworthy AI agents |
| [`NVIDIA/NemoClaw`](https://github.com/NVIDIA/NemoClaw) | ~23.3k | Agent sandbox/blueprint tooling | Safe agentic AI |
| [`NVIDIA/auto-ontology`](https://github.com/NVIDIA/auto-ontology) | ~21.0k | Automated ontology generation (LLM/knowledge tooling) | Enterprise AI knowledge |
| [`NVIDIA/open-gpu-kernel-modules`](https://github.com/NVIDIA/open-gpu-kernel-modules) | ~17.8k | Open Linux GPU kernel modules | Open GPU platform |

**The gap:** Megatron-LM gives you the distributed engine, but launching a 70B/405B run requires answering a pile of coupled config questions: *How many GPUs? Which parallelism? Does batch 1 at 8K sequence fit with selective recompute? How fast will a step be at 45% MFU? Why did my 32-GPU H200 plan fail — TP not dividing heads, PP not dividing layers, or ZeRO stage?* Teams burn GPU-hours on failed launches and spreadsheet math. A single wrong flag can cost a multi-node job its first hour.

**TrainSmith** is a zero-dependency preflight planner: memory + compute estimates, a constraint validator, an auto-search over TP ∈ {1,2,4,8}, PP divisors, ZeRO 0–3 and recompute modes, and generated Megatron arguments. It is explicitly an **analytical model**, not a profiler — designed to get you to a sane starting config in seconds, then verify on hardware.

## What it does

- **Memory model** — weights/grads/optimizer bytes by precision (bf16/fp16: 2/2/12 bytes per param; fp32: 4/4/8; fp8: 1/2/12), ZeRO stages 0–3 sharding, activation memory with selective/full recomputation, sequence length, micro-batch and tensor parallelism (`layers × s × b × h × (34 + 5·a·s/h) / tp × recomputeFactor`), plus overhead and capacity/headroom/utilization
- **Compute model** — FLOPs per step (`6 × params × tokens`), estimated step seconds from GPU TFLOPs × MFU, tokens/sec
- **Validation** — GPU count divisible by `tp × pp`, `tp` divides attention heads, `pp` divides layers; catches impossible configs and records reasons
- **Auto-plan** — searches valid TP/PP/ZeRO/recompute combinations and ranks by preference (less recompute → lower ZeRO → less PP → smaller TP), returning alternatives and the chosen plan
- **Megatron arg generation** — `--tensor-model-parallel-size`, `--pipeline-model-parallel-size`, `--use-distributed-optimizer`, recompute flags, precision flags, global batch/micro-batch, seq length
- **Presets** — models: `llama-3.1-8b`, `llama-3.1-70b`, `llama-3.1-405b`, `qwen2.5-7b`, `gpt3-175b` (plus JSON model specs); GPUs: `a100-40`, `a100-80`, `h100-80`, `h200-141`, `b200-192`, `l40s-48`, `rtx4090-24` (plus `--gpu <GB> --tflops <N>`)
- **CLI** — `plan`, `auto`, `models`, `gpus`, `--json`
- **Browser planner** — <https://sbdhkfl.github.io/trainsmith/>

## Quick start

```bash
git clone https://github.com/sbdhkfl/trainsmith
cd trainsmith

node bin/trainsmith.js models
node bin/trainsmith.js gpus

node bin/trainsmith.js plan --model llama-3.1-8b --gpus 8 --gpu h100-80 --zero 3 --recompute selective
node bin/trainsmith.js auto --model llama-3.1-70b --gpus 32 --gpu h200-141 --seq 8192
node bin/trainsmith.js plan --model my-model.json --gpus 64 --gpu b200-192 --json
```

`--model` accepts a preset id or a JSON file:

```json
{ "layers": 32, "hidden": 4096, "heads": 32, "kvHeads": 8, "intermediate": 14336, "vocab": 128256 }
```

`--gpu` accepts a preset id or a memory size in GB (optionally `--tflops N`). Exit code is `1` when the requested plan is invalid or does not fit; `--json` returns the full plan object with `memory`, `compute`, `config`, `valid`, `errors`, `warnings`, `megatronArgs`.

## Library

```js
import {
  planTraining, autoPlan, buildMegatronArgs,
  estimateParams, activationBytes, stateMemoryBytes, resolveModel, resolveGpu,
  MODEL_PRESETS, GPUS, PRECISIONS, RECOMPUTE_FACTORS,
} from 'trainsmith';

const plan = planTraining({
  model: 'llama-3.1-8b', gpus: 8, gpu: 'h100-80',
  tp: 1, pp: 1, zeroStage: 3, precision: 'bf16', recompute: 'selective',
  seqLen: 4096, microBatch: 1,
});
console.log(plan.valid, plan.memory.fits, plan.memory.totalGb, plan.compute.estTokensPerSec, plan.megatronArgs);

const best = autoPlan({ model: 'llama-3.1-70b', gpus: 32, gpu: 'h200-141', seqLen: 8192 });
```

## How it compares

| | TrainSmith | `Megatron-LM` | spreadsheet math |
| --- | --- | --- | --- |
| Zero-dependency preflight planner | ✅ | ❌ | ✅ |
| Memory: weights + grads + opt + activations | ✅ | implicit | error-prone |
| ZeRO stages 0–3 + TP/PP interactions | ✅ | engine | manual |
| Constraint validation with reasons | ✅ | at launch | manual |
| Auto-search feasible parallel configs | ✅ | ❌ | ❌ |
| Megatron args emission | ✅ | is the engine | ❌ |
| Needs GPUs to answer "will it fit?" | ❌ | ✅ | ❌ |
| Browser planner | ✅ | ❌ | ❌ |

## Tests

```bash
npm test
# 13 tests passing (node:test)
```

Tests cover parameter estimation, activation memory scaling with seq/batch/TP/recompute, state memory across precision and ZeRO stages, valid/invalid parallelism constraints (heads/layers divisibility, GPU count), auto-plan search and ranking, Megatron arg generation (including `--use-distributed-optimizer`), CLI `plan`/`auto`/`models`/`gpus` and `--json`, and custom model/GPU inputs.

## Honest limitations

- It is an **analytical estimator**, not a profiler. MFU defaults (0.45) and overhead defaults (2 GB) are starting points; real throughput varies with attention implementation (FlashAttention), kernel maturity, interconnect/NVLink topology, pipeline bubbles, data-loader stalls and checkpointing.
- Activation formula uses standard transformer approximations (`34 + 5·a·s/h` per layer per token, scaled by recompute factor). MoE, sliding-window attention, MLA and non-standard architectures need custom modeling.
- ZeRO-3 is modeled as optimizer/gradient/parameter sharding per data-parallel rank; real Megatron distributed optimizer behavior and PP interaction can differ slightly.
- No interconnect, node-count or NCCL modeling; `auto` disallows TP > 8 and only searches TP ∈ {1,2,4,8}, PP divisors, ZeRO 0–3, recompute none/selective/full.
- Always confirm with a short real run and `nvidia-smi` / Megatron logs before committing a long job.

## License

MIT © 2026 sbdhkfl. Not affiliated with NVIDIA. "NVIDIA", "Megatron-LM" and GPU names are trademarks of their respective owners.
