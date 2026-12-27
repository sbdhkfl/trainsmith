import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import {
  GIB, GPUS, MODEL_PRESETS, PRECISIONS, RECOMPUTE_FACTORS, estimateParams, resolveModel,
  activationBytes, stateMemoryBytes, planTraining, autoPlan, buildMegatronArgs,
} from '../src/index.js';

const here = dirname(fileURLToPath(import.meta.url));
const cli = join(here, '..', 'bin', 'trainsmith.js');

test('estimateParams matches a hand-computed toy transformer', () => {
  const spec = { layers: 1, hidden: 4, heads: 2, kvHeads: 1, intermediate: 8, vocab: 10 };
  // per layer: q(16) + k,v(2*4*(4*1/2)=16) + o(16) + mlp(3*4*8=96) + norms(8) = 152
  // embeddings: 2*10*4 = 80; final norm: 4
  assert.equal(estimateParams(spec), 152 + 80 + 4);
  assert.throws(() => estimateParams({ ...spec, heads: 0 }), /positive/);
});

test('model presets resolve close to published parameter counts', () => {
  const m8 = resolveModel('llama-3.1-8b');
  assert.ok(Math.abs(m8.params - 8.03e9) / 8.03e9 < 0.03, `got ${m8.params}`);
  const m70 = resolveModel('llama-3.1-70b');
  assert.ok(Math.abs(m70.params - 70.6e9) / 70.6e9 < 0.05, `got ${m70.params}`);
  assert.ok(resolveModel('llama-3.1-405b').params > 3e11);
  assert.ok(MODEL_PRESETS['qwen2.5-7b']);
  assert.throws(() => resolveModel('missing'), /Unknown model/);
  assert.throws(() => resolveModel({ params: 1e9 }), /needs layers/);
});

test('mixed-precision AdamW state uses 16 bytes per parameter', () => {
  const model = resolveModel('llama-3.1-8b');
  const s0 = stateMemoryBytes({ model, precision: 'bf16', zeroStage: 0, tp: 1, pp: 1, dp: 8 });
  assert.equal(s0.weightsBytes, Math.ceil(model.params * 2));
  assert.equal(s0.gradsBytes, Math.ceil(model.params * 2));
  assert.equal(s0.optimizerBytes, Math.ceil(model.params * 12));
  assert.equal(s0.weightsBytes + s0.gradsBytes + s0.optimizerBytes, Math.ceil(model.params * 16));
  assert.equal(PRECISIONS.fp32.weightBytes, 4);
});

test('ZeRO stages shard the expected state tensors across DP replicas', () => {
  const model = resolveModel('llama-3.1-8b');
  const dp = 8;
  const z0 = stateMemoryBytes({ model, zeroStage: 0, dp });
  const z1 = stateMemoryBytes({ model, zeroStage: 1, dp });
  const z2 = stateMemoryBytes({ model, zeroStage: 2, dp });
  const z3 = stateMemoryBytes({ model, zeroStage: 3, dp });
  assert.equal(z1.weightsBytes, z0.weightsBytes);
  assert.equal(z1.gradsBytes, z0.gradsBytes);
  assert.equal(z1.optimizerBytes, Math.ceil(z0.optimizerBytes / dp));
  assert.equal(z2.gradsBytes, Math.ceil(z0.gradsBytes / dp));
  assert.equal(z2.optimizerBytes, Math.ceil(z0.optimizerBytes / dp));
  assert.equal(z3.weightsBytes, Math.ceil(z0.weightsBytes / dp));
  assert.ok(z3.weightsBytes + z3.gradsBytes + z3.optimizerBytes < z2.weightsBytes + z2.gradsBytes + z2.optimizerBytes);
});

test('TP and PP shard parameters per GPU', () => {
  const model = resolveModel('llama-3.1-8b');
  const single = stateMemoryBytes({ model, zeroStage: 0, tp: 1, pp: 1, dp: 1 });
  const sharded = stateMemoryBytes({ model, zeroStage: 0, tp: 4, pp: 2, dp: 1 });
  const perGpu = single.weightsBytes + single.gradsBytes + single.optimizerBytes;
  const shardedTotal = sharded.weightsBytes + sharded.gradsBytes + sharded.optimizerBytes;
  assert.ok(Math.abs(shardedTotal - Math.ceil(perGpu / 8)) < 10);
});

test('activation memory follows the scaling formula and recompute/TP reductions', () => {
  const model = resolveModel('llama-3.1-8b');
  const base = activationBytes({ model, seqLen: 1024, microBatch: 1, recompute: 'none', tp: 1 });
  const expected = Math.ceil(model.layers * 1024 * model.hidden * (34 + (5 * model.heads * 1024) / model.hidden));
  assert.equal(base, expected);
  assert.equal(activationBytes({ model, seqLen: 1024, microBatch: 1, recompute: 'selective', tp: 1 }), Math.ceil(expected * 0.4));
  assert.equal(activationBytes({ model, seqLen: 1024, microBatch: 1, recompute: 'full', tp: 1 }), Math.ceil(expected * 0.1));
  assert.equal(activationBytes({ model, seqLen: 1024, microBatch: 1, recompute: 'none', tp: 8 }), Math.ceil(expected / 8));
  assert.ok(activationBytes({ model, seqLen: 2048, microBatch: 1 }) > base);
  assert.ok(activationBytes({ model, seqLen: 1024, microBatch: 2 }) > base);
  assert.ok(RECOMPUTE_FACTORS.none > RECOMPUTE_FACTORS.selective);
});

test('planTraining produces a full memory breakdown and fits verdict', () => {
  const r = planTraining({ model: 'llama-3.1-8b', gpu: 'h100-80', gpus: 8, seqLen: 2048, microBatch: 1, zeroStage: 3, recompute: 'selective' });
  assert.equal(r.valid, true);
  assert.equal(r.errors.length, 0);
  assert.equal(r.config.dp, 8);
  assert.equal(r.config.globalBatch, 8);
  assert.equal(r.config.tokensPerStep, 8 * 2048);
  assert.equal(r.memory.fits, true);
  assert.ok(r.memory.headroomGb > 0);
  assert.equal(r.memory.capacityGb, 80);
  assert.ok(r.memory.weightsGb > 0 && r.memory.gradsGb > 0 && r.memory.optimizerGb > 0 && r.memory.activationsGb > 0);
  assert.ok(r.compute.flopsPerStep > 0);
  assert.ok(r.compute.estStepSeconds > 0);
  assert.ok(r.compute.estTokensPerSec > 0);
  assert.match(r.megatronArgs, /--tensor-model-parallel-size 1/);
  assert.match(r.megatronArgs, /--pipeline-model-parallel-size 1/);
  assert.match(r.megatronArgs, /--global-batch-size 8/);
  assert.match(r.megatronArgs, /--bf16/);
  assert.match(r.megatronArgs, /--use-distributed-optimizer/);
});

test('planTraining flags OOM and validation errors', () => {
  const oom = planTraining({ model: 'llama-3.1-405b', gpu: 'rtx4090-24', gpus: 8, seqLen: 4096, zeroStage: 0 });
  assert.equal(oom.valid, true);
  assert.equal(oom.memory.fits, false);
  assert.ok(oom.memory.headroomGb < 0);

  const badTp = planTraining({ model: 'llama-3.1-8b', gpu: 'h100-80', gpus: 8, tp: 3 });
  assert.equal(badTp.valid, false);
  assert.ok(badTp.errors.some((e) => /divide attention heads/.test(e)));
  assert.equal(badTp.memory.fits, false);

  const badPp = planTraining({ model: 'llama-3.1-8b', gpus: 8, pp: 3 });
  assert.equal(badPp.valid, false);
  assert.ok(badPp.errors.some((e) => /divide layers/.test(e)));

  const badGpu = planTraining({ model: 'llama-3.1-8b', gpus: 8, tp: 4, pp: 4 });
  assert.equal(badGpu.valid, false);
  assert.ok(badGpu.errors.some((e) => /exceeds gpus|divisible/.test(e)));

  const badPrecision = planTraining({ model: 'llama-3.1-8b', precision: 'int4' });
  assert.equal(badPrecision.valid, false);
  assert.ok(badPrecision.errors.some((e) => /precision/.test(e)));
});

test('more GPUs and higher MFU improve estimated step time', () => {
  const a = planTraining({ model: 'llama-3.1-8b', gpus: 8, gpu: 'h100-80', zeroStage: 3, recompute: 'selective' });
  const b = planTraining({ model: 'llama-3.1-8b', gpus: 16, gpu: 'h100-80', zeroStage: 3, recompute: 'selective' });
  assert.ok(b.compute.estTokensPerSec > a.compute.estTokensPerSec);
  assert.equal(b.compute.estStepSeconds, a.compute.estStepSeconds);
  const c = planTraining({ model: 'llama-3.1-8b', gpus: 8, gpu: 'h100-80', mfu: 0.6, zeroStage: 3, recompute: 'selective' });
  assert.ok(c.compute.estStepSeconds < a.compute.estStepSeconds);
});

test('autoPlan finds a fitting config for 70B on 32xH200 but not 8xA100-40', () => {
  const good = autoPlan({ model: 'llama-3.1-70b', gpu: 'h200-141', gpus: 32, seqLen: 4096, microBatch: 1 });
  assert.equal(good.found, true);
  assert.equal(good.plan.memory.fits, true);
  assert.ok(good.alternatives >= 1);
  assert.equal(good.plan.valid, true);
  assert.equal(good.plan.config.tp * good.plan.config.pp * good.plan.config.dp, 32);

  const bad = autoPlan({ model: 'llama-3.1-70b', gpu: 'a100-40', gpus: 8, seqLen: 4096, microBatch: 1 });
  assert.equal(bad.found, false);
  assert.equal(bad.plan.memory.fits, false);
});

test('buildMegatronArgs encodes parallelism, precision and recompute', () => {
  const model = resolveModel('llama-3.1-70b');
  const args = buildMegatronArgs({ model, gpus: 32, tp: 4, pp: 4, microBatch: 2, seqLen: 8192, precision: 'bf16', recompute: 'full' });
  assert.match(args, /--tensor-model-parallel-size 4/);
  assert.match(args, /--pipeline-model-parallel-size 4/);
  assert.match(args, /--global-batch-size 4/);
  assert.match(args, /--seq-length 8192/);
  assert.match(args, /--recompute-granularity full/);
  const fp16 = buildMegatronArgs({ model, gpus: 8, tp: 1, pp: 1, microBatch: 1, seqLen: 1024, precision: 'fp16', recompute: 'selective' });
  assert.match(fp16, /--fp16/);
  assert.match(fp16, /--recompute-activations/);
});

test('CLI plan, auto, models and gpus', () => {
  const plan = spawnSync(process.execPath, [cli, 'plan', '--model', 'llama-3.1-8b', '--gpus', '8', '--gpu', 'h100-80', '--zero', '3', '--recompute', 'selective', '--json'], { encoding: 'utf8' });
  assert.equal(plan.status, 0, plan.stderr);
  const report = JSON.parse(plan.stdout);
  assert.equal(report.memory.fits, true);
  assert.equal(report.gpu.id, 'h100-80');

  const auto = spawnSync(process.execPath, [cli, 'auto', '--model', 'llama-3.1-70b', '--gpus', '32', '--gpu', 'h200-141', '--json'], { encoding: 'utf8' });
  assert.equal(auto.status, 0, auto.stderr);
  assert.equal(JSON.parse(auto.stdout).found, true);

  const models = spawnSync(process.execPath, [cli, 'models', '--json'], { encoding: 'utf8' });
  assert.equal(models.status, 0);
  assert.ok(JSON.parse(models.stdout).length >= 5);
  const gpus = spawnSync(process.execPath, [cli, 'gpus'], { encoding: 'utf8' });
  assert.match(gpus.stdout, /h200-141/);
});

test('CLI accepts custom model JSON and rejects bad input', () => {
  const dir = mkdtempSync(join(tmpdir(), 'trainsmith-'));
  try {
    const modelFile = join(dir, 'model.json');
    writeFileSync(modelFile, JSON.stringify({ layers: 12, hidden: 768, heads: 12, intermediate: 3072, vocab: 50257 }));
    const r = spawnSync(process.execPath, [cli, 'plan', '--model', modelFile, '--gpus', '2', '--gpu', '24', '--json'], { encoding: 'utf8' });
    assert.equal(r.status, 0, r.stderr);
    const report = JSON.parse(r.stdout);
    assert.equal(report.model.id, 'custom');
    assert.ok(report.model.params > 1e8);
    assert.equal(report.gpu.memoryGb, 24);
    const bad = spawnSync(process.execPath, [cli, 'plan', '--model', 'does-not-exist'], { encoding: 'utf8' });
    assert.notEqual(bad.status, 0);
    assert.match(bad.stderr, /unknown model/i);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
