/**
 * TrainSmith — a first-order planning calculator for distributed LLM training.
 *
 * Answers the questions that usually require burning GPU hours to discover:
 * does this model fit, how should ZeRO/TP/PP/DP be arranged, how much
 * activation memory remains, and what parallel config should I launch?
 *
 * Formulas follow standard practice:
 *  - mixed-precision AdamW state: 16 bytes/param (fp16 weights+grads, fp32 master + m + v)
 *  - activation memory per layer (Korthikanti et al. 2022): s*b*h*(34 + 5*a*s/h) bytes
 *  - training compute: ~6 * N * tokens FLOPs
 * These are estimates for planning, not measurements.
 */

export const GIB = 1024 ** 3;

export const GPUS = {
  'a100-40': { id: 'a100-40', label: 'A100 40GB', memoryGb: 40, bf16Tflops: 312 },
  'a100-80': { id: 'a100-80', label: 'A100 80GB', memoryGb: 80, bf16Tflops: 312 },
  'h100-80': { id: 'h100-80', label: 'H100 80GB', memoryGb: 80, bf16Tflops: 989 },
  'h200-141': { id: 'h200-141', label: 'H200 141GB', memoryGb: 141, bf16Tflops: 989 },
  'b200-192': { id: 'b200-192', label: 'B200 192GB', memoryGb: 192, bf16Tflops: 2250 },
  'l40s-48': { id: 'l40s-48', label: 'L40S 48GB', memoryGb: 48, bf16Tflops: 362 },
  'rtx4090-24': { id: 'rtx4090-24', label: 'RTX 4090 24GB', memoryGb: 24, bf16Tflops: 165 },
};

export const PRECISIONS = {
  bf16: { id: 'bf16', weightBytes: 2, gradBytes: 2, optimizerBytes: 12 },
  fp16: { id: 'fp16', weightBytes: 2, gradBytes: 2, optimizerBytes: 12 },
  fp32: { id: 'fp32', weightBytes: 4, gradBytes: 4, optimizerBytes: 8 },
  fp8: { id: 'fp8', weightBytes: 1, gradBytes: 2, optimizerBytes: 12 },
};

export const RECOMPUTE_FACTORS = { none: 1.0, selective: 0.4, full: 0.1 };

export const MODEL_PRESETS = {
  'llama-3.1-8b': { id: 'llama-3.1-8b', label: 'Llama 3.1 8B', layers: 32, hidden: 4096, heads: 32, kvHeads: 8, intermediate: 14336, vocab: 128256 },
  'llama-3.1-70b': { id: 'llama-3.1-70b', label: 'Llama 3.1 70B', layers: 80, hidden: 8192, heads: 64, kvHeads: 8, intermediate: 28672, vocab: 128256 },
  'llama-3.1-405b': { id: 'llama-3.1-405b', label: 'Llama 3.1 405B', layers: 126, hidden: 16384, heads: 128, kvHeads: 8, intermediate: 53248, vocab: 128256 },
  'qwen2.5-7b': { id: 'qwen2.5-7b', label: 'Qwen2.5 7B (approx)', layers: 28, hidden: 3584, heads: 28, kvHeads: 4, intermediate: 18944, vocab: 152064 },
  'gpt3-175b': { id: 'gpt3-175b', label: 'GPT-3 175B (approx)', layers: 96, hidden: 12288, heads: 96, kvHeads: 96, intermediate: 49152, vocab: 50257 },
};

/** Approximately count transformer parameters from architecture dimensions. */
export function estimateParams({ layers, hidden, heads, kvHeads = heads, intermediate = 4 * hidden, vocab = 32000 } = {}) {
  for (const [k, v] of Object.entries({ layers, hidden, heads, kvHeads, intermediate, vocab })) {
    if (!Number.isFinite(v) || v <= 0) throw new Error(`${k} must be a positive number`);
  }
  const attnPerLayer = hidden * hidden + 2 * hidden * (hidden * kvHeads / heads) + hidden * hidden;
  const mlpPerLayer = 3 * hidden * intermediate;
  const normsPerLayer = 2 * hidden;
  const perLayer = attnPerLayer + mlpPerLayer + normsPerLayer;
  return Math.round(layers * perLayer + 2 * vocab * hidden + hidden);
}

export function resolveModel(spec) {
  if (typeof spec === 'string') {
    const preset = MODEL_PRESETS[spec];
    if (!preset) throw new Error(`Unknown model "${spec}". Run "trainsmith models" to see presets.`);
    const params = preset.params ?? estimateParams(preset);
    return { ...preset, params };
  }
  if (!spec || typeof spec !== 'object') throw new Error('model must be a preset id or architecture object');
  const merged = {
    id: spec.id || 'custom',
    label: spec.label || spec.id || 'Custom model',
    layers: spec.layers,
    hidden: spec.hidden,
    heads: spec.heads,
    kvHeads: spec.kvHeads ?? spec.heads,
    intermediate: spec.intermediate ?? (spec.hidden ? 4 * spec.hidden : undefined),
    vocab: spec.vocab ?? 32000,
  };
  if (![merged.layers, merged.hidden, merged.heads].every((v) => Number.isFinite(v) && v > 0)) {
    throw new Error('custom model needs layers, hidden, and heads (plus optional kvHeads, intermediate, vocab)');
  }
  merged.params = spec.params ?? estimateParams(merged);
  if (!Number.isFinite(merged.params) || merged.params <= 0) throw new Error('params must be positive');
  return merged;
}

export function resolveGpu(gpu) {
  if (gpu && typeof gpu === 'object') {
    if (!Number.isFinite(gpu.memoryGb) || gpu.memoryGb <= 0) throw new Error('gpu.memoryGb must be positive');
    return { id: gpu.id || 'custom', label: gpu.label || 'Custom GPU', memoryGb: gpu.memoryGb, bf16Tflops: gpu.bf16Tflops ?? 500 };
  }
  const preset = GPUS[gpu];
  if (!preset) throw new Error(`Unknown GPU "${gpu}". Available: ${Object.keys(GPUS).join(', ')}`);
  return preset;
}

export function activationBytes({ model, seqLen, microBatch, recompute = 'none', tp = 1 }) {
  const { layers, hidden, heads } = model;
  const s = seqLen;
  const b = microBatch;
  const h = hidden;
  const a = heads;
  const perLayer = s * b * h * (34 + (5 * a * s) / h);
  const factor = RECOMPUTE_FACTORS[recompute];
  return Math.ceil((layers * perLayer * factor) / tp);
}

export function stateMemoryBytes({ model, precision = 'bf16', zeroStage = 0, tp = 1, pp = 1, dp = 1 }) {
  const p = PRECISIONS[precision];
  if (!p) throw new Error(`Unknown precision "${precision}". Use bf16, fp16, fp32, or fp8.`);
  const paramsPerGpu = model.params / (tp * pp);
  const weights = (paramsPerGpu * p.weightBytes) / (zeroStage === 3 ? dp : 1);
  const grads = (paramsPerGpu * p.gradBytes) / (zeroStage >= 2 ? dp : 1);
  const optimizer = (paramsPerGpu * p.optimizerBytes) / (zeroStage >= 1 ? dp : 1);
  return { weightsBytes: Math.ceil(weights), gradsBytes: Math.ceil(grads), optimizerBytes: Math.ceil(optimizer) };
}

function validateConfig({ model, gpus, seqLen, microBatch, precision, zeroStage, tp, pp, recompute, gpu }) {
  const errors = [];
  const warnings = [];
  if (!Number.isInteger(gpus) || gpus < 1) errors.push('gpus must be a positive integer');
  if (!Number.isInteger(seqLen) || seqLen < 1) errors.push('seqLen must be a positive integer');
  if (!Number.isInteger(microBatch) || microBatch < 1) errors.push('microBatch must be a positive integer');
  if (!PRECISIONS[precision]) errors.push(`unknown precision "${precision}"`);
  if (![0, 1, 2, 3].includes(zeroStage)) errors.push('zeroStage must be 0, 1, 2, or 3');
  if (!RECOMPUTE_FACTORS[recompute]) errors.push('recompute must be none, selective, or full');
  if (!Number.isInteger(tp) || tp < 1) errors.push('tp must be a positive integer');
  if (!Number.isInteger(pp) || pp < 1) errors.push('pp must be a positive integer');
  if (Number.isInteger(tp) && Number.isInteger(pp) && Number.isInteger(gpus) && gpus % (tp * pp) !== 0) {
    errors.push(`gpus (${gpus}) must be divisible by tp*pp (${tp * pp})`);
  }
  if (Number.isInteger(tp) && model.heads % tp !== 0) errors.push(`tp (${tp}) must divide attention heads (${model.heads})`);
  if (Number.isInteger(pp) && model.layers % pp !== 0) errors.push(`pp (${pp}) must divide layers (${model.layers})`);
  if (Number.isInteger(tp) && Number.isInteger(pp) && Number.isInteger(gpus) && tp * pp > gpus) {
    errors.push(`tp*pp (${tp * pp}) exceeds gpus (${gpus})`);
  }
  if (gpu && Number.isFinite(gpu.memoryGb) && zeroStage === 3 && gpus / (tp * pp) === 1) {
    warnings.push('ZeRO-3 has no effect with a single data-parallel replica (dp=1)');
  }
  return { errors, warnings };
}

export function planTraining(options = {}) {
  const {
    model: modelSpec,
    gpu: gpuSpec = 'h100-80',
    gpus = 8,
    seqLen = 4096,
    microBatch = 1,
    precision = 'bf16',
    zeroStage = 0,
    tp = 1,
    pp = 1,
    recompute = 'none',
    overheadGb = 1.5,
    mfu = 0.4,
  } = options;
  const model = resolveModel(modelSpec);
  const gpu = resolveGpu(gpuSpec);
  const dp = Number.isInteger(gpus) && Number.isInteger(tp) && Number.isInteger(pp) && tp * pp > 0 && gpus % (tp * pp) === 0 ? gpus / (tp * pp) : 1;
  const { errors, warnings } = validateConfig({ model, gpus, seqLen, microBatch, precision, zeroStage, tp, pp, recompute, gpu });
  if (!(overheadGb >= 0)) errors.push('overheadGb must be >= 0');

  const safePrecision = PRECISIONS[precision] ? precision : 'bf16';
  const safeRecompute = RECOMPUTE_FACTORS[recompute] !== undefined ? recompute : 'none';
  const safeZero = [0, 1, 2, 3].includes(zeroStage) ? zeroStage : 0;
  const state = stateMemoryBytes({ model, precision: safePrecision, zeroStage: safeZero, tp, pp, dp });
  const actBytes = errors.length === 0 ? activationBytes({ model, seqLen, microBatch, recompute: safeRecompute, tp }) : 0;
  const overheadBytes = Math.max(0, overheadGb) * GIB;
  const totalBytes = state.weightsBytes + state.gradsBytes + state.optimizerBytes + actBytes + overheadBytes;
  const capacityBytes = gpu.memoryGb * GIB;
  const headroomBytes = capacityBytes - totalBytes;
  const fits = errors.length === 0 && totalBytes <= capacityBytes;
  const tokensPerStep = microBatch * dp * seqLen;
  const flopsPerStep = 6 * model.params * tokensPerStep;
  const estStepSeconds = errors.length === 0 && gpus > 0 && gpu.bf16Tflops > 0
    ? flopsPerStep / (gpus * gpu.bf16Tflops * 1e12 * Math.max(0.01, Math.min(1, mfu)))
    : null;

  const gb = (bytes) => Number((bytes / GIB).toFixed(3));
  return {
    model: { id: model.id, label: model.label, params: model.params, layers: model.layers, hidden: model.hidden, heads: model.heads },
    gpu: { id: gpu.id, label: gpu.label, memoryGb: gpu.memoryGb, bf16Tflops: gpu.bf16Tflops },
    config: {
      gpus, dp, tp, pp, zeroStage, precision, recompute, seqLen, microBatch,
      globalBatch: microBatch * dp,
      tokensPerStep,
      mfu,
    },
    memory: {
      weightsGb: gb(state.weightsBytes),
      gradsGb: gb(state.gradsBytes),
      optimizerGb: gb(state.optimizerBytes),
      activationsGb: gb(actBytes),
      overheadGb: Number(overheadGb.toFixed(3)),
      totalGb: gb(totalBytes),
      capacityGb: gpu.memoryGb,
      headroomGb: gb(headroomBytes),
      utilizationPct: Number(((totalBytes / capacityBytes) * 100).toFixed(1)),
      fits,
    },
    compute: {
      flopsPerStep,
      estStepSeconds: estStepSeconds === null ? null : Number(estStepSeconds.toFixed(2)),
      estTokensPerSec: estStepSeconds ? Number((tokensPerStep / estStepSeconds).toFixed(1)) : null,
    },
    valid: errors.length === 0,
    errors,
    warnings,
    megatronArgs: buildMegatronArgs({ model, gpus, tp, pp, microBatch, seqLen, precision, recompute, zeroStage }),
  };
}

export function buildMegatronArgs({ model, gpus, tp, pp, microBatch, seqLen, precision, recompute, zeroStage }) {
  const dp = gpus / (tp * pp);
  const args = [
    '--tensor-model-parallel-size', String(tp),
    '--pipeline-model-parallel-size', String(pp),
    '--num-layers', String(model.layers),
    '--hidden-size', String(model.hidden),
    '--num-attention-heads', String(model.heads),
    '--seq-length', String(seqLen),
    '--micro-batch-size', String(microBatch),
    '--global-batch-size', String(microBatch * dp),
    '--train-iters', '1000',
    precision === 'fp32' ? '--fp32' : precision === 'fp16' ? '--fp16' : '--bf16',
  ];
  if (recompute === 'selective') args.push('--recompute-activations');
  if (recompute === 'full') args.push('--recompute-granularity', 'full');
  if (zeroStage && zeroStage >= 1) args.push('--use-distributed-optimizer');
  return args.join(' ');
}

const RECOMPUTE_RANK = { none: 0, selective: 1, full: 2 };

/**
 * Search valid parallel configurations and return the cheapest one that fits.
 */
export function autoPlan(options = {}) {
  const model = resolveModel(options.model);
  const gpu = resolveGpu(options.gpu || 'h100-80');
  const gpus = options.gpus ?? 8;
  if (!Number.isInteger(gpus) || gpus < 1) throw new Error('gpus must be a positive integer');
  const tpCandidates = [];
  const ppCandidates = [];
  for (let tp = 1; tp <= Math.min(8, gpus); tp++) if (gpus % tp === 0 && model.heads % tp === 0) tpCandidates.push(tp);
  for (let pp = 1; pp <= Math.min(model.layers, gpus); pp++) if (gpus % pp === 0 && model.layers % pp === 0) ppCandidates.push(pp);
  const results = [];
  for (const tp of tpCandidates) {
    for (const pp of ppCandidates) {
      if (gpus % (tp * pp) !== 0) continue;
      for (const zeroStage of [0, 1, 2, 3]) {
        for (const recompute of ['none', 'selective', 'full']) {
          const report = planTraining({ ...options, model, gpu, gpus, tp, pp, zeroStage, recompute });
          if (!report.valid) continue;
          results.push({
            rank: RECOMPUTE_RANK[recompute] * 10 + zeroStage * 3 + (pp > 1 ? 2 : 0) + tp / 16,
            report,
          });
        }
      }
    }
  }
  const fitting = results.filter((r) => r.report.memory.fits).sort((a, b) => a.rank - b.rank || a.report.memory.totalGb - b.report.memory.totalGb);
  if (fitting.length > 0) return { found: true, alternatives: fitting.length, plan: fitting[0].report };
  const best = results.sort((a, b) => a.report.memory.totalGb - b.report.memory.totalGb)[0];
  if (!best) throw new Error('No valid parallel configuration exists for these inputs');
  return { found: false, alternatives: 0, plan: best.report };
}
