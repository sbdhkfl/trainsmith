#!/usr/bin/env node
import { readFileSync } from 'node:fs';
import { planTraining, autoPlan, GPUS, MODEL_PRESETS, PRECISIONS, resolveModel } from '../src/index.js';

const argv = process.argv.slice(2);
const command = argv[0] && !argv[0].startsWith('-') ? argv[0] : 'help';
const rest = command === 'help' ? argv : argv.slice(1);

function flag(name, fallback) {
  const i = rest.indexOf(`--${name}`);
  if (i === -1) return fallback;
  const v = rest[i + 1];
  return v === undefined || v.startsWith('--') ? true : v;
}
const has = (name) => rest.includes(`--${name}`);
function fail(msg) { console.error(`trainsmith: ${msg}`); process.exit(1); }

function num(name, fallback) {
  const v = flag(name);
  if (v === undefined) return fallback;
  const n = Number(v);
  if (!Number.isFinite(n)) fail(`--${name} expects a number, got "${v}"`);
  return n;
}

function resolveModelArg() {
  const m = flag('model', 'llama-3.1-8b');
  if (typeof m !== 'string') fail('--model expects a preset id or a JSON file path');
  if (MODEL_PRESETS[m]) return m;
  try {
    return JSON.parse(readFileSync(m, 'utf8'));
  } catch {
    // maybe a path that failed: report clearly
    try { JSON.parse(m); return JSON.parse(m); } catch { fail(`unknown model "${m}". Run "trainsmith models" for presets or pass a JSON file.`); }
  }
}

function resolveGpuArg() {
  const g = flag('gpu', 'h100-80');
  if (typeof g !== 'string') fail('--gpu expects a preset id or a memory size in GB');
  if (GPUS[g]) return g;
  const n = Number(g);
  if (Number.isFinite(n) && n > 0) return { id: `custom-${n}`, label: `Custom ${n}GB GPU`, memoryGb: n, bf16Tflops: num('tflops', 500) };
  fail(`unknown gpu "${g}". Available: ${Object.keys(GPUS).join(', ')} or a number of GB`);
}

function optionsFromFlags() {
  return {
    model: resolveModelArg(),
    gpu: resolveGpuArg(),
    gpus: num('gpus', 8),
    seqLen: num('seq', 4096),
    microBatch: num('micro-batch', 1),
    precision: flag('precision', 'bf16'),
    zeroStage: num('zero', 0),
    tp: num('tp', 1),
    pp: num('pp', 1),
    recompute: flag('recompute', 'none'),
    overheadGb: num('overhead-gb', 1.5),
    mfu: num('mfu', 0.4),
  };
}

function bar(value, max, width = 26) {
  const filled = Math.max(0, Math.min(width, Math.round((value / max) * width)));
  return '█'.repeat(filled) + '░'.repeat(width - filled);
}

function printPlan(report) {
  const c = report.config;
  const m = report.memory;
  console.log(`\n${report.model.label} (${(report.model.params / 1e9).toFixed(2)}B params) · ${report.gpu.label} × ${c.gpus}`);
  console.log('─'.repeat(66));
  console.log(`  parallelism   TP=${c.tp}  PP=${c.pp}  DP=${c.dp}  ZeRO-${c.zeroStage}  recompute=${c.recompute}`);
  console.log(`  batch         micro=${c.microBatch}  global=${c.globalBatch}  tokens/step=${c.tokensPerStep.toLocaleString()}  ${c.precision}`);
  console.log('');
  for (const [label, value] of [['weights', m.weightsGb], ['grads', m.gradsGb], ['optimizer', m.optimizerGb], ['activations', m.activationsGb], ['overhead', m.overheadGb]]) {
    console.log(`  ${label.padEnd(12)} ${String(value.toFixed(2)).padStart(7)} GB  ${bar(value, m.capacityGb)}`);
  }
  console.log('');
  console.log(`  total         ${m.totalGb.toFixed(2)} / ${m.capacityGb} GB (${m.utilizationPct}%) · headroom ${m.headroomGb.toFixed(2)} GB`);
  console.log(`  verdict       ${m.fits ? 'FITS' : 'DOES NOT FIT'}`);
  if (report.compute.estStepSeconds !== null) {
    console.log(`  compute       ~${report.compute.estStepSeconds}s/step @ ${Math.round(c.mfu * 100)}% MFU · ~${report.compute.estTokensPerSec.toLocaleString()} tok/s`);
  }
  for (const w of report.warnings) console.log(`  warning       ${w}`);
  for (const e of report.errors) console.log(`  ERROR         ${e}`);
  console.log(`\n  suggested launch args:\n  ${report.megatronArgs}`);
  console.log('');
}

function usage() {
  console.log(`trainsmith — distributed LLM training planner

Usage:
  trainsmith plan --model llama-3.1-8b --gpus 8 --gpu h100-80 [--seq 4096] [--micro-batch 1]
                  [--precision bf16] [--zero 3] [--tp 1] [--pp 1] [--recompute none|selective|full] [--json]
  trainsmith auto --model llama-3.1-70b --gpus 32 --gpu h200-141 [--seq 4096] [--json]
  trainsmith models
  trainsmith gpus

Examples:
  trainsmith plan --model llama-3.1-8b --gpus 8 --gpu h100-80 --zero 3 --recompute selective
  trainsmith auto --model llama-3.1-70b --gpus 32 --gpu h200-141 --seq 8192
  trainsmith plan --model my-model.json --gpus 64 --gpu b200-192

--model accepts a preset id or a JSON file: {"layers": 32, "hidden": 4096, "heads": 32, "kvHeads": 8, "intermediate": 14336, "vocab": 128256}
--gpu accepts a preset id or a memory size in GB (with optional --tflops N).
`);
}

if (command === 'models') {
  const rows = Object.values(MODEL_PRESETS).map((p) => { const m = resolveModel(p.id); return { id: p.id, label: p.label, paramsB: (m.params / 1e9).toFixed(1), layers: p.layers, hidden: p.hidden, heads: p.heads }; });
  if (has('json')) console.log(JSON.stringify(rows, null, 2));
  else for (const r of rows) console.log(`${r.id.padEnd(16)} ${r.label.padEnd(24)} ~${r.paramsB}B  L${r.layers} H${r.hidden} A${r.heads}`);
  process.exit(0);
}

if (command === 'gpus') {
  const rows = Object.values(GPUS);
  if (has('json')) console.log(JSON.stringify(rows, null, 2));
  else for (const g of rows) console.log(`${g.id.padEnd(12)} ${g.label.padEnd(16)} ${g.memoryGb}GB  ${g.bf16Tflops} TFLOPS`);
  process.exit(0);
}

if (command === 'plan') {
  let opts;
  try { opts = optionsFromFlags(); } catch (e) { fail(e.message); }
  let report;
  try { report = planTraining(opts); } catch (e) { fail(e.message); }
  if (has('json')) console.log(JSON.stringify(report, null, 2));
  else printPlan(report);
  process.exit(0);
}

if (command === 'auto') {
  let opts;
  try { opts = optionsFromFlags(); } catch (e) { fail(e.message); }
  let result;
  try { result = autoPlan(opts); } catch (e) { fail(e.message); }
  if (has('json')) { console.log(JSON.stringify(result, null, 2)); process.exit(0); }
  console.log(result.found ? `Found ${result.alternatives} fitting configuration(s); best:` : 'No configuration fits — closest attempt:');
  printPlan(result.plan);
  process.exit(result.found ? 0 : 1);
}

if (command === 'help' || argv[0] === '--help' || argv[0] === '-h' || argv.length === 0) {
  usage();
  process.exit(0);
}
fail(`unknown command "${command}". Run "trainsmith --help".`);
