/**
 * Qwen4 service control — pure Node helpers shared by the DSH plugin and the
 * manual CLI.
 *
 * The model is served by /data/qwen4/serve_qwen4.sh on 127.0.0.1:8100.
 * This module starts that script as a detached process, records its state,
 * waits for /health, and stops it again without relying on a shell pipeline
 * or a fixed pid.
 */

import { execFile, spawn } from 'node:child_process';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import http from 'node:http';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';

/** Model variants selectable in the UI and CLI. */
export const DEFAULT_MODEL_VARIANTS = Object.freeze([
  Object.freeze({
    id: 'original',
    label: '原版',
    modelDir: '/data/models/Qwen4-35B-A3B-FP8',
    modelName: 'Qwen4-35B-A3B-FP8',
  }),
  Object.freeze({
    id: 'uncensored',
    label: 'Uncensored 1.8',
    modelDir: '/data/models/Qwen4-35B-A3B-Uncensored-FP8/fp8',
    modelName: 'Qwen4-35B-A3B-FP8',
  }),
]);

/** Default variant id: original Qwen4 unless the profile overrides it. */
export const DEFAULT_MODEL_VARIANT = 'original';

/** Defaults matching cordis.patch.yml. */
export const DEFAULTS = Object.freeze({
  serveScript: '/data/qwen4/serve_qwen4.sh',
  serveShell: '/bin/bash',
  bindHost: '127.0.0.1',
  modelDir: DEFAULT_MODEL_VARIANTS[0].modelDir,
  modelName: DEFAULT_MODEL_VARIANTS[0].modelName,
  modelVariants: DEFAULT_MODEL_VARIANTS,
  defaultVariant: DEFAULT_MODEL_VARIANT,
  port: 8100,
  context: 1048576,
  // Speculative decoding: DFlash2 by default (2026-12-22); set specMethod to
  // 'mtp' to fall back to the model's built-in MTP head.
  specMethod: 'dflash',
  draftModel: '/mnt/nvme/models/Qwen4-35B-A3B-DFlash2',
  dflashTokens: 7,
  // QSA ring needs round_up(4 + 7, 4) = 12 rows; the block size must divide
  // the mamba page, and 2304 is the measured minimum for 7 draft tokens.
  dflashBlockSize: 2304,
  languageModelOnly: true,
  mtp: 3,
  indexShare: true,
  gpuMemory: 0.9,
  seqs: 4,
  batchTokens: 4096,
  moeBackend: 'auto',
  pleGpu: false,
  ssdOffload: false,
  dualGpus: [0, 1],
  logDir: '/data/qwen4',
  stateFile: '',
  waitSeconds: 480,
  unloadWaitSeconds: 60,
  tailLines: 8,
  gpuHeadroomMiB: 2048,
});

/** GPUs whose used memory is at or below this are considered idle. */
export const IDLE_GPU_MIB = 1024;
/** Pids whose exit is an intentional unload, not a startup/runtime failure. */
const intentionalStops = new Set();
/** Per-process startup log parsing cache for KV memory (log text can be large). */
const kvLogCache = new Map();
/** Poll interval while waiting for health or process exit. */
const POLL_MS = 2000;
/** A SIGTERM wait must leave time to escalate to SIGKILL. */
const KILL_GRACE_MS = 8000;

function expandHome(value) {
  if (value === '~') return os.homedir();
  if (value.startsWith('~/')) return path.join(os.homedir(), value.slice(2));
  return value;
}

function text(value, fallback) {
  return typeof value === 'string' && value.trim() !== '' ? value.trim() : fallback;
}

function integer(value, fallback, min, max) {
  return typeof value === 'number' && Number.isInteger(value) && value >= min && value <= max
    ? value
    : fallback;
}

function numberIn(value, fallback, min, max) {
  return typeof value === 'number' && Number.isFinite(value) && value >= min && value <= max
    ? value
    : fallback;
}

function bool(value, fallback) {
  return typeof value === 'boolean' ? value : fallback;
}

function dshHome() {
  return text(process.env.DSH_HOME, path.join(os.homedir(), '.dsh'));
}

function normalizeGpus(value, fallback) {
  if (!Array.isArray(value)) return [...fallback];
  const parsed = value.map((entry) => (typeof entry === 'number' ? entry : Number.parseInt(String(entry), 10)));
  if (parsed.length !== 2 || parsed.some((entry) => !Number.isInteger(entry) || entry < 0)
    || parsed[0] === parsed[1]) {
    return [...fallback];
  }
  return parsed;
}

/** Normalize configured model variants, keeping declaration order. */
function normalizeModelVariants(value) {
  const list = Array.isArray(value) ? value : [];
  const seen = new Set();
  const variants = [];
  for (const entry of list) {
    if (entry === null || typeof entry !== 'object' || Array.isArray(entry)) continue;
    const id = text(entry.id, '');
    const modelDir = text(entry.modelDir, '');
    if (id === '' || modelDir === '' || seen.has(id)) continue;
    seen.add(id);
    variants.push({
      id,
      label: text(entry.label, id),
      modelDir: path.resolve(expandHome(modelDir)),
      modelName: text(entry.modelName, DEFAULTS.modelName),
    });
  }
  return variants.length > 0
    ? variants
    : DEFAULT_MODEL_VARIANTS.map((variant) => ({ ...variant }));
}

/**
 * Resolve the row config with defaults and bounds.
 * @param rawConfig - Loader-provided config.
 * @returns Normalized settings.
 */
export function resolveConfig(rawConfig = {}) {
  const source = rawConfig !== null && typeof rawConfig === 'object' && !Array.isArray(rawConfig)
    ? rawConfig
    : {};
  const home = dshHome();
  const stateFile = path.resolve(expandHome(text(
    source.stateFile,
    path.join(home, 'qwen4-service', 'state.json'),
  )));
  let modelVariants;
  if (Array.isArray(source.modelVariants) && source.modelVariants.length > 0) {
    modelVariants = normalizeModelVariants(source.modelVariants);
  } else if (source.modelDir !== undefined || source.modelName !== undefined) {
    // Legacy single-model config: expose it as one selectable variant.
    modelVariants = [{
      id: 'default',
      label: text(source.modelName, 'Default'),
      modelDir: path.resolve(expandHome(text(source.modelDir, DEFAULTS.modelDir))),
      modelName: text(source.modelName, DEFAULTS.modelName),
    }];
  } else {
    modelVariants = normalizeModelVariants(DEFAULT_MODEL_VARIANTS);
  }
  const defaultVariant = modelVariants.some((variant) => variant.id === source.defaultVariant)
    ? source.defaultVariant
    : modelVariants[0].id;
  const defaultModel = modelVariants.find((variant) => variant.id === defaultVariant);
  return {
    serveScript: path.resolve(expandHome(text(source.serveScript, DEFAULTS.serveScript))),
    serveShell: path.resolve(expandHome(text(source.serveShell, DEFAULTS.serveShell))),
    bindHost: text(source.bindHost, DEFAULTS.bindHost),
    modelDir: defaultModel.modelDir,
    modelName: defaultModel.modelName,
    modelVariants,
    defaultVariant,
    port: integer(source.port, DEFAULTS.port, 1, 65535),
    context: integer(source.context, DEFAULTS.context, 1024, 4 * 1024 * 1024),
    specMethod: source.specMethod === 'mtp' ? 'mtp' : DEFAULTS.specMethod,
    draftModel: path.resolve(expandHome(text(source.draftModel, DEFAULTS.draftModel))),
    dflashTokens: integer(source.dflashTokens, DEFAULTS.dflashTokens, 1, 16),
    dflashBlockSize: integer(source.dflashBlockSize, DEFAULTS.dflashBlockSize, 16, 8192),
    languageModelOnly: bool(source.languageModelOnly, DEFAULTS.languageModelOnly),
    mtp: integer(source.mtp, DEFAULTS.mtp, 0, 8),
    indexShare: bool(source.indexShare, DEFAULTS.indexShare),
    gpuMemory: numberIn(source.gpuMemory, DEFAULTS.gpuMemory, 0.5, 0.98),
    seqs: integer(source.seqs, DEFAULTS.seqs, 1, 64),
    batchTokens: integer(source.batchTokens, DEFAULTS.batchTokens, 1, 131072),
    moeBackend: text(source.moeBackend, DEFAULTS.moeBackend),
    pleGpu: bool(source.pleGpu, DEFAULTS.pleGpu),
    ssdOffload: bool(source.ssdOffload, DEFAULTS.ssdOffload),
    dualGpus: normalizeGpus(source.dualGpus, DEFAULTS.dualGpus),
    logDir: path.resolve(expandHome(text(source.logDir, DEFAULTS.logDir))),
    stateFile,
    waitSeconds: integer(source.waitSeconds, DEFAULTS.waitSeconds, 0, 720),
    unloadWaitSeconds: integer(source.unloadWaitSeconds, DEFAULTS.unloadWaitSeconds, 0, 180),
    tailLines: integer(source.tailLines, DEFAULTS.tailLines, 0, 40),
    gpuHeadroomMiB: integer(source.gpuHeadroomMiB, DEFAULTS.gpuHeadroomMiB, 0, 16384),
  };
}

/** Return a canonical ok=false tool value. */
export function fail(code, message, extra = {}) {
  return { ok: false, code, message, ...extra };
}

/** Sleep, waking early when the tool call is cancelled. */
function sleep(ms, signal) {
  return new Promise((resolve) => {
    if (signal?.aborted) {
      resolve();
      return;
    }
    const timer = setTimeout(done, ms);
    function done() {
      clearTimeout(timer);
      signal?.removeEventListener('abort', done);
      resolve();
    }
    signal?.addEventListener('abort', done, { once: true });
  });
}

/** Run a short command and capture stdout/stderr without throwing. */
function runFile(command, args, { timeoutMs = 8000, maxBuffer = 1024 * 1024 } = {}) {
  return new Promise((resolve) => {
    execFile(command, args, { timeout: timeoutMs, maxBuffer, windowsHide: true }, (error, stdout, stderr) => {
      resolve({
        ok: error === null,
        stdout: String(stdout ?? ''),
        stderr: String(stderr ?? ''),
        error: error === null ? null : (error.message || String(error)),
        code: error !== null && typeof error.code === 'number' ? error.code : null,
        killed: error !== null && error.killed === true,
      });
    });
  });
}

/** HTTP GET a local endpoint; returns status/body or a transport error. */
function httpGet(url, timeoutMs = 2500) {
  return new Promise((resolve) => {
    const request = http.get(url, { timeout: timeoutMs }, (response) => {
      let body = '';
      response.setEncoding('utf8');
      response.on('data', (chunk) => {
        if (body.length < 256 * 1024) body += chunk;
      });
      response.on('end', () => resolve({ ok: true, status: response.statusCode ?? 0, body }));
    });
    request.on('timeout', () => request.destroy(new Error('request timed out')));
    request.on('error', (error) => resolve({ ok: false, status: 0, body: '', error: error.message || String(error) }));
  });
}

/** True when something is listening on 127.0.0.1:port. */
export function isPortOpen(port, timeoutMs = 800) {
  return new Promise((resolve) => {
    const socket = net.connect({ host: '127.0.0.1', port });
    let done = false;
    const finish = (value) => {
      if (done) return;
      done = true;
      socket.destroy();
      resolve(value);
    };
    socket.setTimeout(timeoutMs, () => finish(false));
    socket.once('connect', () => finish(true));
    socket.once('error', () => finish(false));
  });
}

/** Read the tail of a text log without loading a multi-megabyte file. */
export async function tailFile(filePath, lines = 8) {
  if (!filePath || lines <= 0) return [];
  try {
    const stat = await fsp.stat(filePath);
    if (!stat.isFile() || stat.size === 0) return [];
    const length = Math.min(stat.size, 64 * 1024);
    const offset = stat.size - length;
    const handle = await fsp.open(filePath, 'r');
    try {
      const buffer = Buffer.alloc(length);
      await handle.read(buffer, 0, length, offset);
      return buffer.toString('utf8')
        .split(/\r?\n/)
        .map((line) => line.trimEnd())
        .filter((line) => line.trim() !== '')
        .slice(-lines);
    } finally {
      await handle.close();
    }
  } catch {
    return [];
  }
}

/** Read a text log, capped at maxBytes from the end. */
export async function readLogText(filePath, maxBytes = 4 * 1024 * 1024) {
  if (!filePath) return '';
  try {
    const stat = await fsp.stat(filePath);
    if (!stat.isFile() || stat.size === 0) return '';
    const length = Math.min(stat.size, maxBytes);
    const offset = stat.size - length;
    const handle = await fsp.open(filePath, 'r');
    try {
      const buffer = Buffer.alloc(length);
      await handle.read(buffer, 0, length, offset);
      return buffer.toString('utf8');
    } finally {
      await handle.close();
    }
  } catch {
    return '';
  }
}

/** Read a bounded prefix of a text log (KV startup lines are near the top). */
async function readLogHead(filePath, maxBytes = 2 * 1024 * 1024) {
  if (!filePath) return '';
  try {
    const stat = await fsp.stat(filePath);
    if (!stat.isFile() || stat.size === 0) return '';
    const length = Math.min(stat.size, maxBytes);
    const handle = await fsp.open(filePath, 'r');
    try {
      const buffer = Buffer.alloc(length);
      await handle.read(buffer, 0, length, 0);
      return buffer.toString('utf8');
    } finally {
      await handle.close();
    }
  } catch {
    return '';
  }
}

/**
 * Estimate startup progress from vLLM's own log lines.
 *
 * The launcher logs shard progress for the main weights, then the draft/MTP
 * weights, then graph capture / kernel warmup, then HTTP startup. The numbers
 * are a UI estimate, not a wall-clock ETA: it is derived only from real log
 * milestones and is marked ready once /health is 200.
 * @param logText - current startup log text.
 * @param status - current service status.
 * @returns `{percent, stage, shardsDone, shardsTotal, phase}`.
 */
export function parseStartupProgress(logText, status = 'starting') {
  let percent = 3;
  let stage = 'starting';
  let shardsDone = null;
  let shardsTotal = null;
  let phase = null;
  let weightsDone = 0;
  for (const rawLine of String(logText ?? '').split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line === '') continue;
    if (line.includes('Initializing a V1 LLM engine')) {
      percent = Math.max(percent, 8);
      stage = 'engine';
    } else if (line.includes('Loading model from scratch')) {
      percent = Math.max(percent, 10);
      stage = 'weights';
    }
    const shard = /Loading safetensors checkpoint shards:\s*(\d+)% Completed \|\s*(\d+)\/(\d+)/.exec(line);
    if (shard !== null) {
      const pct = Math.min(100, Math.max(0, Number.parseInt(shard[1], 10)));
      shardsDone = Number.parseInt(shard[2], 10);
      shardsTotal = Number.parseInt(shard[3], 10);
      if (weightsDone === 0) {
        percent = 10 + (pct / 100) * 48; // main weights: 10 -> 58
        stage = 'weights';
        phase = 'main';
      } else {
        percent = 60 + (pct / 100) * 12; // draft/MTP weights: 60 -> 72
        stage = 'draft';
        phase = 'draft';
      }
    } else if (line.includes('Loading weights took')) {
      weightsDone += 1;
      if (weightsDone === 1) {
        percent = Math.max(percent, 60);
        if (stage === 'weights') stage = 'weights';
      } else {
        percent = Math.max(percent, 72);
        stage = 'draft';
      }
      shardsDone = shardsTotal;
    } else if (line.includes('Graph capturing finished')) {
      percent = Math.max(percent, 82);
      if (stage !== 'warmup') stage = 'graph';
    } else if (line.includes('Warming up') || line.includes('Warmed up') || line.includes('Compiling CuTeDSL')) {
      percent = Math.max(percent, 86);
      stage = 'warmup';
      shardsDone = null;
    } else if (line.includes('Application startup complete')) {
      percent = Math.max(percent, 99);
      stage = 'http';
    }
  }
  if (status === 'running') {
    return { percent: 100, stage: 'ready', shardsDone: null, shardsTotal: null, phase: null };
  }
  return {
    percent: Math.min(100, Math.max(0, Math.round(percent))),
    stage,
    shardsDone,
    shardsTotal,
    phase,
  };
}

/**
 * Parse Prometheus labels from a metric sample (only simple quoted values are
 * used by vLLM's cache metrics).
 * @param raw - text inside the `{...}` label list.
 * @returns Label map.
 */
function parseMetricLabels(raw) {
  const labels = {};
  const re = /([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"((?:\\.|[^"\\])*)"/g;
  let match;
  while ((match = re.exec(raw)) !== null) {
    labels[match[1]] = match[2].replace(/\\(["\\n])/g, (_, ch) => (ch === 'n' ? '\n' : ch));
  }
  return labels;
}

function metricNumber(value) {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  if (trimmed === '' || trimmed === 'None' || trimmed === 'null') return null;
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : null;
}

/**
 * Read vLLM's Prometheus KV-cache metrics.
 *
 * `vllm:cache_config_info` carries the total KV token capacity and block
 * geometry; `vllm:kv_cache_usage_perc` is a 0..1 fraction of used KV blocks.
 * Multiple engines (data parallel) are aggregated by token weight.
 * @param text - `/metrics` response body.
 * @returns `{totalTokens, usedTokens, usagePercent, totalGiB, usedGiB, numGpuBlocks, blockSize, maxConcurrency, engines}` or null.
 */
export function parseKvCacheMetrics(text) {
  const configs = new Map();
  const usages = new Map();
  for (const rawLine of String(text ?? '').split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line === '' || line.startsWith('#')) continue;
    const match = /^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+(\S+)/.exec(line);
    if (match === null) continue;
    const [, metric, rawLabels = '', rawValue] = match;
    if (metric !== 'vllm:cache_config_info' && metric !== 'vllm:kv_cache_usage_perc') continue;
    const value = Number(rawValue);
    if (!Number.isFinite(value)) continue;
    const labels = parseMetricLabels(rawLabels);
    const engine = labels.engine ?? '0';
    if (metric === 'vllm:cache_config_info') {
      configs.set(engine, {
        totalTokens: metricNumber(labels.kv_cache_size_tokens),
        memoryBytes: metricNumber(labels.kv_cache_memory_bytes),
        numGpuBlocks: metricNumber(labels.num_gpu_blocks),
        blockSize: metricNumber(labels.block_size),
        maxConcurrency: metricNumber(labels.kv_cache_max_concurrency),
      });
    } else {
      usages.set(engine, Math.max(0, Math.min(1, value)));
    }
  }
  if (configs.size === 0 && usages.size === 0) return null;

  let totalTokens = 0;
  let tokensKnown = false;
  let totalBytes = 0;
  let bytesKnown = false;
  let numGpuBlocks = 0;
  let blocksKnown = false;
  let blockSize = null;
  let maxConcurrency = 0;
  let concurrencyKnown = false;
  for (const config of configs.values()) {
    if (config.totalTokens !== null) {
      totalTokens += config.totalTokens;
      tokensKnown = true;
    }
    if (config.memoryBytes !== null && config.memoryBytes > 0) {
      totalBytes += config.memoryBytes;
      bytesKnown = true;
    }
    if (config.numGpuBlocks !== null) {
      numGpuBlocks += config.numGpuBlocks;
      blocksKnown = true;
    }
    if (config.blockSize !== null) blockSize = blockSize === null ? config.blockSize : Math.max(blockSize, config.blockSize);
    if (config.maxConcurrency !== null) {
      maxConcurrency += config.maxConcurrency;
      concurrencyKnown = true;
    }
  }

  let usagePercent = null;
  let usedTokens = null;
  if (usages.size > 0) {
    let weighted = 0;
    let weight = 0;
    for (const [engine, usage] of usages) {
      const tokens = configs.get(engine)?.totalTokens ?? null;
      const entryWeight = tokens !== null && tokens > 0 ? tokens : 1;
      weighted += usage * entryWeight;
      weight += entryWeight;
    }
    const average = weight > 0 ? weighted / weight : 0;
    usagePercent = Number((average * 100).toFixed(4));
    if (tokensKnown) usedTokens = Math.round(totalTokens * average);
  }
  const totalGiB = bytesKnown ? Number((totalBytes / 1024 ** 3).toFixed(2)) : null;
  const usedGiB = totalGiB !== null && usagePercent !== null
    ? Number((totalGiB * usagePercent / 100).toFixed(2))
    : null;
  return {
    totalTokens: tokensKnown ? totalTokens : null,
    usedTokens,
    usagePercent,
    totalGiB,
    perGpuGiB: null,
    usedGiB,
    numGpuBlocks: blocksKnown ? numGpuBlocks : null,
    blockSize,
    maxConcurrency: concurrencyKnown ? Number(maxConcurrency.toFixed(3)) : null,
    engines: configs.size,
  };
}

/**
 * Extract KV-cache memory and token capacity from vLLM startup logs.
 * `Current kv cache memory in use is ...` is per GPU; the caller multiplies by
 * TP size to get the total across workers.
 * @param text - log text.
 * @returns `{perGpuGiB, totalTokens, maxConcurrency}` or null.
 */
export function parseKvMemoryFromLog(text) {
  const body = String(text ?? '');
  const current = [...body.matchAll(/Current kv cache memory in use is ([0-9.]+) GiB/g)]
    .map((match) => Number(match[1]))
    .filter((value) => Number.isFinite(value));
  const available = [...body.matchAll(/Available KV cache memory:\s*([0-9.]+) GiB/g)]
    .map((match) => Number(match[1]))
    .filter((value) => Number.isFinite(value));
  const perGpuGiB = current.length > 0
    ? Math.max(...current)
    : available.length > 0 ? Math.max(...available) : null;
  const tokenMatches = [...body.matchAll(/GPU KV cache size:\s*([\d,]+) tokens/g)];
  const lastTokens = tokenMatches.length > 0 ? tokenMatches[tokenMatches.length - 1][1].replace(/,/g, '') : '';
  const totalTokens = lastTokens === '' ? null : Number(lastTokens);
  const concurrencyMatches = [...body.matchAll(/Maximum concurrency for .*? per request:\s*([\d.]+)x/g)];
  const lastConcurrency = concurrencyMatches.length > 0
    ? concurrencyMatches[concurrencyMatches.length - 1][1]
    : '';
  const maxConcurrency = lastConcurrency === '' ? null : Number(lastConcurrency);
  if (perGpuGiB === null && totalTokens === null && maxConcurrency === null) return null;
  return { perGpuGiB, totalTokens, maxConcurrency };
}

/**
 * Query nvidia-smi for GPU memory.
 * @returns list of `{index, name, totalMiB, usedMiB, freeMiB}`.
 */
export async function getGpus() {
  const result = await runFile('nvidia-smi', [
    '--query-gpu=index,memory.total,memory.used,name',
    '--format=csv,noheader,nounits',
  ], { timeoutMs: 6000 });
  if (!result.ok) throw new Error(result.error || result.stderr || 'nvidia-smi failed');
  const gpus = [];
  for (const rawLine of result.stdout.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line === '') continue;
    const parts = line.split(',').map((part) => part.trim());
    if (parts.length < 4) continue;
    const index = Number.parseInt(parts[0], 10);
    const totalMiB = Number.parseInt(parts[1], 10);
    const usedMiB = Number.parseInt(parts[2], 10);
    const name = parts.slice(3).join(', ');
    if (!Number.isInteger(index) || !Number.isFinite(totalMiB) || !Number.isFinite(usedMiB)) continue;
    gpus.push({ index, name, totalMiB, usedMiB, freeMiB: totalMiB - usedMiB });
  }
  if (gpus.length === 0) throw new Error('nvidia-smi returned no GPUs');
  return gpus;
}

/** Sum a bounded read of /proc/<pid>/cmdline. */
export async function readCmdline(pid) {
  try {
    const raw = await fsp.readFile(`/proc/${pid}/cmdline`, 'utf8');
    return raw.split('\0').filter((part) => part !== '').join(' ');
  } catch {
    return '';
  }
}

/** Read /proc/<pid>/environ as a plain object. */
async function readEnviron(pid) {
  try {
    const raw = await fsp.readFile(`/proc/${pid}/environ`, 'utf8');
    const result = {};
    for (const entry of raw.split('\0')) {
      if (entry === '') continue;
      const index = entry.indexOf('=');
      if (index <= 0) continue;
      result[entry.slice(0, index)] = entry.slice(index + 1);
    }
    return result;
  } catch {
    return null;
  }
}

/** True when the pid still exists. */
export function isAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 1) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return error?.code === 'EPERM';
  }
}

/** Process group of a pid from /proc/<pid>/stat, or null. */
async function processGroupOf(pid) {
  try {
    const stat = await fsp.readFile(`/proc/${pid}/stat`, 'utf8');
    const close = stat.lastIndexOf(')');
    if (close < 0) return null;
    const fields = stat.slice(close + 2).trim().split(/\s+/);
    // fields[0]=state, [1]=ppid, [2]=pgrp, [3]=session
    const pgrp = Number.parseInt(fields[2], 10);
    return Number.isInteger(pgrp) ? pgrp : null;
  } catch {
    return null;
  }
}

/** True when a pid looks like the local vLLM Qwen4 server. */
export async function isQwenProcess(pid) {
  if (!isAlive(pid)) return false;
  const cmdline = await readCmdline(pid);
  return cmdline.includes('vllm serve') || cmdline.includes('serve_qwen4.sh')
    || (cmdline.includes('vllm') && cmdline.includes('serve'));
}

/**
 * Infer mode/GPU/model from a running vLLM process.
 * @param pid - listener or recorded pid.
 * @param fallbackPort - configured port.
 */
export async function inferService(pid, fallbackPort) {
  const cmdline = await readCmdline(pid);
  const env = await readEnviron(pid);
  const tpMatch = /--tensor-parallel-size\s+(\d+)/.exec(cmdline);
  const portMatch = /--port\s+(\d+)/.exec(cmdline);
  const modelMatch = /--served-model-name\s+(\S+)/.exec(cmdline);
  const contextMatch = /--max-model-len\s+(\d+)/.exec(cmdline);
  const modelPathMatch = /\bserve\s+(\S+)/.exec(cmdline) ?? /--model\s+(\S+)/.exec(cmdline);
  const gpuMemoryMatch = /--gpu-memory-utilization\s+([0-9.]+)/.exec(cmdline);
  const seqsMatch = /--max-num-seqs\s+(\d+)/.exec(cmdline);
  const specMatch = /--speculative-config\s+(\{[^}]*\})/.exec(cmdline);
  let mtp = null;
  let specMethod = null;
  let specTokens = null;
  let draftModel = null;
  if (specMatch !== null) {
    try {
      const parsed = JSON.parse(specMatch[1]);
      if (typeof parsed.method === 'string' && parsed.method !== '') specMethod = parsed.method;
      if (Number.isInteger(parsed.num_speculative_tokens)) specTokens = parsed.num_speculative_tokens;
      if (specMethod === 'dflash' && typeof parsed.model === 'string' && parsed.model !== '') {
        draftModel = parsed.model;
      }
      // Legacy field kept for old states/UI: speculative tokens of any method.
      mtp = specTokens;
    } catch {
      mtp = null;
      specMethod = null;
      specTokens = null;
      draftModel = null;
    }
  }
  const blockSizeMatch = /--block-size\s+(\d+)/.exec(cmdline);
  const tp = tpMatch === null ? null : Number.parseInt(tpMatch[1], 10);
  const visible = env?.CUDA_VISIBLE_DEVICES ?? env?.QWEN_GPU ?? '';
  const gpus = visible.split(',').map((part) => Number.parseInt(part.trim(), 10))
    .filter((value) => Number.isInteger(value) && value >= 0);
  const mode = tp === null ? null : (tp >= 2 ? 'dual' : 'single');
  return {
    pid,
    cmdline,
    mode,
    tp,
    gpus: gpus.length > 0 ? gpus : (tp !== null && tp >= 2 ? [0, 1] : (tp === 1 ? [0] : [])),
    port: portMatch === null ? fallbackPort : Number.parseInt(portMatch[1], 10),
    model: modelMatch === null ? null : modelMatch[1],
    modelPath: modelPathMatch === null ? null : modelPathMatch[1],
    context: contextMatch === null ? null : Number.parseInt(contextMatch[1], 10),
    mtp,
    specMethod,
    specTokens,
    draftModel,
    blockSize: blockSizeMatch === null ? null : Number.parseInt(blockSizeMatch[1], 10),
    languageModelOnly: cmdline.includes('--language-model-only'),
    gpuMemory: gpuMemoryMatch === null ? null : Number.parseFloat(gpuMemoryMatch[1]),
    seqs: seqsMatch === null ? null : Number.parseInt(seqsMatch[1], 10),
  };
}

/**
 * Find the pid listening on a local TCP port.
 * Uses ss first (iproute2) and falls back to lsof.
 */
export async function findListenerPid(port) {
  const ss = await runFile('ss', ['-ltnp'], { timeoutMs: 4000 });
  if (ss.ok) {
    for (const line of ss.stdout.split(/\r?\n/)) {
      if (!line.includes(`:${port}`)) continue;
      const pidMatch = /pid=(\d+)/.exec(line);
      if (pidMatch !== null) return Number.parseInt(pidMatch[1], 10);
    }
  }
  const lsof = await runFile('lsof', ['-t', `-iTCP:${port}`, '-sTCP:LISTEN'], { timeoutMs: 4000 });
  if (lsof.ok) {
    for (const line of lsof.stdout.split(/\r?\n/)) {
      const value = Number.parseInt(line.trim(), 10);
      if (Number.isInteger(value)) return value;
    }
  }
  return null;
}

/** Read the saved service state, if any. */
export async function readState(stateFile) {
  try {
    const raw = await fsp.readFile(stateFile, 'utf8');
    const value = JSON.parse(raw);
    return value !== null && typeof value === 'object' && !Array.isArray(value) ? value : null;
  } catch {
    return null;
  }
}

/** Atomically write the service state (0600). */
export async function writeState(stateFile, state) {
  const dir = path.dirname(stateFile);
  await fsp.mkdir(dir, { recursive: true, mode: 0o700 });
  const temporary = path.join(dir, `.state-${process.pid}-${Date.now()}.tmp`);
  await fsp.writeFile(temporary, `${JSON.stringify(state, null, 2)}\n`, { mode: 0o600 });
  await fsp.rename(temporary, stateFile);
}

/** Read the file a process writes stdout to, when it is a regular file. */
async function logPathForPid(pid) {
  try {
    const target = await fsp.readlink(`/proc/${pid}/fd/1`);
    return target.startsWith('/') ? target : null;
  } catch {
    return null;
  }
}

/**
 * Inspect the current Qwen4 service without changing anything.
 * @param config - resolved config.
 * @param options - tailLines.
 */
export async function inspectService(config, { tailLines = config.tailLines } = {}) {
  const state = await readState(config.stateFile);
  const portOpen = await isPortOpen(config.port);
  let listenerPid = null;
  let listenerOwned = false;
  if (portOpen) {
    listenerPid = await findListenerPid(config.port);
    if (listenerPid !== null) listenerOwned = await isQwenProcess(listenerPid);
  }
  let pid = listenerOwned ? listenerPid : null;
  let owned = listenerOwned;
  if (pid === null && state?.pid && await isQwenProcess(state.pid)) {
    // A state pid is authoritative only when the port is not held by another
    // process. During startup the port is usually still closed.
    if (!portOpen || listenerPid === null) {
      pid = state.pid;
      owned = true;
    }
  }
  const health = portOpen ? await httpGet(`http://127.0.0.1:${config.port}/health`) : null;
  const healthy = health?.ok === true && health.status === 200;
  let modelEntries = [];
  if (healthy) {
    const reply = await httpGet(`http://127.0.0.1:${config.port}/v1/models`);
    if (reply.ok) {
      try {
        const parsed = JSON.parse(reply.body);
        modelEntries = Array.isArray(parsed?.data)
          ? parsed.data.filter((entry) => entry !== null && typeof entry === 'object')
          : [];
      } catch {
        modelEntries = [];
      }
    }
  }
  let kvMetrics = null;
  if (healthy) {
    const metricsReply = await httpGet(`http://127.0.0.1:${config.port}/metrics`, 3000);
    if (metricsReply.ok) {
      try {
        kvMetrics = parseKvCacheMetrics(metricsReply.body);
      } catch {
        kvMetrics = null;
      }
    }
  }
  const models = modelEntries.map((entry) => entry.id).filter((id) => typeof id === 'string' && id !== '');
  const firstModel = modelEntries[0] ?? null;
  const modelInfo = firstModel === null
    ? null
    : {
        id: firstModel.id ?? null,
        root: firstModel.root ?? null,
        max_model_len: firstModel.max_model_len ?? null,
        owned_by: firstModel.owned_by ?? null,
        created: firstModel.created ?? null,
      };
  const inferred = pid === null ? null : await inferService(pid, config.port);
  const statePidMatches = state?.pid !== undefined && state?.pid !== null && state?.pid === pid;
  const stateProcessAlive = state?.pid !== undefined && state?.pid !== null
    ? await isAlive(state.pid)
    : false;
  const stateAlive = stateProcessAlive && await isQwenProcess(state.pid);
  const statePidDied = state?.pid !== undefined && state?.pid !== null && !stateProcessAlive
    && (state?.status === 'starting' || state?.status === 'running');

  let status;
  let running;
  if (portOpen && owned) {
    running = true;
    status = healthy ? 'running' : 'unhealthy';
  } else if (portOpen && listenerPid !== null && !owned) {
    running = false;
    status = 'port_in_use';
  } else if (pid !== null && stateAlive) {
    running = false;
    status = 'starting';
  } else if (statePidDied) {
    // The tracked launcher exited between polls. With wait:false there is no
    // wait loop to record the failure, so the dead state itself is the signal.
    running = false;
    status = 'failed';
  } else if (state?.status === 'failed' && !portOpen) {
    running = false;
    status = 'failed';
  } else {
    running = false;
    status = 'stopped';
  }

  const logPath = state?.logPath ?? (pid === null ? null : await logPathForPid(pid));
  const tailLog = logPath ? await tailFile(logPath, tailLines) : [];

  let gpuSnapshot = null;
  try {
    gpuSnapshot = await getGpus();
  } catch {
    gpuSnapshot = null;
  }
  const mode = inferred?.mode ?? state?.mode ?? null;
  const tp = inferred?.tp ?? state?.tp ?? (mode === null ? null : (mode === 'dual' ? 2 : 1));
  const gpus = inferred?.gpus?.length ? inferred.gpus : (Array.isArray(state?.gpus) ? state.gpus : []);
  const model = modelInfo?.id ?? inferred?.model ?? state?.model ?? config.modelName;
  const modelPath = modelInfo?.root ?? inferred?.modelPath ?? state?.modelDir ?? state?.modelPath ?? null;
  const context = modelInfo?.max_model_len ?? inferred?.context ?? state?.context ?? null;
  const mtp = inferred?.mtp ?? state?.mtp ?? null;
  const specMethod = inferred?.specMethod ?? state?.specMethod ?? null;
  const specTokens = inferred?.specTokens ?? state?.specTokens ?? null;
  const draftModel = inferred?.draftModel ?? state?.draftModel ?? null;
  const blockSize = inferred?.blockSize ?? state?.blockSize ?? null;
  const languageModelOnly = inferred?.languageModelOnly ?? state?.languageModelOnly ?? null;
  const gpuMemory = inferred?.gpuMemory ?? null;
  const seqs = inferred?.seqs ?? null;
  const startedAt = statePidMatches ? state?.startedAt ?? null : null;
  let progress = null;
  if (status === 'running') {
    progress = parseStartupProgress('', 'running');
  } else if (status === 'starting' || status === 'unhealthy' || status === 'failed') {
    const logText = logPath ? await readLogText(logPath) : '';
    progress = parseStartupProgress(logText, status);
  }
  // Match the live model path first (external services), then state.
  const variantCandidates = [modelInfo?.root, inferred?.modelPath, state?.modelPath, state?.modelDir]
    .filter((value) => typeof value === 'string' && value !== '')
    .map((value) => path.resolve(expandHome(value)));
  const matchedVariant = config.modelVariants.find((entry) => variantCandidates.includes(entry.modelDir)) ?? null;
  const stateVariant = config.modelVariants.find((entry) => entry.id === state?.variant) ?? null;
  const variant = matchedVariant ?? stateVariant;
  const variantLabel = variant?.label ?? state?.variantLabel ?? null;

  // Combine Prometheus KV metrics with the per-GPU memory reported in vLLM's
  // startup log. The log is read at most once per process/log pair.
  let logKv = null;
  if (status === 'running' && logPath) {
    const key = `${pid ?? '-'}|${logPath}`;
    if (kvLogCache.has(key)) {
      logKv = kvLogCache.get(key);
    } else {
      try {
        logKv = parseKvMemoryFromLog(await readLogHead(logPath));
      } catch {
        logKv = null;
      }
      if (kvLogCache.size >= 8) kvLogCache.delete(kvLogCache.keys().next().value);
      kvLogCache.set(key, logKv);
    }
  }
  let kvCache = null;
  if (status === 'running' && (kvMetrics !== null || logKv !== null)) {
    kvCache = { ...(kvMetrics ?? {}) };
    if (kvCache.totalTokens == null && logKv?.totalTokens != null) kvCache.totalTokens = logKv.totalTokens;
    if (kvCache.maxConcurrency == null && logKv?.maxConcurrency != null) kvCache.maxConcurrency = logKv.maxConcurrency;
    if (logKv?.perGpuGiB != null) {
      kvCache.perGpuGiB = logKv.perGpuGiB;
      const cards = Number.isInteger(tp) && tp > 0 ? tp : 1;
      kvCache.totalGiB = Number((logKv.perGpuGiB * cards).toFixed(2));
    }
    if (kvCache.totalGiB != null && kvCache.perGpuGiB == null && Number.isInteger(tp) && tp > 0) {
      kvCache.perGpuGiB = Number((kvCache.totalGiB / tp).toFixed(2));
    }
    if (kvCache.usagePercent != null) {
      if (kvCache.usedTokens == null && kvCache.totalTokens != null) {
        kvCache.usedTokens = Math.round(kvCache.totalTokens * kvCache.usagePercent / 100);
      }
      if (kvCache.usedGiB == null && kvCache.totalGiB != null) {
        kvCache.usedGiB = Number((kvCache.totalGiB * kvCache.usagePercent / 100).toFixed(2));
      }
    }
    if (kvCache.totalTokens == null && kvCache.usagePercent == null && kvCache.totalGiB == null) kvCache = null;
  }

  const service = {
    running,
    healthy,
    status,
    pid: pid ?? null,
    listenerPid,
    owned,
    mode,
    tp,
    gpus,
    port: config.port,
    bindHost: state?.bindHost ?? config.bindHost,
    model,
    modelPath,
    variant: variant?.id ?? state?.variant ?? null,
    variantLabel,
    modelInfo,
    kvCache,
    context,
    mtp,
    specMethod,
    specTokens,
    draftModel,
    blockSize,
    languageModelOnly,
    gpuMemory,
    seqs,
    models,
    startedAt,
    readyAt: statePidMatches ? state?.readyAt ?? null : null,
    progress,
    logPath: logPath ?? null,
    baseUrl: `http://127.0.0.1:${config.port}/v1`,
  };
  return { service, gpuSnapshot, logTail: tailLog, state };
}

/** Describe a service in one short Chinese line. */
export function describeService(service) {
  if (!service) return 'Qwen4 服务状态未知。';
  if (service.status === 'running') {
    const gpuText = service.gpus?.length ? `GPU ${service.gpus.join(',')}` : 'GPU ?';
    const variantText = service.variantLabel ? `${service.variantLabel} / ` : '';
    const specText = service.specMethod === 'dflash'
      ? `DFlash2·${service.specTokens ?? '?'}draft / `
      : service.specMethod === 'mtp'
        ? `MTP·${service.specTokens ?? '?'}draft / `
        : '';
    const kvText = service.kvCache?.usagePercent != null
      ? ` / KV ${Math.round(service.kvCache.usagePercent * 10) / 10}%`
      : '';
    return `Qwen4 运行中：${variantText}${service.mode ?? 'mode?'} / TP=${service.tp ?? '?'} / ${gpuText} / :${service.port} / ${specText}pid ${service.pid ?? '?'}${kvText}`;
  }
  if (service.status === 'starting') {
    const pct = typeof service.progress?.percent === 'number' ? ` ${service.progress.percent}%` : '';
    const elapsed = service.startedAt
      ? `，已用 ${Math.max(0, Math.round((Date.now() - Date.parse(service.startedAt)) / 1000))}s`
      : '';
    const variantText = service.variantLabel ? `${service.variantLabel} / ` : '';
    return `Qwen4 正在加载${pct}${elapsed}：${variantText}pid ${service.pid ?? '?'} / :${service.port}，/health 尚未就绪`;
  }
  if (service.status === 'unhealthy') {
    return `Qwen4 端口 :${service.port} 在监听，但 /health 未通过（pid ${service.pid ?? '?'}）`;
  }
  if (service.status === 'port_in_use') {
    return `端口 :${service.port} 被其他进程占用（pid ${service.listenerPid ?? '?'}），不是本插件管理的 Qwen4`;
  }
  if (service.status === 'failed') return 'Qwen4 上次启动失败；请查看日志尾部。';
  return 'Qwen4 当前未运行。';
}

/** Validate qwen4_load arguments. */
export function parseLoadArgs(rawArgs, config) {
  if (rawArgs === null || typeof rawArgs !== 'object' || Array.isArray(rawArgs)) {
    return { error: '参数必须是一个对象。' };
  }
  const allowed = new Set(['mode', 'gpu', 'model', 'wait', 'wait_seconds']);
  for (const key of Object.keys(rawArgs)) {
    if (!allowed.has(key)) return { error: `未知参数：${key}` };
  }
  const mode = rawArgs.mode;
  if (mode !== 'single' && mode !== 'dual') {
    return { error: '`mode` 必须是 "single" 或 "dual"。' };
  }
  let gpu = 0;
  if (rawArgs.gpu !== undefined) {
    if (typeof rawArgs.gpu !== 'number' || !Number.isInteger(rawArgs.gpu) || rawArgs.gpu < 0 || rawArgs.gpu > 15) {
      return { error: '`gpu` 必须是 0-15 的整数。' };
    }
    gpu = rawArgs.gpu;
  }
  if (rawArgs.wait !== undefined && typeof rawArgs.wait !== 'boolean') {
    return { error: '`wait` 必须是布尔值。' };
  }
  let model = config.defaultVariant;
  if (rawArgs.model !== undefined) {
    if (typeof rawArgs.model !== 'string' || rawArgs.model.trim() === '') {
      return { error: '`model` 必须是模型变体 id。' };
    }
    if (!config.modelVariants.some((variant) => variant.id === rawArgs.model)) {
      return { error: `未知模型变体：${rawArgs.model}` };
    }
    model = rawArgs.model;
  }
  let waitSeconds = config.waitSeconds;
  if (rawArgs.wait_seconds !== undefined) {
    if (typeof rawArgs.wait_seconds !== 'number' || !Number.isInteger(rawArgs.wait_seconds)
      || rawArgs.wait_seconds < 0 || rawArgs.wait_seconds > 720) {
      return { error: '`wait_seconds` 必须是 0-720 的整数。' };
    }
    waitSeconds = rawArgs.wait_seconds;
  }
  if (rawArgs.wait === false) waitSeconds = 0;
  return {
    value: {
      mode,
      gpu: mode === 'single' ? gpu : null,
      model,
      waitSeconds,
    },
  };
}

/** Validate qwen4_unload arguments. */
export function parseUnloadArgs(rawArgs, config) {
  if (rawArgs !== undefined && (rawArgs === null || typeof rawArgs !== 'object' || Array.isArray(rawArgs))) {
    return { error: '参数必须是一个对象。' };
  }
  const args = rawArgs ?? {};
  const allowed = new Set(['wait_seconds']);
  for (const key of Object.keys(args)) {
    if (!allowed.has(key)) return { error: `未知参数：${key}` };
  }
  let waitSeconds = config.unloadWaitSeconds;
  if (args.wait_seconds !== undefined) {
    if (typeof args.wait_seconds !== 'number' || !Number.isInteger(args.wait_seconds)
      || args.wait_seconds < 0 || args.wait_seconds > 180) {
      return { error: '`wait_seconds` 必须是 0-180 的整数。' };
    }
    waitSeconds = args.wait_seconds;
  }
  return { value: { waitSeconds } };
}

/** Validate qwen4_status arguments. */
export function parseStatusArgs(rawArgs, config) {
  if (rawArgs !== undefined && (rawArgs === null || typeof rawArgs !== 'object' || Array.isArray(rawArgs))) {
    return { error: '参数必须是一个对象。' };
  }
  const args = rawArgs ?? {};
  const allowed = new Set(['tail_lines']);
  for (const key of Object.keys(args)) {
    if (!allowed.has(key)) return { error: `未知参数：${key}` };
  }
  let tailLines = config.tailLines;
  if (args.tail_lines !== undefined) {
    if (typeof args.tail_lines !== 'number' || !Number.isInteger(args.tail_lines)
      || args.tail_lines < 0 || args.tail_lines > 40) {
      return { error: '`tail_lines` 必须是 0-40 的整数。' };
    }
    tailLines = args.tail_lines;
  }
  return { value: { tailLines } };
}

/** Build the environment passed to serve_qwen4.sh. */
export function buildServiceEnv(config, { mode, gpu, gpus, tp }) {
  const selected = mode === 'dual' ? config.dualGpus : [gpu];
  const specMethod = config.specMethod === 'mtp' ? 'mtp' : 'dflash';
  const env = {
    ...process.env,
    QWEN_MODEL_DIR: config.modelDir,
    QWEN_NAME: config.modelName,
    QWEN_HOST: config.bindHost,
    QWEN_PORT: String(config.port),
    QWEN_CONTEXT: String(config.context),
    QWEN_SPEC_METHOD: specMethod,
    QWEN_MTP: String(config.mtp),
    QWEN_INDEX_SHARE: config.indexShare ? '1' : '0',
    QWEN_EAGER: '0',
    QWEN_GPU: selected.join(','),
    QWEN_GPU_MEMORY: String(config.gpuMemory),
    QWEN_SEQS: String(config.seqs),
    QWEN_BATCH_TOKENS: String(config.batchTokens),
    QWEN_TP: String(tp),
    QWEN_PP: '1',
    QWEN_MOE_BACKEND: config.moeBackend,
    QWEN_PLE_GPU: config.pleGpu ? '1' : '0',
    QWEN_SSD_OFFLOAD: config.ssdOffload ? '1' : '0',
    // The launcher sets CUDA_VISIBLE_DEVICES from QWEN_GPU itself.
    CUDA_DEVICE_ORDER: 'PCI_BUS_ID',
    HF_HUB_OFFLINE: '1',
  };
  if (specMethod === 'dflash') {
    // DFlash2 recipe (logs/345): one request at a time, the QSA ring block
    // size that divides the mamba page, and a text-only tower.
    env.QWEN_DRAFT_MODEL = config.draftModel;
    env.QWEN_DFLASH_TOKENS = String(config.dflashTokens);
    env.QWEN_BLOCK_SIZE = String(config.dflashBlockSize);
    env.QWEN_SEQS = '1';
    if (config.languageModelOnly) env.QWEN_LANGUAGE_MODEL_ONLY = '1';
  }
  return env;
}

function timestampForFile(date = new Date()) {
  const pad = (value) => String(value).padStart(2, '0');
  return `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`;
}

/**
 * Start Qwen4.
 * @param config - resolved config.
 * @param rawArgs - model arguments.
 * @param options - logger and cancellation signal.
 */
export async function loadQwen4(config, rawArgs, { log = console, signal } = {}) {
  const parsed = parseLoadArgs(rawArgs, config);
  if (parsed.error) return fail('invalid_arguments', parsed.error);
  const { mode, gpu, model: modelId, waitSeconds } = parsed.value;
  const variant = config.modelVariants.find((entry) => entry.id === modelId) ?? config.modelVariants[0];
  const effectiveConfig = { ...config, modelDir: variant.modelDir, modelName: variant.modelName };
  const gpus = mode === 'dual' ? [...config.dualGpus] : [gpu];
  const tp = mode === 'dual' ? 2 : 1;

  // 1. Existing service (possibly still starting with the port still closed).
  const current = await inspectService(config);
  if (current.service.status === 'running' || current.service.status === 'unhealthy'
    || current.service.status === 'starting') {
    return {
      ok: true,
      code: 'already_running',
      message: `Qwen4 已在运行或正在加载（${current.service.mode ?? 'mode?'}，pid ${current.service.pid ?? '?'}）。要改模式请先卸载。`,
      service: current.service,
    };
  }
  if (current.service.status === 'port_in_use') {
    return fail('port_in_use', `端口 ${config.port} 被其他进程占用（pid ${current.service.listenerPid ?? '?'}），未启动。`, {
      service: current.service,
    });
  }

  // 2. GPU availability and free memory.
  let gpuList;
  try {
    gpuList = await getGpus();
  } catch (error) {
    return fail('gpu_query_failed', `无法读取 GPU 状态：${error.message ?? String(error)}`);
  }
  const byIndex = new Map(gpuList.map((entry) => [entry.index, entry]));
  const missing = gpus.filter((index) => !byIndex.has(index));
  if (missing.length > 0) {
    return fail('gpu_not_found', `GPU ${missing.join(',')} 不存在；本机 GPU 为 ${gpuList.map((entry) => entry.index).join(',')}。`, {
      gpus: gpuList,
    });
  }
  const required = gpus.map((index) => {
    const entry = byIndex.get(index);
    return {
      index,
      freeMiB: entry.freeMiB,
      requiredMiB: Math.ceil(entry.totalMiB * config.gpuMemory) + config.gpuHeadroomMiB,
    };
  });
  const busy = required.filter((entry) => entry.freeMiB < entry.requiredMiB);
  if (busy.length > 0) {
    const detail = busy.map((entry) => `GPU ${entry.index} 仅 ${entry.freeMiB} MiB 空闲，需要 ${entry.requiredMiB} MiB`).join('；');
    return fail('gpu_busy', `目标 GPU 显存不足：${detail}。先卸载当前服务或清理占用进程。`, { gpus: required });
  }

  // 3. Preflight paths and log directory.
  try {
    await fsp.access(config.serveScript, fs.constants.R_OK);
  } catch {
    return fail('serve_script_missing', `找不到可读的启动脚本：${config.serveScript}`);
  }
  try {
    await fsp.access(variant.modelDir, fs.constants.R_OK);
  } catch {
    return fail('model_missing', `找不到可读的模型目录（${variant.label}）：${variant.modelDir}`);
  }
  if (effectiveConfig.specMethod === 'dflash') {
    try {
      await fsp.access(effectiveConfig.draftModel, fs.constants.R_OK);
    } catch {
      return fail('draft_model_missing', `找不到可读的 DFlash2 草稿目录：${effectiveConfig.draftModel}`);
    }
  }
  try {
    await fsp.mkdir(config.logDir, { recursive: true });
    await fsp.mkdir(path.dirname(config.stateFile), { recursive: true, mode: 0o700 });
  } catch (error) {
    return fail('filesystem_unavailable', `无法创建日志/状态目录：${error.message ?? String(error)}`);
  }

  const startedDate = new Date();
  const logPath = path.join(
    config.logDir,
    `qwen4-plugin-${mode}${mode === 'single' ? `-gpu${gpu}` : ''}-${timestampForFile(startedDate)}.log`,
  );
  const env = buildServiceEnv(effectiveConfig, { mode, gpu, gpus, tp });
  let logFd;
  try {
    logFd = fs.openSync(logPath, 'a', 0o644);
  } catch (error) {
    return fail('log_open_failed', `无法打开日志文件 ${logPath}：${error.message ?? String(error)}`);
  }
  let child;
  let spawnError = null;
  let exitInfo = null;
  try {
    child = spawn(config.serveShell, [config.serveScript], {
      cwd: path.dirname(config.serveScript),
      env,
      detached: true,
      stdio: ['ignore', logFd, logFd],
    });
  } catch (error) {
    fs.closeSync(logFd);
    return fail('spawn_failed', `启动 Qwen4 失败：${error.message ?? String(error)}`);
  }
  fs.closeSync(logFd);
  if (typeof child.pid !== 'number') {
    return fail('spawn_failed', `启动 Qwen4 失败：未获得进程号（${spawnError?.message ?? 'spawn error'}）。`);
  }
  const state = {
    version: 1,
    status: 'starting',
    pid: child.pid,
    pgid: child.pid,
    mode,
    gpus,
    tp,
    port: config.port,
    bindHost: config.bindHost,
    model: variant.modelName,
    modelDir: variant.modelDir,
    modelPath: variant.modelDir,
    variant: variant.id,
    variantLabel: variant.label,
    context: config.context,
    mtp: config.mtp,
    specMethod: effectiveConfig.specMethod,
    draftModel: effectiveConfig.specMethod === 'dflash' ? effectiveConfig.draftModel : null,
    specTokens: effectiveConfig.specMethod === 'dflash'
      ? effectiveConfig.dflashTokens
      : (effectiveConfig.mtp > 0 ? effectiveConfig.mtp : null),
    blockSize: effectiveConfig.specMethod === 'dflash' ? effectiveConfig.dflashBlockSize : null,
    languageModelOnly: effectiveConfig.specMethod === 'dflash' ? effectiveConfig.languageModelOnly : null,
    startedAt: startedDate.toISOString(),
    readyAt: null,
    logPath,
    serveScript: config.serveScript,
  };
  await writeState(config.stateFile, state).catch((error) => {
    log.warn?.(`qwen4-service: 无法写状态文件 ${config.stateFile}: ${error.message ?? String(error)}`);
  });
  log.info?.(`qwen4-service: started ${variant.id}/${mode} on GPU ${gpus.join(',')} (pid ${child.pid}), log ${logPath}`);

  // Persist a startup/runtime failure even after a non-waiting load returned.
  // The listener survives in this Host process; a deliberate unload marks its
  // pid first so it does not race the stopped state written by unloadQwen4.
  let currentState = state;
  let failurePromise = null;
  const markFailed = (reason, extra = {}) => {
    if (intentionalStops.has(child.pid)) return Promise.resolve();
    if (failurePromise !== null) return failurePromise;
    failurePromise = (async () => {
      const existing = await readState(config.stateFile);
      if (existing !== null) {
        if (existing.status === 'stopped') return;
        if (existing.pid !== undefined && existing.pid !== null && existing.pid !== child.pid) return;
      }
      await writeState(config.stateFile, {
        ...currentState,
        status: 'failed',
        error: reason,
        failedAt: new Date().toISOString(),
        ...extra,
      }).catch((error) => {
        log.warn?.(`qwen4-service: 无法写失败状态: ${error.message ?? String(error)}`);
      });
    })();
    return failurePromise;
  };
  child.once('error', (error) => {
    spawnError = error;
    void markFailed(error.message ?? String(error));
  });
  child.once('exit', (code, exitSignal) => {
    exitInfo = { code, signal: exitSignal };
    void markFailed(exitSignal ? `signal ${exitSignal}` : `exit code ${code}`, {
      exitCode: code,
      exitSignal,
    });
  });

  if (waitSeconds === 0) {
    child.unref();
    return {
      ok: true,
      code: 'starting',
      message: `Qwen4 已启动（${variant.label} / ${mode === 'dual' ? '双卡 TP=2' : `单卡 GPU ${gpu}`}，pid ${child.pid}），仍在加载；稍后查看服务状态可看进度。`,
      service: { ...state, running: false, healthy: false, status: 'starting', baseUrl: `http://127.0.0.1:${config.port}/v1` },
      logPath,
    };
  }

  // 4. Wait for /health or early exit.
  const deadline = Date.now() + waitSeconds * 1000;
  while (Date.now() < deadline) {
    if (signal?.aborted) {
      child.unref();
      return {
        ok: true,
        code: 'starting',
        message: `等待被取消；Qwen4 仍在后台启动（pid ${child.pid}），稍后查看服务状态。`,
        service: { ...state, running: false, healthy: false, status: 'starting', baseUrl: `http://127.0.0.1:${config.port}/v1` },
        logPath,
      };
    }
    if (spawnError !== null) {
      await markFailed(spawnError.message ?? String(spawnError));
      return fail('startup_failed', `Qwen4 启动失败：${spawnError.message ?? String(spawnError)}`, {
        logPath,
        logTail: await tailFile(logPath, config.tailLines),
      });
    }
    if (exitInfo !== null) {
      await markFailed(exitInfo.signal ? `signal ${exitInfo.signal}` : `exit code ${exitInfo.code}`, {
        exitCode: exitInfo.code,
        exitSignal: exitInfo.signal,
      });
      const detail = exitInfo.signal ? `signal ${exitInfo.signal}` : `exit code ${exitInfo.code}`;
      return fail('startup_failed', `Qwen4 启动进程提前退出（${detail}）；详见日志尾部。`, {
        logPath,
        logTail: await tailFile(logPath, config.tailLines),
      });
    }
    const health = await httpGet(`http://127.0.0.1:${config.port}/health`, 2000);
    if (health.ok && health.status === 200) {
      let models = [];
      const reply = await httpGet(`http://127.0.0.1:${config.port}/v1/models`, 2000);
      if (reply.ok) {
        try {
          const parsed = JSON.parse(reply.body);
          models = Array.isArray(parsed?.data) ? parsed.data.map((entry) => entry?.id).filter(Boolean) : [];
        } catch {
          models = [];
        }
      }
      const readyAt = new Date().toISOString();
      const readyState = { ...state, status: 'running', readyAt, model: models[0] ?? state.model };
      currentState = readyState;
      await writeState(config.stateFile, readyState).catch((error) => {
        log.warn?.(`qwen4-service: 无法写状态文件: ${error.message ?? String(error)}`);
      });
      child.unref();
      const elapsed = Math.round((Date.now() - startedDate.getTime()) / 1000);
      return {
        ok: true,
        code: 'loaded',
        message: `Qwen4 已就绪（${variant.label} / ${mode === 'dual' ? '双卡 TP=2' : `单卡 GPU ${gpu}`}，${elapsed}s，pid ${child.pid}，${config.port}）。`,
        service: {
          ...readyState,
          running: true,
          healthy: true,
          status: 'running',
          gpus,
          tp,
          models,
          baseUrl: `http://127.0.0.1:${config.port}/v1`,
        },
        logPath,
        elapsedSeconds: elapsed,
      };
    }
    await sleep(POLL_MS, signal);
  }

  child.unref();
  return {
    ok: true,
    code: 'starting',
    message: `Qwen4 进程已启动（pid ${child.pid}），但 ${waitSeconds}s 内 /health 未就绪；可能仍在加载；稍后查看服务状态。`,
    service: {
      ...state,
      running: false,
      healthy: false,
      status: 'starting',
      baseUrl: `http://127.0.0.1:${config.port}/v1`,
    },
    logPath,
    logTail: await tailFile(logPath, config.tailLines),
  };
}

/**
 * Stop the local Qwen4 process and wait for the port to close.
 * @param config - resolved config.
 * @param rawArgs - model arguments.
 * @param options - logger and cancellation signal.
 */
export async function unloadQwen4(config, rawArgs, { log = console, signal } = {}) {
  const parsed = parseUnloadArgs(rawArgs, config);
  if (parsed.error) return fail('invalid_arguments', parsed.error);
  const { waitSeconds } = parsed.value;

  const current = await inspectService(config);
  const service = current.service;
  if (service.status === 'port_in_use') {
    return fail('port_in_use', `端口 ${config.port} 被其他进程占用（pid ${service.listenerPid ?? '?'}），未终止。`, { service });
  }
  if (!service.pid || !isAlive(service.pid)) {
    if (service.status !== 'stopped' && service.status !== 'failed') {
      return fail('not_running', `没有找到可停止的 Qwen4 进程。`, { service });
    }
    return {
      ok: true,
      code: 'already_stopped',
      message: 'Qwen4 当前未运行。',
      service,
    };
  }
  const pid = service.pid;
  const targetGpus = service.gpus?.length ? service.gpus : [];
  const startedAt = Date.now();

  if (waitSeconds === 0) {
    intentionalStops.add(pid);
    await signalProcess(pid, 'SIGTERM');
    return {
      ok: true,
      code: 'stopping',
      message: `已向 Qwen4（pid ${pid}）发送 SIGTERM；未等待退出。`,
      service: { ...service, running: false, healthy: false, status: 'starting' },
    };
  }

  let killed = false;
  intentionalStops.add(pid);
  await signalProcess(pid, 'SIGTERM');
  log.info?.(`qwen4-service: sending SIGTERM to pid ${pid}`);
  const deadline = startedAt + waitSeconds * 1000;
  while (Date.now() < deadline) {
    if (signal?.aborted) break;
    const alive = await isAlive(pid) && await isQwenProcess(pid);
    const stillOpen = await isPortOpen(config.port, 500);
    if (!alive && !stillOpen) {
      killed = true;
      break;
    }
    await sleep(1000, signal);
  }
  if (!killed) {
    log.warn?.(`qwen4-service: pid ${pid} still alive after ${waitSeconds}s; escalating to SIGKILL`);
    await signalProcess(pid, 'SIGKILL');
    const killDeadline = Date.now() + KILL_GRACE_MS;
    while (Date.now() < killDeadline) {
      const alive = await isAlive(pid) && await isQwenProcess(pid);
      const stillOpen = await isPortOpen(config.port, 500);
      if (!alive && !stillOpen) {
        killed = true;
        break;
      }
      await sleep(500);
    }
  }
  if (!killed) {
    const alive = await isAlive(pid) && await isQwenProcess(pid);
    const stillOpen = await isPortOpen(config.port, 500);
    return fail('unload_timeout', `Qwen4 未能在 ${waitSeconds}s 内停止（pid ${pid}，portOpen=${stillOpen}，alive=${alive}）。`, {
      service: { ...service, running: stillOpen, healthy: false, status: stillOpen ? 'unhealthy' : service.status },
    });
  }

  // Give the driver a moment to release the VRAM after the process exits.
  let gpuSnapshot = null;
  try {
    gpuSnapshot = await getGpus();
    const memoryDeadline = Date.now() + 15000;
    while (Date.now() < memoryDeadline) {
      const stillBusy = gpuSnapshot.some((entry) => targetGpus.includes(entry.index) && entry.usedMiB > IDLE_GPU_MIB);
      if (!stillBusy) break;
      await sleep(1000);
      gpuSnapshot = await getGpus();
    }
  } catch {
    gpuSnapshot = null;
  }

  const stoppedAt = new Date().toISOString();
  const stoppedState = {
    ...(current.state ?? {}),
    version: 1,
    status: 'stopped',
    pid: null,
    pgid: null,
    mode: service.mode ?? current.state?.mode ?? null,
    gpus: targetGpus,
    tp: service.tp ?? current.state?.tp ?? null,
    port: config.port,
    model: service.model ?? config.modelName,
    logPath: service.logPath ?? current.state?.logPath ?? null,
    lastPid: pid,
    stoppedAt,
  };
  await writeState(config.stateFile, stoppedState).catch((error) => {
    log.warn?.(`qwen4-service: 无法写停止状态: ${error.message ?? String(error)}`);
  });
  const elapsed = Math.round((Date.now() - startedAt) / 1000);
  const busyAfter = gpuSnapshot === null
    ? ''
    : gpuSnapshot.filter((entry) => targetGpus.includes(entry.index) && entry.usedMiB > IDLE_GPU_MIB)
      .map((entry) => `GPU ${entry.index} 仍占用 ${entry.usedMiB} MiB`).join('；');
  return {
    ok: true,
    code: 'unloaded',
    message: `Qwen4 已停止（pid ${pid}，${elapsed}s）。${busyAfter === '' ? 'GPU 显存已释放。' : `注意：${busyAfter}。`}`,
    service: {
      ...stoppedState,
      running: false,
      healthy: false,
      status: 'stopped',
      pid: null,
      baseUrl: `http://127.0.0.1:${config.port}/v1`,
    },
    gpus: gpuSnapshot,
    elapsedSeconds: elapsed,
  };
}

/** Read status without changing anything. */
export async function statusQwen4(config, rawArgs, { log = console } = {}) {
  const parsed = parseStatusArgs(rawArgs, config);
  if (parsed.error) return fail('invalid_arguments', parsed.error);
  let inspected;
  try {
    inspected = await inspectService(config, { tailLines: parsed.value.tailLines });
  } catch (error) {
    log.warn?.(`qwen4-service: status failed: ${error.message ?? String(error)}`);
    return fail('status_failed', `读取 Qwen4 状态失败：${error.message ?? String(error)}`);
  }
  const { service, gpuSnapshot, logTail } = inspected;
  return {
    ok: true,
    code: 'status',
    message: describeService(service),
    service,
    configured: {
      model: config.modelName,
      modelPath: config.modelDir,
      variant: config.defaultVariant,
      defaultVariant: config.defaultVariant,
      variants: config.modelVariants.map((entry) => ({
        id: entry.id,
        label: entry.label,
        modelDir: entry.modelDir,
        modelName: entry.modelName,
      })),
      context: config.context,
      specMethod: config.specMethod,
      draftModel: config.draftModel,
      dflashTokens: config.dflashTokens,
      dflashBlockSize: config.dflashBlockSize,
      languageModelOnly: config.languageModelOnly,
      mtp: config.mtp,
      port: config.port,
      bindHost: config.bindHost,
      dualGpus: config.dualGpus,
    },
    gpus: gpuSnapshot,
    logTail,
    ts: new Date().toISOString(),
  };
}

/** Send one signal to the process group when it is a group leader. */
async function signalProcess(pid, signal) {
  const pgrp = await processGroupOf(pid);
  try {
    if (pgrp !== null && pgrp === pid && pid > 1) {
      process.kill(-pgrp, signal);
      return;
    }
  } catch {
    // Fall through to the single-pid signal.
  }
  try {
    process.kill(pid, signal);
  } catch (error) {
    if (error?.code !== 'ESRCH') throw error;
  }
}

/** Exported for tests. */
export const _internal = {
  readCmdline,
  processGroupOf,
  signalProcess,
  logPathForPid,
  timestampForFile,
  readLogText,
};
