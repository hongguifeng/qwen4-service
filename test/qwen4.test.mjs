import assert from 'node:assert/strict';
import { mkdtemp, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';

import {
  buildServiceEnv,
  inspectService,
  parseKvCacheMetrics,
  parseKvMemoryFromLog,
  parseLoadArgs,
  parseStartupProgress,
  parseStatusArgs,
  parseUnloadArgs,
  resolveConfig,
} from '../lib/qwen4.js';
import { apply, LOAD_PATH, STATUS_PATH, UNLOAD_PATH } from '../index.js';

test('resolveConfig fills defaults and clamps bad values', () => {
  const config = resolveConfig({ port: 99999, waitSeconds: -3, gpuMemory: 0.1, dualGpus: [0] });
  assert.equal(config.port, 8100);
  assert.equal(config.waitSeconds, 480);
  assert.equal(config.gpuMemory, 0.9);
  assert.deepEqual(config.dualGpus, [0, 1]);
  assert.match(config.stateFile, /qwen4-service[\\/]state\.json$/);
  assert.equal(config.defaultVariant, 'original');
  assert.deepEqual(config.modelVariants.map((variant) => variant.id), ['original', 'uncensored']);
  assert.equal(config.modelDir, config.modelVariants[0].modelDir);
  assert.equal(config.modelDir, '/data/models/Qwen4-35B-A3B-FP8');
  assert.equal(config.bindHost, '127.0.0.1');
  // DFlash2 is the default speculative decoding since 2026-12-22.
  assert.equal(config.specMethod, 'dflash');
  assert.equal(config.draftModel, '/mnt/nvme/models/Qwen4-35B-A3B-DFlash2');
  assert.equal(config.dflashTokens, 7);
  assert.equal(config.dflashBlockSize, 2304);
  assert.equal(config.languageModelOnly, true);
  assert.equal(config.mtp, 3);
  // Unknown methods fall back to the default instead of breaking startup.
  assert.equal(resolveConfig({ specMethod: 'eagle' }).specMethod, 'dflash');
  assert.equal(resolveConfig({ specMethod: 'mtp' }).specMethod, 'mtp');
});

test('resolveConfig accepts row overrides', () => {
  const config = resolveConfig({
    port: 8110,
    waitSeconds: 30,
    unloadWaitSeconds: 5,
    mtp: 0,
    pleGpu: true,
    dualGpus: [1, 0],
    stateFile: '/tmp/qwen4-state.json',
    logDir: '/tmp/qwen4-logs',
    bindHost: '0.0.0.0',
  });
  assert.equal(config.port, 8110);
  assert.equal(config.waitSeconds, 30);
  assert.equal(config.unloadWaitSeconds, 5);
  assert.equal(config.mtp, 0);
  assert.equal(config.pleGpu, true);
  assert.deepEqual(config.dualGpus, [1, 0]);
  assert.equal(config.stateFile, '/tmp/qwen4-state.json');
  assert.equal(config.bindHost, '0.0.0.0');
});

test('resolveConfig honours modelVariants and defaultVariant', () => {
  const config = resolveConfig({
    defaultVariant: 'original',
    modelVariants: [
      { id: 'original', label: '原版', modelDir: '/data/models/Qwen4-35B-A3B-FP8', modelName: 'Qwen4-35B-A3B-FP8' },
      { id: 'uncensored', label: 'Uncensored 1.8', modelDir: '/data/models/Qwen4-35B-A3B-Uncensored-FP8/fp8', modelName: 'Qwen4-35B-A3B-FP8' },
    ],
  });
  assert.equal(config.defaultVariant, 'original');
  assert.equal(config.modelDir, '/data/models/Qwen4-35B-A3B-FP8');
  assert.equal(config.modelVariants.length, 2);
  assert.equal(parseLoadArgs({ mode: 'dual' }, config).value.model, 'original');
  assert.equal(parseLoadArgs({ mode: 'dual', model: 'uncensored' }, config).value.model, 'uncensored');
});

test('parseLoadArgs supports single GPU selection and dual TP', () => {
  const config = resolveConfig({});
  const single = parseLoadArgs({ mode: 'single', gpu: 1 }, config);
  assert.deepEqual(single.value, { mode: 'single', gpu: 1, model: 'original', waitSeconds: 480 });
  const dual = parseLoadArgs({ mode: 'dual' }, config);
  assert.deepEqual(dual.value, { mode: 'dual', gpu: null, model: 'original', waitSeconds: 480 });
  const uncensored = parseLoadArgs({ mode: 'dual', model: 'uncensored' }, config);
  assert.equal(uncensored.value.model, 'uncensored');
  const noWait = parseLoadArgs({ mode: 'single', wait: false }, config);
  assert.equal(noWait.value.waitSeconds, 0);
  const customWait = parseLoadArgs({ mode: 'dual', wait_seconds: 12 }, config);
  assert.equal(customWait.value.waitSeconds, 12);
});

test('parseLoadArgs rejects malformed requests', () => {
  const config = resolveConfig({});
  assert.match(parseLoadArgs({ mode: 'tp2' }, config).error, /mode/);
  assert.match(parseLoadArgs({ mode: 'single', gpu: -1 }, config).error, /gpu/);
  assert.match(parseLoadArgs({ mode: 'dual', wait: 'yes' }, config).error, /wait/);
  assert.match(parseLoadArgs({ mode: 'dual', wait_seconds: 9999 }, config).error, /wait_seconds/);
  assert.match(parseLoadArgs({ mode: 'dual', unknown: 1 }, config).error, /未知参数/);
  assert.match(parseLoadArgs({ mode: 'dual', model: 'nope' }, config).error, /未知模型/);
  assert.match(parseLoadArgs({ mode: 'dual', model: 1 }, config).error, /model/);
  assert.match(parseLoadArgs(null, config).error, /对象/);
});

test('parseUnloadArgs and parseStatusArgs validate ranges', () => {
  const config = resolveConfig({});
  assert.equal(parseUnloadArgs({}, config).value.waitSeconds, 60);
  assert.equal(parseUnloadArgs({ wait_seconds: 0 }, config).value.waitSeconds, 0);
  assert.match(parseUnloadArgs({ wait_seconds: 999 }, config).error, /wait_seconds/);
  assert.equal(parseStatusArgs({}, config).value.tailLines, 8);
  assert.equal(parseStatusArgs({ tail_lines: 0 }, config).value.tailLines, 0);
  assert.match(parseStatusArgs({ tail_lines: 41 }, config).error, /tail_lines/);
});

test('buildServiceEnv maps mode to GPU/TP variables', () => {
  const config = resolveConfig({
    modelDir: '/models/qwen4',
    modelName: 'Qwen4-test',
    port: 8123,
    context: 32768,
    mtp: 4,
    indexShare: false,
    gpuMemory: 0.8,
    seqs: 2,
    batchTokens: 2048,
    moeBackend: 'auto',
    pleGpu: true,
  });
  const single = buildServiceEnv(config, { mode: 'single', gpu: 1, gpus: [1], tp: 1 });
  assert.equal(single.QWEN_GPU, '1');
  assert.equal(single.QWEN_HOST, '127.0.0.1');
  assert.equal(single.QWEN_TP, '1');
  assert.equal(single.QWEN_PP, '1');
  assert.equal(single.QWEN_MTP, '4');
  assert.equal(single.QWEN_INDEX_SHARE, '0');
  assert.equal(single.QWEN_MODEL_DIR, '/models/qwen4');
  assert.equal(single.QWEN_PORT, '8123');
  assert.equal(single.QWEN_PLE_GPU, '1');

  const dual = buildServiceEnv(config, { mode: 'dual', gpu: null, gpus: [0, 1], tp: 2 });
  assert.equal(dual.QWEN_GPU, '0,1');
  assert.equal(dual.QWEN_TP, '2');
});

test('buildServiceEnv defaults to DFlash2 with the measured recipe', () => {
  const config = resolveConfig({ modelDir: '/models/qwen4', seqs: 4 });
  const env = buildServiceEnv(config, { mode: 'dual', gpu: null, gpus: [0, 1], tp: 2 });
  assert.equal(env.QWEN_SPEC_METHOD, 'dflash');
  assert.equal(env.QWEN_DRAFT_MODEL, '/mnt/nvme/models/Qwen4-35B-A3B-DFlash2');
  assert.equal(env.QWEN_DFLASH_TOKENS, '7');
  // 7 drafts -> QSA ring 12 rows; the block size must divide the mamba page.
  assert.equal(env.QWEN_BLOCK_SIZE, '2304');
  // The verified DFlash2 recipe runs a single request at a time.
  assert.equal(env.QWEN_SEQS, '1');
  assert.equal(env.QWEN_LANGUAGE_MODEL_ONLY, '1');
  // MTP values are still passed; the launcher ignores them for dflash.
  assert.equal(env.QWEN_MTP, '3');
});

test('buildServiceEnv honours dflash overrides and the mtp fallback', () => {
  const dflash = resolveConfig({
    draftModel: '/models/draft',
    dflashTokens: 5,
    dflashBlockSize: 1152,
    languageModelOnly: false,
  });
  const dflashEnv = buildServiceEnv(dflash, { mode: 'single', gpu: 0, gpus: [0], tp: 1 });
  assert.equal(dflashEnv.QWEN_DRAFT_MODEL, '/models/draft');
  assert.equal(dflashEnv.QWEN_DFLASH_TOKENS, '5');
  assert.equal(dflashEnv.QWEN_BLOCK_SIZE, '1152');
  assert.equal(dflashEnv.QWEN_LANGUAGE_MODEL_ONLY, undefined);

  const mtp = resolveConfig({ specMethod: 'mtp', mtp: 2, seqs: 4 });
  const mtpEnv = buildServiceEnv(mtp, { mode: 'dual', gpu: null, gpus: [0, 1], tp: 2 });
  assert.equal(mtpEnv.QWEN_SPEC_METHOD, 'mtp');
  assert.equal(mtpEnv.QWEN_MTP, '2');
  assert.equal(mtpEnv.QWEN_DRAFT_MODEL, undefined);
  assert.equal(mtpEnv.QWEN_BLOCK_SIZE, undefined);
  assert.equal(mtpEnv.QWEN_LANGUAGE_MODEL_ONLY, undefined);
  assert.equal(mtpEnv.QWEN_SEQS, '4');
});

test('parseStartupProgress follows shard / warmup / HTTP milestones', () => {
  const log = [
    'INFO Initializing a V1 LLM engine',
    'INFO Loading model from scratch...',
    'Loading safetensors checkpoint shards:  50% Completed | 16/33 [00:45<00:45, 2.00s/it]',
    'INFO Loading weights took 100.00 seconds',
    'Loading safetensors checkpoint shards: 100% Completed | 33/33 [00:24<00:00, 1.3it/s]',
    'INFO Loading weights took 24.90 seconds',
    'INFO Graph capturing finished in 7 secs',
    'INFO Warmed up Qwen4Exp QSA decode kernels',
    'INFO Application startup complete.',
  ].join('\n');
  const mid = parseStartupProgress(log, 'starting');
  assert.equal(mid.stage, 'http');
  assert.equal(mid.percent, 99);
  assert.match(parseStartupProgress(log.split('\n').slice(0, 3).join('\n'), 'starting').stage, /weights/);
  assert.equal(parseStartupProgress('', 'running').percent, 100);
  const first = parseStartupProgress('Loading safetensors checkpoint shards:  50% Completed | 16/33 [00:45<00:45]', 'starting');
  assert.equal(first.stage, 'weights');
  assert.equal(first.shardsDone, 16);
  assert.equal(first.shardsTotal, 33);
});

test('parseKvCacheMetrics reads total tokens and usage from vLLM metrics', () => {
  const metrics = [
    '# HELP vllm:kv_cache_usage_perc KV-cache usage.',
    'vllm:kv_cache_usage_perc{engine="0",model_name="Qwen4-35B-A3B-FP8"} 0.0',
    'vllm:cache_config_info{_block_size_resolved="True",block_size="1072",engine="0",kv_cache_max_concurrency="4.121",kv_cache_memory_bytes="None",kv_cache_size_tokens="4321181",num_gpu_blocks="4121"} 1.0',
  ].join('\n');
  const idle = parseKvCacheMetrics(metrics);
  assert.equal(idle.totalTokens, 4321181);
  assert.equal(idle.usagePercent, 0);
  assert.equal(idle.usedTokens, 0);
  assert.equal(idle.numGpuBlocks, 4121);
  assert.equal(idle.blockSize, 1072);
  assert.equal(idle.maxConcurrency, 4.121);
  assert.equal(idle.totalGiB, null);

  const busy = parseKvCacheMetrics(metrics.replace('} 0.0\n', '} 0.25\n'));
  assert.equal(busy.usagePercent, 25);
  assert.equal(busy.usedTokens, 1080295);
  assert.equal(parseKvCacheMetrics(''), null);
});

test('parseKvMemoryFromLog extracts per-GPU KV memory and capacity', () => {
  const log = [
    'Worker_TP1: Available KV cache memory: 49.24 GiB',
    'EngineCore: GPU KV cache size: 4,321,181 tokens, Maximum concurrency for 1,048,576 tokens per request: 4.12x',
    'Worker_TP0: Current kv cache memory in use is 49.24 GiB.',
  ].join('\n');
  const parsed = parseKvMemoryFromLog(log);
  assert.equal(parsed.perGpuGiB, 49.24);
  assert.equal(parsed.totalTokens, 4321181);
  assert.equal(parsed.maxConcurrency, 4.12);
  assert.equal(parseKvMemoryFromLog('no kv lines'), null);
});

test('Host registers authenticated routes and rejects a bad load body without side effects', async () => {
  const routes = new Map();
  const cleaned = [];
  const ctx = {
    connection: {
      fetch: {
        register(route) {
          routes.set(route.path, route);
          return () => { cleaned.push(route.path); };
        },
      },
    },
    effect(fn) {
      return fn();
    },
    logger: () => ({ info() {}, warn() {}, error() {} }),
  };
  apply(ctx, { port: 8100 });
  assert.deepEqual([...routes.keys()].sort(), [LOAD_PATH, STATUS_PATH, UNLOAD_PATH].sort());
  assert.deepEqual(routes.get(STATUS_PATH).methods, ['GET']);
  assert.deepEqual(routes.get(LOAD_PATH).methods, ['POST']);

  const request = new Request('http://127.0.0.1:3080/api/qwen4.load', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ mode: 'invalid-mode' }),
  });
  const response = await routes.get(LOAD_PATH).fetch(request);
  assert.equal(response.status, 400);
  const payload = await response.json();
  assert.equal(payload.ok, false);
  assert.equal(payload.code, 'invalid_arguments');

  const modelResponse = await routes.get(LOAD_PATH).fetch(new Request('http://127.0.0.1:3080/api/qwen4.load', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ mode: 'dual', model: 'unknown-model' }),
  }));
  assert.equal(modelResponse.status, 400);
  assert.match((await modelResponse.json()).message, /未知模型/);

  const unloadResponse = await routes.get(UNLOAD_PATH).fetch(new Request('http://127.0.0.1:3080/api/qwen4.unload', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ wait_seconds: 999 }),
  }));
  assert.equal(unloadResponse.status, 400);
  assert.equal((await unloadResponse.json()).code, 'invalid_arguments');
});


test('a dead starting state is reported as failed, not as stopped', async () => {
  const dir = await mkdtemp(path.join(os.tmpdir(), 'qwen4-state-'));
  const stateFile = path.join(dir, 'state.json');
  await writeFile(stateFile, JSON.stringify({
    version: 1,
    status: 'starting',
    pid: 999999,
    mode: 'single',
    gpus: [1],
    tp: 1,
    port: 65530,
    model: 'Qwen4-test',
    startedAt: new Date().toISOString(),
    logPath: path.join(dir, 'missing.log'),
  }));
  const config = resolveConfig({ port: 65530, stateFile, logDir: dir });
  const { service } = await inspectService(config, { tailLines: 0 });
  assert.equal(service.status, 'failed');
  assert.equal(service.running, false);
  assert.equal(service.healthy, false);
});

test('client module registers its locale and composer-dock slot', async () => {
  const definitions = [];
  const previousWindow = globalThis.window;
  globalThis.window = { __ModuleLoader__: { load(definition) { definitions.push(definition); } } };
  try {
    await import('../client.js?test=1');
  } finally {
    if (previousWindow === undefined) delete globalThis.window;
    else globalThis.window = previousWindow;
  }
  assert.equal(definitions.length, 1);
  const definition = definitions[0];
  assert.equal(definition.id, '@local/qwen4-service');
  const plugin = definition.factory((name) => {
    if (name === 'react') return { createElement() {} };
    if (name === 'react-dom') return { createPortal() {} };
    return {};
  });
  assert.deepEqual([...plugin.inject].sort(), ['locale', 'slots']);
  const locales = [];
  const slots = [];
  plugin.apply({
    effect(fn) { const dispose = fn(); return dispose; },
    locale: { register(namespace, dictionaries) { locales.push({ namespace, dictionaries }); return () => {}; } },
    slots: {
      inject(name, callback) { slots.push({ injected: name }); return callback(); },
      register(options) { slots.push({ registered: options }); return () => {}; },
    },
  });
  assert.equal(locales.length, 1);
  assert.equal(locales[0].namespace, 'qwen4Service');
  assert.ok(locales[0].dictionaries.en['pill.aria']);
  assert.ok(locales[0].dictionaries.zh['panel.title']);
  assert.equal(locales[0].dictionaries.zh['pill.label'], '模型');
  assert.equal(locales[0].dictionaries.en['pill.label'], 'Model');
  assert.equal(locales[0].dictionaries.zh['variant.original'], '原版');
  assert.equal(locales[0].dictionaries.en['variant.original'], 'Original');
  assert.equal(locales[0].dictionaries.zh['label.kvTotal'], 'KV 总量');
  assert.ok(slots.some((entry) => entry.injected === 'conversation.composer.dock'));
  assert.ok(slots.some((entry) => entry.registered?.name === 'conversation.composer.dock'
    && entry.registered?.id === 'qwen4-service' && entry.registered?.locale === 'qwen4Service'));
});
