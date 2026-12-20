import assert from 'node:assert/strict';
import { mkdtemp, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';

import {
  buildServiceEnv,
  inspectService,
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
  });
  assert.equal(config.port, 8110);
  assert.equal(config.waitSeconds, 30);
  assert.equal(config.unloadWaitSeconds, 5);
  assert.equal(config.mtp, 0);
  assert.equal(config.pleGpu, true);
  assert.deepEqual(config.dualGpus, [1, 0]);
  assert.equal(config.stateFile, '/tmp/qwen4-state.json');
});

test('parseLoadArgs supports single GPU selection and dual TP', () => {
  const config = resolveConfig({});
  const single = parseLoadArgs({ mode: 'single', gpu: 1 }, config);
  assert.deepEqual(single.value, { mode: 'single', gpu: 1, waitSeconds: 480 });
  const dual = parseLoadArgs({ mode: 'dual' }, config);
  assert.deepEqual(dual.value, { mode: 'dual', gpu: null, waitSeconds: 480 });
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
  assert.ok(slots.some((entry) => entry.injected === 'conversation.composer.dock'));
  assert.ok(slots.some((entry) => entry.registered?.name === 'conversation.composer.dock'
    && entry.registered?.id === 'qwen4-service' && entry.registered?.locale === 'qwen4Service'));
});
