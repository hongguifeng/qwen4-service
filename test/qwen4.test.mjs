import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  buildServiceEnv,
  parseLoadArgs,
  parseStatusArgs,
  parseUnloadArgs,
  resolveConfig,
} from '../lib/qwen4.js';
import { apply } from '../index.js';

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

test('toolOnly plugin registers the three tools and rejects bad load args without side effects', async () => {
  const registered = [];
  const ctx = {
    tools: {
      register(definition) {
        registered.push(definition);
        return () => {};
      },
    },
    logger: () => ({ info() {}, warn() {}, error() {} }),
  };
  apply(ctx, { toolOnly: true });
  assert.deepEqual(registered.map((tool) => tool.name).sort(), ['qwen4_load', 'qwen4_status', 'qwen4_unload']);
  const load = registered.find((tool) => tool.name === 'qwen4_load');
  assert.equal(load.parameters.properties.mode.enum.join(','), 'single,dual');
  const result = await load.execute({ mode: 'nope' }, { signal: new AbortController().signal });
  assert.equal(result.ok, false);
  assert.equal(result.code, 'invalid_arguments');
});
