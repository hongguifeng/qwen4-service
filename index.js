/**
 * Qwen4 service — DSH Host plugin.
 *
 * Gives the agent three tools:
 *   qwen4_load    start the local Qwen4 vLLM server (single GPU or dual-GPU TP=2)
 *   qwen4_unload  stop it and wait for the port / VRAM to be released
 *   qwen4_status  report health, mode, PID, GPU memory and recent log lines
 *
 * The Host row itself only wires the tool-only row into the standard agent
 * preset (through the supported config editor). The preset row sees
 * `toolOnly: true` and registers the tools in each agent's scope.
 */

import { fail, loadQwen4, resolveConfig, statusQwen4, unloadQwen4 } from './lib/qwen4.js';

export const name = 'qwen4-service';
export const inject = ['tools'];

const LOAD_NAME = 'qwen4_load';
const UNLOAD_NAME = 'qwen4_unload';
const STATUS_NAME = 'qwen4_status';
const TOOL_ROW_ID = 'tool-qwen4-service';

const SERVICE_OBJECT_SCHEMA = {
  type: 'object',
  additionalProperties: true,
  properties: {
    running: { type: 'boolean' },
    healthy: { type: 'boolean' },
    status: { type: 'string' },
    pid: { type: ['integer', 'null'] },
    mode: { type: ['string', 'null'] },
    tp: { type: ['integer', 'null'] },
    gpus: { type: 'array', items: { type: 'integer' } },
    port: { type: 'integer' },
    model: { type: ['string', 'null'] },
    logPath: { type: ['string', 'null'] },
    baseUrl: { type: 'string' },
  },
};

const OUTPUT_SCHEMA = {
  type: 'object',
  additionalProperties: true,
  properties: {
    ok: { type: 'boolean' },
    code: { type: 'string' },
    message: { type: 'string' },
    service: SERVICE_OBJECT_SCHEMA,
    logTail: { type: 'array', items: { type: 'string' } },
  },
  required: ['ok', 'code', 'message'],
};

const LOAD_PARAMETERS = {
  type: 'object',
  additionalProperties: false,
  properties: {
    mode: {
      type: 'string',
      enum: ['single', 'dual'],
      description:
        'How to load the model. "single" uses one GPU (choose it with `gpu`); "dual" uses tensor parallel '
        + 'across GPUs 0 and 1 (TP=2, the current production mode).',
    },
    gpu: {
      type: 'integer',
      minimum: 0,
      maximum: 15,
      description:
        'GPU index for single mode only (0 or 1 on this machine; default 0). Ignored for dual mode, '
        + 'which always uses the configured two cards (0,1).',
    },
    wait: {
      type: 'boolean',
      description:
        'Wait for /health by default. Set false to return immediately after starting the process; '
        + 'use qwen4_status to follow progress.',
    },
    wait_seconds: {
      type: 'integer',
      minimum: 0,
      maximum: 720,
      description:
        'Maximum seconds to wait for /health when waiting (default 480, max 720). Loading takes about '
        + '5-6 minutes; if the timeout expires the process keeps loading in the background.',
    },
  },
  required: ['mode'],
};

const UNLOAD_PARAMETERS = {
  type: 'object',
  additionalProperties: false,
  properties: {
    wait_seconds: {
      type: 'integer',
      minimum: 0,
      maximum: 180,
      description:
        'Maximum seconds to wait for the process to stop and the port to close (default 60). '
        + '0 sends SIGTERM and returns without waiting.',
    },
  },
};

const STATUS_PARAMETERS = {
  type: 'object',
  additionalProperties: false,
  properties: {
    tail_lines: {
      type: 'integer',
      minimum: 0,
      maximum: 40,
      description: 'Number of recent log lines to include (default 8; 0 omits the tail).',
    },
  },
};

const LOAD_DESCRIPTION =
  'Start the local Qwen4-35B-A3B vLLM server on 127.0.0.1:8100. Use mode "single" for one GPU '
  + '(set gpu; 0 or 1), or mode "dual" for TP=2 across GPUs 0 and 1. Loading takes about 5-6 minutes; '
  + 'by default the tool waits for /health and returns when the model is ready. Set wait=false to return '
  + 'immediately, or use qwen4_status to follow progress. If a server is already running (or still starting), '
  + 'the call returns code "already_running" with its current mode; unload it first to change mode. The tool '
  + 'does not touch weights: loading runs the already-patched local vLLM stack on the fixed uncleaned Qwen4 '
  + 'checkpoint.';

const UNLOAD_DESCRIPTION =
  'Stop the local Qwen4 vLLM server started on 127.0.0.1:8100, then wait until the port is closed and the '
  + 'GPU memory is released. Active generation requests are interrupted. Use qwen4_status first if you need '
  + 'to know the current mode; call qwen4_load afterwards to start again. Refuses to kill an unrelated '
  + 'process that happens to hold the configured port.';

const STATUS_DESCRIPTION =
  'Report whether the local Qwen4 server is running or healthy, its mode (single/dual), GPU list, TP size, '
  + 'PID, port, model, current GPU memory use, and recent log lines. Read-only; this does not start or stop '
  + 'anything.';

function safeErrorMessage(error) {
  return error instanceof Error && error.message !== '' ? error.message : String(error);
}

function text(value) {
  return value !== null && typeof value === 'object' ? value : {};
}

function renderWithTail(_args, value, { tail = true } = {}) {
  const result = text(value);
  let message = typeof result.message === 'string' && result.message !== '' ? result.message : '操作完成。';
  if (tail && result.ok !== true && Array.isArray(result.logTail) && result.logTail.length > 0) {
    message += `\n最近日志：\n${result.logTail.slice(-8).join('\n')}`;
  } else if (tail && result.ok === true && result.code === 'starting'
    && Array.isArray(result.logTail) && result.logTail.length > 0) {
    message += `\n最近日志：\n${result.logTail.slice(-8).join('\n')}`;
  }
  return [{ type: 'text', text: message }];
}

function renderLoad(args, value) {
  return renderWithTail(args, value);
}

function renderUnload(args, value) {
  return renderWithTail(args, value);
}

function renderStatus(args, value) {
  const result = text(value);
  let message = typeof result.message === 'string' && result.message !== '' ? result.message : '状态未知。';
  const service = text(result.service);
  if (service.status === 'running') {
    if (Array.isArray(service.gpus) && service.gpus.length > 0) {
      const gpuText = Array.isArray(result.gpus)
        ? result.gpus.filter((gpu) => service.gpus.includes(gpu.index))
          .map((gpu) => `GPU ${gpu.index} ${gpu.usedMiB}/${gpu.totalMiB} MiB`).join('；')
        : '';
      if (gpuText !== '') message += `\n显存：${gpuText}`;
    }
    if (typeof service.logPath === 'string') message += `\n日志：${service.logPath}`;
  } else if (Array.isArray(result.logTail) && result.logTail.length > 0) {
    message += `\n最近日志：\n${result.logTail.slice(-8).join('\n')}`;
  }
  return [{ type: 'text', text: message }];
}

/**
 * Register the three tools in the current (agent-scoped) context.
 * @param ctx - preset/tool context.
 * @param config - resolved config.
 * @param log - logger.
 * @returns disposer.
 */
function registerTools(ctx, config, log) {
  const disposers = [];

  disposers.push(ctx.tools.register({
    name: LOAD_NAME,
    description: LOAD_DESCRIPTION,
    parameters: LOAD_PARAMETERS,
    output: { schema: OUTPUT_SCHEMA, render: renderLoad },
    timeoutMs: 800000,
    presentCall(rawArgs) {
      const args = rawArgs && typeof rawArgs === 'object' ? rawArgs : {};
      return {
        card: 'generic',
        title: args.mode === 'dual' ? 'Load Qwen4 (dual TP)' : `Load Qwen4 (GPU ${args.gpu ?? 0})`,
        kind: 'other',
        rawInput: { mode: args.mode, gpu: args.gpu },
      };
    },
    async execute(rawArgs, exec) {
      try {
        return await loadQwen4(config, rawArgs, { log, signal: exec?.signal });
      } catch (error) {
        log.error?.(`qwen4_load failed: ${safeErrorMessage(error)}`);
        return fail('internal_error', `启动 Qwen4 时出错：${safeErrorMessage(error)}`);
      }
    },
  }));

  disposers.push(ctx.tools.register({
    name: UNLOAD_NAME,
    description: UNLOAD_DESCRIPTION,
    parameters: UNLOAD_PARAMETERS,
    output: { schema: OUTPUT_SCHEMA, render: renderUnload },
    timeoutMs: 240000,
    presentCall(rawArgs) {
      return { card: 'generic', title: 'Unload Qwen4', kind: 'other', rawInput: rawArgs };
    },
    async execute(rawArgs, exec) {
      try {
        return await unloadQwen4(config, rawArgs, { log, signal: exec?.signal });
      } catch (error) {
        log.error?.(`qwen4_unload failed: ${safeErrorMessage(error)}`);
        return fail('internal_error', `停止 Qwen4 时出错：${safeErrorMessage(error)}`);
      }
    },
  }));

  disposers.push(ctx.tools.register({
    name: STATUS_NAME,
    description: STATUS_DESCRIPTION,
    parameters: STATUS_PARAMETERS,
    output: { schema: OUTPUT_SCHEMA, render: renderStatus },
    timeoutMs: 30000,
    presentCall(rawArgs) {
      return { card: 'generic', title: 'Check Qwen4 service', kind: 'other', rawInput: rawArgs };
    },
    async execute(rawArgs) {
      try {
        return await statusQwen4(config, rawArgs, { log });
      } catch (error) {
        log.error?.(`qwen4_status failed: ${safeErrorMessage(error)}`);
        return fail('internal_error', `读取 Qwen4 状态时出错：${safeErrorMessage(error)}`);
      }
    },
  }));

  return () => {
    for (const dispose of disposers) {
      try {
        dispose?.();
      } catch {
        // A disposer that already ran is not an error here.
      }
    }
  };
}

/** Fields the preset tool row needs. */
function presetConfig(config) {
  return {
    serveScript: config.serveScript,
    serveShell: config.serveShell,
    modelDir: config.modelDir,
    modelName: config.modelName,
    port: config.port,
    context: config.context,
    mtp: config.mtp,
    indexShare: config.indexShare,
    gpuMemory: config.gpuMemory,
    seqs: config.seqs,
    batchTokens: config.batchTokens,
    moeBackend: config.moeBackend,
    pleGpu: config.pleGpu,
    ssdOffload: config.ssdOffload,
    dualGpus: config.dualGpus,
    logDir: config.logDir,
    stateFile: config.stateFile,
    waitSeconds: config.waitSeconds,
    unloadWaitSeconds: config.unloadWaitSeconds,
    tailLines: config.tailLines,
    gpuHeadroomMiB: config.gpuHeadroomMiB,
  };
}

/**
 * Append/refresh the tool-only row in the standard agent preset. This is the
 * same idempotent configEditor flow used by the profile's other local tools.
 */
async function ensurePresetToolRow(ctx, config, log) {
  const editor = ctx.get('configEditor');
  if (editor === undefined || typeof editor.edit !== 'function' || typeof editor.entries !== 'function') {
    log.warn?.('qwen4-service: configEditor is unavailable; tools were not added to the standard preset');
    return;
  }
  const entry = editor.entries().find((candidate) => {
    const id = candidate?.options?.id;
    const name = candidate?.options?.name;
    return id === 'preset-standard' && name === '@deepseek-ai/dsh-agent-preset';
  });
  if (entry === undefined) {
    log.warn?.('qwen4-service: the standard agent preset entry is not addressable; tools will not be visible to agents');
    return;
  }
  const toolRow = {
    id: TOOL_ROW_ID,
    // The preset loader resolves bare package names from the dsh installation,
    // so use the absolute file URL of this linked module.
    name: import.meta.url,
    config: { toolOnly: true, ensurePreset: false, ...presetConfig(config) },
  };
  await editor.edit(entry, (current, inherited) => {
    const currentPlugins = Array.isArray(current.plugins) ? current.plugins : undefined;
    const inheritedPlugins = Array.isArray(inherited.plugins) ? inherited.plugins : [];
    const base = (currentPlugins ?? inheritedPlugins).slice();
    const index = base.findIndex((row) => row !== null && typeof row === 'object' && row.id === TOOL_ROW_ID);
    if (index >= 0) {
      base[index] = { ...toolRow };
      return { ...inherited, ...current, plugins: base };
    }
    return { ...inherited, ...current, plugins: [...base, toolRow] };
  });
  log.info?.('qwen4-service: added qwen4 tools to the standard agent preset');

  const presets = ctx.get('agentPresets');
  const agents = ctx.get('agents');
  if (presets !== undefined && agents !== undefined && typeof presets.recompose === 'function') {
    for (const agent of agents.list()) {
      try {
        const presetId = presets.presetForSession(agent.session);
        if (presetId === 'standard') await presets.recompose(agent.ctx, presetId);
      } catch (error) {
        log.warn?.(`qwen4-service: could not recompose ${agent.session?.id ?? '?'}: ${safeErrorMessage(error)}`);
      }
    }
  }
}

/**
 * Install either the tool row (preset scope) or the Host helper that adds that
 * row to the standard preset.
 * @param ctx - Host or preset plugin context.
 * @param rawConfig - resolved row config.
 */
export function apply(ctx, rawConfig = {}) {
  const config = resolveConfig(rawConfig);
  const log = typeof ctx.logger === 'function' ? ctx.logger('qwen4-service') : (ctx.logger ?? console);

  if (config.toolOnly) {
    return registerTools(ctx, config, log);
  }

  if (config.ensurePreset) {
    ctx.effect(() => {
      const timer = setTimeout(() => {
        void ensurePresetToolRow(ctx, config, log).catch((error) => {
          log.warn?.(`qwen4-service: could not add tools to the standard preset: ${safeErrorMessage(error)}`);
        });
      }, 2000);
      timer.unref?.();
      return () => clearTimeout(timer);
    }, 'qwen4-service: ensure preset tool row');
  }
}
