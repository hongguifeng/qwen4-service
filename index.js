/**
 * Qwen4 service — Host half.
 *
 * Registers three routes on Connection's authenticated `/api` fence:
 *
 *   GET  /api/qwen4.status  current model/service information + startup progress
 *   POST /api/qwen4.load    start the local Qwen4 vLLM server (single GPU or dual TP=2)
 *   POST /api/qwen4.unload  stop it and wait for the port / VRAM to be released
 *
 * The Web UI's composer-dock pill calls these routes. The same core helpers
 * are reused by tools/qwen4ctl.mjs for manual operation. No agent tool is
 * registered: this plugin is a user-facing control surface.
 */

import { fail, loadQwen4, resolveConfig, statusQwen4, unloadQwen4 } from './lib/qwen4.js';

export const name = 'qwen4-service';
export const inject = ['connection'];

/** Authenticated Host routes; the client calls their document-relative form. */
export const STATUS_PATH = '/api/qwen4.status';
export const LOAD_PATH = '/api/qwen4.load';
export const UNLOAD_PATH = '/api/qwen4.unload';

function safeErrorMessage(error) {
  return error instanceof Error && error.message !== '' ? error.message : String(error);
}

function json(value, status = 200) {
  return new Response(JSON.stringify(value), {
    status,
    headers: {
      'content-type': 'application/json; charset=utf-8',
      'cache-control': 'no-store',
      'x-content-type-options': 'nosniff',
    },
  });
}

function statusFor(result) {
  if (result?.ok === true) return 200;
  if (result?.code === 'invalid_arguments' || result?.code === 'invalid_body') return 400;
  return 409;
}

/** Read a JSON object body, returning an error marker for malformed input. */
async function readJsonBody(request) {
  try {
    const body = await request.json();
    if (body === null || typeof body !== 'object' || Array.isArray(body)) {
      return { error: '请求体必须是 JSON 对象。' };
    }
    return { value: body };
  } catch {
    return { error: '请求体不是合法 JSON。' };
  }
}

/**
 * Install the three authenticated routes.
 * @param ctx - Host context carrying Connection.
 * @param rawConfig - row config.
 */
export function apply(ctx, rawConfig = {}) {
  const config = resolveConfig(rawConfig);
  const log = typeof ctx.logger === 'function' ? ctx.logger('qwen4-service') : (ctx.logger ?? console);

  ctx.effect(
    () => ctx.connection.fetch.register({
      path: STATUS_PATH,
      methods: ['GET'],
      requestBody: 'buffered',
      fetch: async () => {
        try {
          const result = await statusQwen4(config, { tail_lines: config.tailLines }, { log });
          return json({ ...result, ts: new Date().toISOString() }, 200);
        } catch (error) {
          log.error?.(`qwen4-service: status failed: ${safeErrorMessage(error)}`);
          return json(fail('internal_error', `读取 Qwen4 状态失败：${safeErrorMessage(error)}`), 500);
        }
      },
    }),
    'qwen4-service: status route',
  );

  ctx.effect(
    () => ctx.connection.fetch.register({
      path: LOAD_PATH,
      methods: ['POST'],
      requestBody: 'buffered',
      fetch: async (request) => {
        const parsed = await readJsonBody(request);
        if (parsed.error !== undefined) return json(fail('invalid_body', parsed.error), 400);
        const body = parsed.value;
        try {
          // The UI gets an immediate answer and follows the load with status
          // polling; the background process keeps loading if the panel closes.
          const rawArgs = {
            mode: body.mode,
            gpu: body.gpu,
            wait: false,
          };
          if (body.model !== undefined) rawArgs.model = body.model;
          const result = await loadQwen4(config, rawArgs, { log });
          return json(result, statusFor(result));
        } catch (error) {
          log.error?.(`qwen4-service: load failed: ${safeErrorMessage(error)}`);
          return json(fail('internal_error', `启动 Qwen4 时出错：${safeErrorMessage(error)}`), 500);
        }
      },
    }),
    'qwen4-service: load route',
  );

  ctx.effect(
    () => ctx.connection.fetch.register({
      path: UNLOAD_PATH,
      methods: ['POST'],
      requestBody: 'buffered',
      fetch: async (request) => {
        const parsed = await readJsonBody(request);
        if (parsed.error !== undefined) return json(fail('invalid_body', parsed.error), 400);
        const body = parsed.value;
        const rawArgs = {};
        if (body.wait_seconds !== undefined) rawArgs.wait_seconds = body.wait_seconds;
        try {
          // Stop waits for the process and port; this is quick compared with
          // the 5-6 minute model load.
          const result = await unloadQwen4(config, rawArgs, { log });
          return json(result, statusFor(result));
        } catch (error) {
          log.error?.(`qwen4-service: unload failed: ${safeErrorMessage(error)}`);
          return json(fail('internal_error', `停止 Qwen4 时出错：${safeErrorMessage(error)}`), 500);
        }
      },
    }),
    'qwen4-service: unload route',
  );
}
