#!/usr/bin/env node
/**
 * Manual CLI for the same Qwen4 service helpers used by the DSH plugin.
 *
 *   node tools/qwen4ctl.mjs status [--tail-lines 8] [--json]
 *   node tools/qwen4ctl.mjs unload [--wait-seconds 60] [--json]
 *   node tools/qwen4ctl.mjs load --mode single --gpu 1 [--model original|uncensored] [--spec dflash|mtp] [--bind-host 127.0.0.1|0.0.0.0] [--wait-seconds 480] [--json]
 *   node tools/qwen4ctl.mjs load --mode dual [--model original|uncensored] [--spec dflash|mtp] [--bind-host ...] [--wait-seconds 480] [--json]
 *
 * Uses the plugin defaults (cordis.patch.yml is not parsed); the default
 * speculative method is DFlash2 since 2026-12-22. The DSH tools use the
 * profile row config, so edit that file for persistent overrides.
 */

import process from 'node:process';
import { loadQwen4, resolveConfig, statusQwen4, unloadQwen4 } from '../lib/qwen4.js';

const USAGE = `Usage:
  qwen4ctl status [--tail-lines N] [--json]
  qwen4ctl load --mode single --gpu 0|1 [--model ID] [--spec dflash|mtp] [--bind-host HOST] [--wait-seconds N] [--json]
  qwen4ctl load --mode dual [--model ID] [--spec dflash|mtp] [--bind-host HOST] [--wait-seconds N] [--json]
  qwen4ctl unload [--wait-seconds N] [--json]

Options:
  --mode single|dual     required for load
  --gpu INDEX            single mode only (default 0)
  --model ID             model variant (original|uncensored; default original)
  --spec METHOD          speculative decoding: dflash (default) or mtp
  --bind-host HOST       listen address (default 127.0.0.1; 0.0.0.0 for LAN)
  --wait-seconds N       load default 480, unload default 60; 0 = do not wait
  --tail-lines N         status log tail (default 8); 0 = omit
  --json                 print the raw result JSON
  --no-wait              shorthand for --wait-seconds 0 (load/unload)
  -h, --help             this text
`;

function parseArgv(argv) {
  const options = { json: false, positional: [] };
  const takeValue = (name, index) => {
    const value = argv[index + 1];
    if (value === undefined || value.startsWith('--')) throw new Error(`${name} 需要一个值`);
    return value;
  };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === '--json') options.json = true;
    else if (arg === '--no-wait') options.waitSeconds = 0;
    else if (arg === '--help' || arg === '-h') options.help = true;
    else if (arg === '--mode') {
      options.mode = takeValue(arg, index);
      index += 1;
    } else if (arg === '--gpu') {
      const raw = takeValue(arg, index);
      index += 1;
      const gpu = Number.parseInt(raw, 10);
      if (!Number.isInteger(gpu)) throw new Error('--gpu 必须是整数');
      options.gpu = gpu;
    } else if (arg === '--model') {
      options.model = takeValue(arg, index);
      index += 1;
    } else if (arg === '--spec') {
      const value = takeValue(arg, index);
      if (value !== 'dflash' && value !== 'mtp') {
        throw new Error('--spec 必须是 dflash 或 mtp');
      }
      options.spec = value;
      index += 1;
    } else if (arg === '--bind-host') {
      options.bindHost = takeValue(arg, index);
      index += 1;
    } else if (arg === '--wait-seconds') {
      const raw = takeValue(arg, index);
      index += 1;
      const value = Number.parseInt(raw, 10);
      if (!Number.isInteger(value)) throw new Error('--wait-seconds 必须是整数');
      options.waitSeconds = value;
    } else if (arg === '--tail-lines') {
      const raw = takeValue(arg, index);
      index += 1;
      const value = Number.parseInt(raw, 10);
      if (!Number.isInteger(value)) throw new Error('--tail-lines 必须是整数');
      options.tailLines = value;
    } else if (arg.startsWith('-')) {
      throw new Error(`未知选项：${arg}`);
    } else {
      options.positional.push(arg);
    }
  }
  return options;
}

function output(result, asJson) {
  if (asJson) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
    return;
  }
  process.stdout.write(`${result.message ?? ''}\n`);
  if (result.logPath && result.ok === true && result.code !== 'status') {
    process.stdout.write(`日志：${result.logPath}\n`);
  }
  if (Array.isArray(result.logTail) && result.logTail.length > 0
    && (result.ok !== true || result.code === 'status' && result.service?.status !== 'running')) {
    process.stdout.write(`最近日志：\n${result.logTail.slice(-8).join('\n')}\n`);
  }
}

async function main() {
  let options;
  try {
    options = parseArgv(process.argv.slice(2));
  } catch (error) {
    process.stderr.write(`${error.message}\n\n${USAGE}`);
    process.exitCode = 2;
    return;
  }
  if (options.help || options.positional.length === 0) {
    process.stdout.write(USAGE);
    return;
  }
  const command = options.positional[0];
  const config = resolveConfig({});
  if (options.bindHost !== undefined) config.bindHost = options.bindHost;
  if (options.spec !== undefined) config.specMethod = options.spec;
  const logger = {
    info: (...args) => process.stderr.write(`[qwen4ctl] ${args.join(' ')}\n`),
    warn: (...args) => process.stderr.write(`[qwen4ctl] ${args.join(' ')}\n`),
    error: (...args) => process.stderr.write(`[qwen4ctl] ${args.join(' ')}\n`),
  };
  const controller = new AbortController();
  process.once('SIGINT', () => controller.abort());
  process.once('SIGTERM', () => controller.abort());

  let result;
  if (command === 'status') {
    result = await statusQwen4(config, { tail_lines: options.tailLines }, { log: logger });
  } else if (command === 'unload') {
    const rawArgs = options.waitSeconds === undefined ? {} : { wait_seconds: options.waitSeconds };
    result = await unloadQwen4(config, rawArgs, { log: logger, signal: controller.signal });
  } else if (command === 'load') {
    if (options.mode === undefined) {
      process.stderr.write(`load 需要 --mode single|dual\n\n${USAGE}`);
      process.exitCode = 2;
      return;
    }
    const rawArgs = { mode: options.mode };
    if (options.gpu !== undefined) rawArgs.gpu = options.gpu;
    if (options.model !== undefined) rawArgs.model = options.model;
    if (options.waitSeconds !== undefined) rawArgs.wait_seconds = options.waitSeconds;
    result = await loadQwen4(config, rawArgs, { log: logger, signal: controller.signal });
  } else {
    process.stderr.write(`未知命令：${command}\n\n${USAGE}`);
    process.exitCode = 2;
    return;
  }
  output(result, options.json);
  if (result.ok !== true) process.exitCode = 1;
}

main().catch((error) => {
  process.stderr.write(`${error?.stack ?? error}\n`);
  process.exitCode = 1;
});
