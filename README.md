# Qwen4 模型服务（@local/qwen4-service）

给 DSH agent 三个工具，用来加载和卸载本机 `127.0.0.1:8100` 上的 Qwen4-35B-A3B vLLM 服务：

| 工具 | 作用 |
|---|---|
| `qwen4_load` | 启动服务。`mode=single` 用单卡，可指定 `gpu`（0 或 1）；`mode=dual` 用双卡 TP=2；默认等待 `/health` |
| `qwen4_unload` | 停止服务，等待端口关闭、显存释放；正在生成的请求会被中断 |
| `qwen4_status` | 只读查询：运行/健康状态、单卡或双卡、GPU、TP、PID、端口、显存、最近日志 |

> 这是 **Host-only 工具插件**，没有 Web 按钮；由 agent 按用户要求调用。插件本身不改模型权重，只是
> 调用现有的 `/data/qwen4/serve_qwen4.sh`，并复用已合入的本地 vLLM 栈。

## 工具参数

### `qwen4_load`

| 参数 | 必填 | 说明 |
|---|---|---|
| `mode` | 是 | `single`：单卡；`dual`：双卡 TP=2（GPU 0,1） |
| `gpu` | 否 | 仅 `single` 有效；GPU 序号（本机 0 或 1；默认 0） |
| `wait` | 否 | 默认 `true`，等待 `/health`；`false` 立即返回（服务继续后台加载） |
| `wait_seconds` | 否 | 等待上限，0–720 秒；默认 480；超时后进程继续加载，返回 `code: starting` |

加载比卸载慢得多：本机冷加载大约 **5–6 分钟**。如果服务已在运行或仍在加载，`qwen4_load`
返回 `code: already_running`；要切换单卡/双卡，先调用 `qwen4_unload`。

### `qwen4_unload`

| 参数 | 必填 | 说明 |
|---|---|---|
| `wait_seconds` | 否 | 等待退出的上限，0–180 秒；默认 60；0 表示只发 SIGTERM 不等待 |

先发 `SIGTERM`；超时后对进程组发 `SIGKILL`。不会终止“占用 8100 但不是 Qwen4/vLLM”的其他进程。

### `qwen4_status`

| 参数 | 必填 | 说明 |
|---|---|---|
| `tail_lines` | 否 | 附带最近日志行数，0–40，默认 8 |

## 示例

用户说：

- “把 Qwen4 加载到 GPU1 上，单卡” → agent 调
  `qwen4_load {"mode":"single","gpu":1}`
- “换双卡 TP 跑” → 先 `qwen4_unload {}`，再 `qwen4_load {"mode":"dual"}`
- “现在模型加载好了吗” → `qwen4_status {}`

## 行为与安全

- **模式**：
  - `single`：设置 `QWEN_TP=1`、`QWEN_GPU=<gpu>`，只占用指定 GPU；
  - `dual`：设置 `QWEN_TP=2`、`QWEN_GPU=0,1`，使用配置中的 `dualGpus`（默认 `[0,1]`）。
- **启动前检查**：端口是否有其他进程、目标 GPU 是否存在、目标 GPU 空闲显存是否足够
  （要求 `gpuMemory * total + gpuHeadroomMiB`）、启动脚本是否可读。
- **状态记录**：状态写在 `stateFile`（默认 `/home/hong/.dsh/qwen4-service/state.json`，0600），
  记录 PID、模式、GPU、端口、日志路径；服务由外部命令启动时也能通过端口和 `/proc` 推断当前模式。
- **停止**：优先按监听 8100 的 PID / 状态文件 PID 找到进程；确认命令行含 `vllm serve` 或
  `serve_qwen4.sh` 后才操作；`detached` 启动的进程会连同进程组一起停止。
- **日志**：每次加载写入 `/data/qwen4/qwen4-plugin-<mode>[-gpuN]-<时间>.log`；`qwen4_status`
  返回路径和尾部。启动失败/超时时也会返回日志尾部。
- **精度**：插件不修改权重、量化、KV cache 或 vLLM 源码；沿用本机现有 Qwen4 栈。

## 配置

`cordis.patch.yml` 的 Host 行配置（同时会复制给工具行）：

| 字段 | 默认 | 说明 |
|---|---|---|
| `serveScript` | `/data/qwen4/serve_qwen4.sh` | 启动脚本 |
| `serveShell` | `/bin/bash` | 用来执行脚本的 shell |
| `modelDir` | `/data/models/Qwen4-35B-A3B-Uncensored-FP8/fp8` | 模型目录 |
| `modelName` | `Qwen4-35B-A3B-FP8` | `--served-model-name` |
| `port` | `8100` | 服务端口（127.0.0.1） |
| `context` | `1048576` | `--max-model-len` |
| `mtp` | `3` | MTP 投机 token 数；0 关闭 |
| `indexShare` | `true` | `QWEN_INDEX_SHARE=1` |
| `gpuMemory` | `0.90` | `--gpu-memory-utilization` |
| `seqs` | `4` | `--max-num-seqs` |
| `batchTokens` | `4096` | `--max-num-batched-tokens` |
| `moeBackend` | `auto` | `QWEN_MOE_BACKEND` |
| `pleGpu` | `false` | `QWEN_PLE_GPU=1` 把 PLE 表放 GPU（当前实测无收益，默认关） |
| `ssdOffload` | `false` | `QWEN_SSD_OFFLOAD=1` |
| `dualGpus` | `[0, 1]` | 双卡模式用的两张卡 |
| `logDir` | `/data/qwen4` | 日志目录 |
| `stateFile` | `/home/hong/.dsh/qwen4-service/state.json` | 状态文件 |
| `waitSeconds` | `480` | 默认加载等待秒数 |
| `unloadWaitSeconds` | `60` | 默认卸载等待秒数 |
| `tailLines` | `8` | 默认日志尾行数 |
| `gpuHeadroomMiB` | `2048` | 启动前要求额外空闲显存 |
| `ensurePreset` | `true` | Host 行自动把工具行加进标准 agent preset |
| `toolOnly` | `false` | 由自动生成的 preset 工具行设为 `true` |

`dualGpus` 当前固定为 `[0,1]`；单卡用 `gpu` 参数选择 0/1。

## 安装

插件目录本身是一个独立 git 仓库：

```bash
cd /home/hong/Documents/deepseek-harness/default-workspace/plugin-src/qwen4-service
npm test
```

在 DSH 中通过 `plugin_manager` 安装这个目录：

```text
plugin_manager action=install_bundle target=/home/hong/Documents/deepseek-harness/default-workspace/plugin-src/qwen4-service
```

安装后 Host 行会自动把 `tool-qwen4-service` 行写入 `preset-standard`（幂等），并把当前已存在的
顶层 agent 重新组合。**如果安装发生在某个回合进行中，当前回合的模型工具表可能已经生成；新工具会在
下一回合或新会话出现。** 如果没出现，检查 `~/.dsh/profiles/web/cordis.patch.yml` 中是否已有
`tool-qwen4-service` 行（在 `preset-standard` 下），必要时重启 `dsh-web`。

卸载 bundle 时，`plugin_manager` 只移除 bundle 行；`tool-qwen4-service` 行可能仍留在 profile
patch 里。若不再使用，请从 `preset-standard` 的 `plugins` 列表中删除该行。

## 手工 CLI

`tools/qwen4ctl.mjs` 复用同一套核心逻辑，方便不开 DSH 时测试/操作（使用插件默认配置，不读 profile 覆盖项）：

```bash
cd /home/hong/Documents/deepseek-harness/default-workspace/plugin-src/qwen4-service

node tools/qwen4ctl.mjs status
node tools/qwen4ctl.mjs unload
node tools/qwen4ctl.mjs load --mode single --gpu 1
node tools/qwen4ctl.mjs load --mode dual
node tools/qwen4ctl.mjs status --json
```

## 已知限制

- 加载是同步等待：默认最多 480 秒；超时后进程仍在后台运行，返回 `starting`，用 `qwen4_status` 跟进。
- 单卡高上下文（1M）下 `dual` 的两个 GPU 都用上；单卡是否足够取决于 `gpuMemory` 与 KV 需求。
- 只支持 Linux（依赖 `/proc`、`nvidia-smi`、`ss`/`lsof` 和 systemd 机器上的本机脚本）。
- 当前没有 UI 按钮/面板，只有 agent 工具；如果以后加 UI，可直接复用 `lib/qwen4.js`。
- 不负责改 profile 的 `qwen4-local` provider 模型配置；它只控制 8100 服务本身。
