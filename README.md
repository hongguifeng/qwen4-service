# Qwen4 模型服务（@local/qwen4-service）

在 Harness Web UI 输入框下方的 **composer dock** 增加一个 Qwen4 状态小胶囊（和 GPU 温度胶囊相邻）。
胶囊只显示一个状态点 + `模型`（英文 locale 为 `Model`），加载状态只通过点的颜色/闪动表示；
点开后是模型服务面板：显示当前已加载模型的名称、版本（原版 / Uncensored 1.8）、
KV 缓存总量与已用量、模式/GPU、**投机解码（默认 DFlash2，面板按实际运行方式动态显示
DFlash2/MTP）**、PID，并提供**加载 / 卸载**、
单卡（GPU 0 或 1）或双卡 TP=2、原版/Uncensored 模型版本的选择，以及加载过程进度。

这是给**人手动操作**的 UI 插件，不向 agent 注册工具；模型加载/卸载由页面按钮触发。
`tools/qwen4ctl.mjs` 只是同底层逻辑的命令行入口，方便调试。

## 界面

### composer dock 胶囊

视觉上只有一个状态点 + `模型` 两个字（英文 locale 为 `Model`），不再显示模式/进度文字；
鼠标悬停仍可看完整状态、模式、上下文和 API。点的含义：

| 点 | 状态 |
|---|---|
| 蓝色 | 已加载、运行中（`/health` 200） |
| 黄色闪动 | 加载中，或首次读取状态中 |
| 灰色 | 未加载 / 已停止 |
| 红色 | 异常、启动失败、端口被占用，或插件读不到状态 |

点开面板后才有完整模型信息、进度和加载/卸载按钮。

### 面板

- **模型信息**：已加载时显示模型名、版本（原版 / Uncensored 1.8）、
  **KV 总量**（如 `4,321,181 tokens · 98.48 GiB`，悬停显示 `4.12× 1M` 和每卡 KV 显存）、
  **KV 已用**（如 `0.0% · 0 tokens · 0.00 GiB`）、模式（`双卡 TP=2（GPU 0,1）` 或 `单卡 GPU 1`）、
  服务地址/PID、**投机解码**（运行中的服务显示 `DFlash2 · 每步 7 个草稿` 或 `MTP · 每步 3 个草稿`，
  方法/草稿数从运行进程的 `--speculative-config` 推断；未加载时显示配置的默认方式，
  默认 DFlash2；悬停 DFlash2 行显示草稿模型路径）。显存、模型路径、日志路径不在面板里显示（日志仍写入磁盘）。
  - 加载中/未加载时没有 `/metrics`，此时显示待加载模型的上下文（如 `1,048,576 (1M)`）作为回退；
    运行后自动换成 KV 总量/已用。
  - KV 数据来自 vLLM 的 `/metrics`：`vllm:cache_config_info` 提供总 token 容量和 block 几何，
    `vllm:kv_cache_usage_perc` 提供 0..1 的使用率；总 KV 显存来自启动日志的
    `Current kv cache memory in use is X GiB`（每卡）× TP 数。
- **启动进度**：加载中显示真实日志驱动的阶段和百分比：
  - 启动进程 → 初始化推理引擎 → 加载主模型权重（含 `n/33 分片`）→ 加载草稿权重（MTP 或 DFlash2）→
    捕获 CUDA Graph → 预热 Qwen4 内核 → 启动 HTTP 服务 → 就绪；
  - 进度条下方有已用时间和“首次加载约需 5–6 分钟”的提示。
  - 进度是**按 vLLM 日志里程碑估算**的，不是精确 ETA；`/health` 返回 200 后固定为 100%。
- **模型版本**：两个按钮——`原版`（`/data/models/Qwen4-35B-A3B-FP8`，默认）和
  `Uncensored 1.8`（`/data/models/Qwen4-35B-A3B-Uncensored-FP8/fp8`）。
  - 未加载时可切换；运行中/加载中时锁定，先卸载再切换。两个版本的 served model name
    都保持 `Qwen4-35B-A3B-FP8`，DSH 里现有 `qwen4-local` provider 不用改。
- **模式选择**：三个按钮——单卡 GPU0、单卡 GPU1、双卡 TP=2。
  - 未加载时可切换；运行中/加载中时锁定，并提示“先卸载再切换”。
- **加载 / 卸载**：
  - 未加载/失败：主按钮“加载到 GPU N”或“加载双卡 TP=2”；
  - 运行中：危险按钮“卸载”，二次确认后执行，会中断正在生成的请求；
  - 加载中：可“停止加载”，同样二次确认；
  - 卸载等待端口关闭和显存释放，通常约 10 秒。
- **反馈**：请求失败（GPU 显存不足、端口被其他进程占用、启动失败等）显示 Host 返回的错误；
  失败后可以重试；完整日志仍写入 `logDir`。
- 关闭面板不会停止加载；胶囊的点会继续显示加载中（黄色闪动），就绪后变蓝，失败变红。

## 模型与上下文信息

模型信息优先来自当前服务的 `/v1/models`（`id`、`root`、`max_model_len`）和 `/metrics`，
并在服务未就绪时从启动状态/配置补齐（模型名、版本、MTP、GPU、端口）。因此：

- 运行中显示实际加载的模型名、版本、KV 总量/已用；
- 加载中显示待加载的目标信息 + 进度（此时没有 KV 数据，显示上下文回退）；
- 未加载时显示所选版本的目标模型/上下文（标题为“待加载模型”）。
- 版本识别：优先用 `/v1/models` 的 `root` 与配置的 `modelVariants[].modelDir` 匹配，
  外部启动的服务也能识别；匹配不到时退回状态文件里的 `variant`。

## 数据与安全

- Host 路由注册在 Connection 的 **`/api` 认证围栏**内，只有已认证的本机页面能调用：
  - `GET /api/qwen4.status`
  - `POST /api/qwen4.load` `{mode:"single",gpu:0|1,model:"uncensored"|"original"}` 或 `{mode:"dual",model:...}`
    （`model` 省略时用 `defaultVariant`）
  - `POST /api/qwen4.unload` `{wait_seconds?: N}`
- 启动前会检查：模型目录可读、目标 GPU 是否存在、空闲显存是否足够
  （`gpuMemory * total + gpuHeadroomMiB`）、端口是否被占用。`load` 接口立即返回，
  页面轮询状态；`unload` 会等待进程退出。
- 停止时只操作监听 8100 或状态文件记录的 **vLLM/Qwen4** 进程；如果 8100 被其他进程占用，
  会报告 `port_in_use`，不会误杀。
- 插件不修改权重、量化、KV cache 或 vLLM 源码；沿用本机现有 Qwen4 栈。
- 状态文件：`/home/hong/.dsh/qwen4-service/state.json`（0600）；日志：
  `/data/qwen4/qwen4-plugin-<mode>[-gpuN]-<时间>.log`。

## 局域网访问

当前 profile 的 `bindHost` 是 `0.0.0.0`：

```text
http://192.168.8.46:8100/v1      # OpenAI 兼容 API（无认证）
http://192.168.8.46:8100/health  # 健康检查
```

- 已添加 UFW 规则 `allow from 192.168.8.0/24 to any port 8100 proto tcp`，但**本机 UFW 当前
  未启用**（`/etc/ufw/ufw.conf` 的 `ENABLED=no`，`ufw status` 为 `inactive`），所以这条规则
  还没生效：实际上**整个局域网都能访问 8100**。为不中断 SSH / DSH Mobile，没有擅自启用 UFW。
  要按网段限制：先确认 SSH 规则（如 `sudo ufw allow 22/tcp`）再 `sudo ufw enable`；或改用
  SSH 隧道/带认证反代。
- vLLM 本身**没有认证**，不要直接对公网/访客网络开放。
- `serve_qwen4.sh` 现在读取 `QWEN_HOST`（默认仍是 `127.0.0.1`；改动前备份在
  `/data/qwen4/serve_qwen4.sh.bak-20261221-bindhost`）；插件把 `bindHost` 传给它。
- 改回仅本机：`bindHost: 127.0.0.1`，删除规则
  `sudo ufw delete allow from 192.168.8.0/24 to any port 8100 proto tcp`，再卸载/重载一次。
- 远端网络/IP 变化后，以 `ip -4 addr` 和 `ufw status` 为准。

## 安装

这个目录本身是一个独立 git 仓库，远端为
[`hongguifeng/qwen4-service`](https://github.com/hongguifeng/qwen4-service)（`main`）。
在 DSH 中通过 `plugin_manager` 安装：

```text
plugin_manager action=install_bundle target=/home/hong/Documents/deepseek-harness/default-workspace/plugin-src/qwen4-service
```

安装/更新后：

1. 若页面没有出现胶囊，**刷新页面**（客户端插件需要重新加载）；
2. 如果 Host 路由返回 404（面板显示离线），重启 `dsh-web`：
   `systemctl --user restart dsh-web`，然后重新打开页面。
3. 服务默认在 `127.0.0.1:8100`；不依赖 `qwen4-local` 模型配置，但 DSH 里使用 Qwen4 的模型项仍指向该端口。

## 配置

`cordis.patch.yml` 的配置：

| 字段 | 默认 | 说明 |
|---|---|---|
| `serveScript` | `/data/qwen4/serve_qwen4.sh` | 启动脚本 |
| `serveShell` | `/bin/bash` | 执行脚本的 shell |
| `modelVariants` | 两个版本 | 可加载的模型列表：`id`、`label`、`modelDir`、`modelName`；默认含 `original` 和 `uncensored` |
| `defaultVariant` | `original` | 默认选中的模型版本（当前 profile 也是 `original`） |
| `bindHost` | `127.0.0.1` | vLLM 监听地址；当前 profile 用 `0.0.0.0` 供局域网访问 |
| `port` | `8100` | 服务端口（127.0.0.1） |
| `context` | `1048576` | `--max-model-len` |
| `specMethod` | `dflash` | 投机解码方式：`dflash`（默认，2026-12-22 起）或 `mtp`（回退到模型自带 MTP 头） |
| `draftModel` | `/mnt/nvme/models/Qwen4-35B-A3B-DFlash2` | DFlash2 草稿目录（`specMethod=dflash` 时启动前检查可读） |
| `dflashTokens` | `7` | 每步草稿 token 数（草稿 block_size=8 = 1 锚 + 7） |
| `dflashBlockSize` | `2304` | `--block-size`；7 草稿时 QSA ring 需整除 12 行，2304 为实测最小值 |
| `languageModelOnly` | `true` | DFlash2 时加 `--language-model-only`（纯文本塔，启动更快） |
| `mtp` | `3` | `specMethod=mtp` 时的 MTP 投机 token 数；0 关闭 |
| `indexShare` | `true` | `QWEN_INDEX_SHARE=1`（仅 MTP 生效） |
| `gpuMemory` | `0.90` | `--gpu-memory-utilization` |
| `seqs` | `4` | `--max-num-seqs`；**`specMethod=dflash` 时强制为 1**（已验证配方） |
| `batchTokens` | `4096` | `--max-num-batched-tokens` |
| `moeBackend` | `auto` | `QWEN_MOE_BACKEND` |
| `pleGpu` | `false` | PLE 表放 GPU（当前实测无收益，默认关） |
| `ssdOffload` | `false` | `QWEN_SSD_OFFLOAD=1` |
| `dualGpus` | `[0, 1]` | 双卡模式用的两张卡 |
| `logDir` | `/data/qwen4` | 日志目录 |
| `stateFile` | `/home/hong/.dsh/qwen4-service/state.json` | 状态文件 |
| `waitSeconds` | `480` | CLI 默认加载等待；UI 走后台轮询 |
| `unloadWaitSeconds` | `60` | 卸载等待上限 |
| `tailLines` | `8` | Host 返回给 CLI/API 的日志尾行数（面板不显示日志） |
| `gpuHeadroomMiB` | `2048` | 启动前额外要求的空闲显存 |

旧配置里的顶层 `modelDir`/`modelName` 仍兼容：没有 `modelVariants` 时会视为一个 id=`default`
的单一版本。完整多版本配置见 `cordis.patch.yml`：

```yaml
defaultVariant: original
bindHost: 0.0.0.0   # 仅本机用 127.0.0.1
modelVariants:
  - id: original
    label: 原版
    modelDir: /data/models/Qwen4-35B-A3B-FP8
    modelName: Qwen4-35B-A3B-FP8
  - id: uncensored
    label: Uncensored 1.8
    modelDir: /data/models/Qwen4-35B-A3B-Uncensored-FP8/fp8
    modelName: Qwen4-35B-A3B-FP8
```

## 手工 CLI

`tools/qwen4ctl.mjs` 复用同一套核心逻辑，使用插件默认配置（不解析 profile 的覆盖项）：

```bash
cd /home/hong/Documents/deepseek-harness/default-workspace/plugin-src/qwen4-service

node tools/qwen4ctl.mjs status
node tools/qwen4ctl.mjs unload
node tools/qwen4ctl.mjs load --mode single --gpu 1 --model uncensored
node tools/qwen4ctl.mjs load --mode dual --model original --bind-host 0.0.0.0
node tools/qwen4ctl.mjs load --mode dual --spec mtp   # 回退 MTP（默认是 dflash）
node tools/qwen4ctl.mjs status --json
```

## 测试

```bash
npm test
```

覆盖：配置边界、模型版本参数、加载/卸载参数、单卡/双卡环境变量映射、启动进度解析、
vLLM KV 指标/日志解析、Host 路由注册与坏请求拒绝、失败状态、客户端 slot 注册。

## 已知限制

- **DFlash2 为默认投机解码**（2026-12-22 起，实测见 170hxunlock `logs/345`）：chat 代码/数学/JSON
  比 MTP 快 20–60%，但**短 raw prose 会慢 10–30%**；需要 MTP 时把 `specMethod` 改回 `mtp`。
- DFlash2 模式强制 `seqs=1`（已验证配方），并发能力低于 MTP 的 `seqs=4`；草稿模型必须存在
  （启动前检查，缺失报 `draft_model_missing`）。Uncensored 版本用同一草稿（训练自 base 模型），
  接受率可能低于原版。
- 进度是日志里程碑估算；不同 vLLM 版本日志措辞变化时可能停在某个阶段，但 `/health` 成功仍会到 100%。
- 卸载会中断生成；面板中没有“等待请求结束”模式。
- 只支持 Linux（依赖 `/proc`、`nvidia-smi`、`ss`/`lsof` 和本机脚本）。
- 单卡选项仍固定 GPU0/GPU1（本机只有两张卡）；KV 总量/已用依赖 `/metrics`，旧版 vLLM
  没有该接口时回退到上下文显示；KV 总显存依赖启动日志里的每卡 KV 显存行，缺失时只显示 token 总量。
- 面板不显示 GPU 显存、模型路径、日志路径/最近日志；这些仍在状态接口/CLI 和磁盘日志里。
- 局域网直接访问时 vLLM 无认证；UFW 当前未启用，实际整个局域网可访问；启用 UFW 前先放行 SSH 等必要规则，不要暴露到公网。
- 没有 agent 工具；如果以后需要，可复用 `lib/qwen4.js` 在 `index.js` 里注册。
- 不负责改 profile 的 `qwen4-local` provider 模型配置，只控制 8100 服务本身。
