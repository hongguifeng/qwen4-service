/**
 * Qwen4 service — Client half.
 *
 * Adds a compact pill to the composer dock (beside the GPU temperature pill).
 * It shows the current Qwen4 state, opens a panel with the loaded model's
 * identity/context, startup progress, single-GPU/dual-TP selection, and
 * load/unload controls. All state and actions live on the Host routes under
 * Connection's authenticated `/api` fence; this file only renders and polls.
 */

window.__ModuleLoader__.load({
  id: '@local/qwen4-service',
  factory(require) {
    const React = require('react');
    const ReactDOM = require('react-dom');
    const h = React.createElement;

    /** Locale namespace owning this bundle's copy. */
    const NS = 'qwen4Service';
    /** Document-relative Host routes (same pattern as the power buttons). */
    const ROUTES = {
      status: 'api/qwen4.status',
      load: 'api/qwen4.load',
      unload: 'api/qwen4.unload',
    };
    /** How often the browser re-reads the Host state while visible. */
    const POLL_MS = 3000;
    /** Request timeouts. Unload may wait up to the configured 60 s. */
    const STATUS_TIMEOUT_MS = 10_000;
    const LOAD_TIMEOUT_MS = 20_000;
    const UNLOAD_TIMEOUT_MS = 120_000;
    /** Opened panel width, capped to the viewport at render time. */
    const PANEL_WIDTH = 344;
    /** Log lines shown while not running. */
    const LOG_TAIL_LINES = 4;

    const en = {
      'pill.label': 'Model',
      'pill.aria': 'Qwen4 model service',
      'panel.title': 'Qwen4 model service',
      'status.loading': 'Reading…',
      'status.running': 'Running',
      'status.starting': 'Loading',
      'status.stopped': 'Not loaded',
      'status.unhealthy': 'Unhealthy',
      'status.failed': 'Startup failed',
      'status.portInUse': 'Port busy',
      'status.offline': 'Plugin offline',
      'section.model': 'Loaded model',
      'section.loading': 'Loading model',
      'section.target': 'Model to load',
      'section.variant': 'Model version',
      'section.mode': 'Load mode',
      'label.model': 'Model',
      'label.variant': 'Version',
      'label.context': 'Context',
      'label.kvTotal': 'KV total',
      'label.kvUsed': 'KV used',
      'label.mode': 'Mode',
      'label.service': 'Service',
      'label.mtp': 'MTP',
      'label.memory': 'VRAM',
      'label.path': 'Model path',
      'label.log': 'Log',
      'unit.tokens': 'tokens',
      'variant.original': 'Original',
      'variant.uncensored': 'Uncensored 1.8',
      'mode.single': 'Single GPU {gpu}',
      'mode.dual': 'Dual TP=2',
      'mode.dualGPUs': 'Dual TP=2 (GPU {gpus})',
      'mode.singleGPUs': 'Single GPU {gpu}',
      'mode.locked': 'Unload the current model before switching its version or mode.',
      'mode.hint': 'Loading takes about 5-6 minutes. You can close this panel; loading continues in the background.',
      'mtp.off': 'off',
      'mtp.label': '{n} draft tokens',
      'progress.label': '{percent}% · {stage}',
      'progress.shards': '{done}/{total} shards',
      'progress.elapsed': '{time} elapsed',
      'progress.waiting': 'Waiting for /health…',
      'progress.note': 'First load takes about 5-6 minutes.',
      'stage.starting': 'Starting process',
      'stage.engine': 'Initializing engine',
      'stage.weights': 'Loading main weights',
      'stage.draft': 'Loading MTP weights',
      'stage.graph': 'Capturing CUDA graphs',
      'stage.warmup': 'Warming Qwen4 kernels',
      'stage.http': 'Starting HTTP server',
      'stage.ready': 'Ready',
      'action.load': 'Load',
      'action.loadSingle': 'Load on GPU {gpu}',
      'action.loadDual': 'Load dual TP=2',
      'action.loading': 'Starting…',
      'action.unload': 'Unload',
      'action.stopLoading': 'Stop loading',
      'action.unloading': 'Unloading…',
      'action.confirmUnload': 'Confirm unload',
      'action.confirmStop': 'Confirm stop',
      'action.cancel': 'Cancel',
      'action.refresh': 'Refresh',
      'action.refreshing': 'Refreshing…',
      'action.close': 'Close',
      'confirm.unload': 'Unloading interrupts active requests. Stop Qwen4?',
      'confirm.stop': 'Stop the current load?',
      'hint.stopped': 'Select a model version and mode, then load.',
      'hint.portInUse': 'Another process holds port 8100; Qwen4 was not started. Free the port first.',
      'hint.starting': 'Loading in progress. You can close this panel; the server keeps loading.',
      'hint.unhealthy': 'Port 8100 is listening but /health is failing. Unload and retry.',
      'hint.failed': 'The last startup failed. See the log tail and retry.',
      'hint.offline': 'Cannot read the plugin state. Refresh the page or check dsh-web.',
      'hint.alreadyUnloaded': 'Qwen4 is already stopped.',
      'log.tail': 'Recent log',
      'footer.updated': 'Updated {time}',
      'footer.offline': 'offline',
      'error.network': 'Could not reach the Harness Host.',
      'error.timeout': 'The request timed out.',
      'error.unknown': 'Request failed.',
      'error.invalid_arguments': 'Invalid arguments.',
      'error.gpu_busy': 'Target GPU does not have enough free memory.',
      'error.startup_failed': 'Startup failed; see the log.',
      'error.unload_timeout': 'Unload timed out.',
      'error.internal_error': 'Internal error.',
    };

    const zh = {
      'pill.label': '模型',
      'pill.aria': 'Qwen4 模型服务',
      'panel.title': 'Qwen4 模型服务',
      'status.loading': '读取中…',
      'status.running': '运行中',
      'status.starting': '加载中',
      'status.stopped': '未加载',
      'status.unhealthy': '异常',
      'status.failed': '启动失败',
      'status.portInUse': '端口占用',
      'status.offline': '插件离线',
      'section.model': '已加载模型',
      'section.loading': '正在加载的模型',
      'section.target': '待加载模型',
      'section.variant': '模型版本',
      'section.mode': '加载模式',
      'label.model': '模型',
      'label.variant': '版本',
      'label.context': '上下文',
      'label.kvTotal': 'KV 总量',
      'label.kvUsed': 'KV 已用',
      'label.mode': '模式',
      'label.service': '服务',
      'label.mtp': 'MTP',
      'label.memory': '显存',
      'label.path': '模型路径',
      'label.log': '日志',
      'unit.tokens': 'tokens',
      'variant.original': '原版',
      'variant.uncensored': 'Uncensored 1.8',
      'mode.single': '单卡 GPU {gpu}',
      'mode.dual': '双卡 TP=2',
      'mode.dualGPUs': '双卡 TP=2（GPU {gpus}）',
      'mode.singleGPUs': '单卡 GPU {gpu}',
      'mode.locked': '当前模型运行中；先卸载再切换模型版本或模式。',
      'mode.hint': '加载约需 5–6 分钟，可关闭本面板；服务会在后台继续加载。',
      'mtp.off': '关闭',
      'mtp.label': '{n} 个投机 token',
      'progress.label': '{percent}% · {stage}',
      'progress.shards': '{done}/{total} 分片',
      'progress.elapsed': '已用 {time}',
      'progress.waiting': '等待 /health…',
      'progress.note': '首次加载约需 5–6 分钟。',
      'stage.starting': '启动进程',
      'stage.engine': '初始化推理引擎',
      'stage.weights': '加载主模型权重',
      'stage.draft': '加载 MTP 权重',
      'stage.graph': '捕获 CUDA Graph',
      'stage.warmup': '预热 Qwen4 内核',
      'stage.http': '启动 HTTP 服务',
      'stage.ready': '就绪',
      'action.load': '加载',
      'action.loadSingle': '加载到 GPU {gpu}',
      'action.loadDual': '加载双卡 TP=2',
      'action.loading': '正在启动…',
      'action.unload': '卸载',
      'action.stopLoading': '停止加载',
      'action.unloading': '正在卸载…',
      'action.confirmUnload': '确认卸载',
      'action.confirmStop': '确认停止',
      'action.cancel': '取消',
      'action.refresh': '刷新',
      'action.refreshing': '刷新中…',
      'action.close': '关闭',
      'confirm.unload': '卸载会中断正在进行的请求，确认停止 Qwen4？',
      'confirm.stop': '停止当前的加载？',
      'hint.stopped': '选择模型版本和模式后加载。',
      'hint.portInUse': '8100 被其他进程占用，Qwen4 没有启动；请先释放端口。',
      'hint.starting': '正在加载，可关闭面板，服务会在后台继续加载。',
      'hint.unhealthy': '8100 在监听但 /health 未通过；可先卸载再重试。',
      'hint.failed': '上次启动失败；查看日志尾部后可重试。',
      'hint.offline': '读不到插件状态；请刷新页面或检查 dsh-web。',
      'hint.alreadyUnloaded': 'Qwen4 已经处于停止状态。',
      'log.tail': '最近日志',
      'footer.updated': '更新于 {time}',
      'footer.offline': '离线',
      'error.network': '无法连接到 Harness Host。',
      'error.timeout': '请求超时。',
      'error.unknown': '请求失败。',
      'error.invalid_arguments': '参数不合法。',
      'error.gpu_busy': '目标 GPU 显存不足。',
      'error.startup_failed': '启动失败，请查看日志。',
      'error.unload_timeout': '卸载超时。',
      'error.internal_error': '内部错误。',
    };

    const CSS = `
.q4-anchor{display:inline-flex;flex:none}
.q4-pill{display:inline-flex;align-items:center;gap:4px;height:22px;padding:1px 6px;border:0;
  background:0 0;border-radius:6px;color:var(--dsw-alias-label-tertiary);font:inherit;
  font-size:var(--dsh-content-font-size-secondary,13px);
  line-height:calc(20px + var(--dsh-content-font-delta-secondary,0px));
  white-space:nowrap;cursor:pointer;flex:none}
.q4-pill:hover{background:var(--dsw-alias-bg-layer-2);color:var(--dsw-alias-label-secondary)}
.q4-pill:focus-visible{outline:2px solid var(--dsw-alias-brand-primary);outline-offset:-2px}
.q4-pill[aria-expanded=true]{background:var(--dsw-alias-bg-layer-2);color:var(--dsw-alias-label-secondary)}
.q4-dot{width:6px;height:6px;border-radius:50%;background:var(--dsw-alias-label-tertiary);flex:none}
.q4-dot.is-ok{background:var(--dsw-alias-brand-primary)}
.q4-dot.is-warn{background:var(--dsw-alias-state-warn-primary)}
.q4-dot.is-danger{background:var(--dsw-alias-state-error-primary)}
.q4-dot.is-pulse{animation:q4-pulse 1.4s ease-in-out infinite}
@keyframes q4-pulse{0%,100%{opacity:1}50%{opacity:.35}}
@media (prefers-reduced-motion:reduce){.q4-dot.is-pulse{animation:none}}
.q4-panel{position:fixed;z-index:1100;box-sizing:border-box;padding:12px;border-radius:12px;
  background:var(--dsw-specific-menu);backdrop-filter:var(--dsw-menu-backdrop-filter);border:0;
  --dsw-elevation-stroke-color:var(--dsw-alias-border-l1);
  box-shadow:var(--dsw-elevation-prominent);
  color:var(--dsw-alias-label-secondary);font-size:12px;line-height:18px;
  display:flex;flex-direction:column;gap:10px;overflow:auto}
.q4-panel:focus{outline:none}
.q4-head{display:flex;align-items:center;justify-content:space-between;gap:8px}
.q4-title{color:var(--dsw-alias-label-primary);font-size:13px;font-weight:600}
.q4-badge{display:inline-flex;align-items:center;gap:4px;flex:none;color:var(--dsw-alias-label-secondary);font-size:11px}
.q4-section{display:flex;flex-direction:column;gap:11px}
.q4-info-title{color:var(--dsw-alias-label-tertiary);font-size:11px;font-weight:500;letter-spacing:.02em;text-transform:uppercase}
.q4-info{display:flex;flex-direction:column;gap:6px;padding:9px 10px;border-radius:var(--dsw-radius-sm);
  background:var(--dsw-alias-bg-layer-1)}
.q4-row{display:flex;align-items:baseline;justify-content:space-between;gap:10px;min-width:0}
.q4-row-label{color:var(--dsw-alias-label-tertiary);flex:none;min-width:50px}
.q4-row-value{color:var(--dsw-alias-label-primary);font-variant-numeric:tabular-nums;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap;text-align:right;min-width:0}
.q4-row-value.is-muted{color:var(--dsw-alias-label-secondary)}
.q4-row-value.is-small{font-size:11px;color:var(--dsw-alias-label-secondary)}
.q4-row-value.is-mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11px}
.q4-row.is-stack{flex-direction:column;align-items:flex-start;gap:2px}
.q4-row.is-stack .q4-row-value{text-align:left;white-space:normal;word-break:break-all;max-width:100%}
.q4-progress{display:flex;flex-direction:column;gap:6px;padding:9px 10px;border-radius:var(--dsw-radius-sm);
  background:var(--dsw-alias-bg-layer-1)}
.q4-progress-head{display:flex;align-items:baseline;justify-content:space-between;gap:8px}
.q4-progress-stage{color:var(--dsw-alias-label-primary);font-weight:500}
.q4-progress-pct{color:var(--dsw-alias-label-secondary);font-variant-numeric:tabular-nums;flex:none}
.q4-bar{height:6px;border-radius:999px;background:var(--dsw-alias-border-l1);overflow:hidden}
.q4-bar-fill{height:100%;border-radius:999px;background:var(--dsw-alias-brand-primary);transition:width 300ms ease}
.q4-progress-meta{display:flex;justify-content:space-between;gap:8px;color:var(--dsw-alias-label-tertiary);font-size:11px}
.q4-progress-note{color:var(--dsw-alias-label-tertiary);font-size:11px}
.q4-modes{display:flex;flex-direction:column;gap:6px}
.q4-mode-row{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px}
.q4-mode-row--2{grid-template-columns:repeat(2,minmax(0,1fr))}
.q4-mode{appearance:none;border:.5px solid var(--dsw-alias-border-l4);height:28px;padding:0 8px;border-radius:6px;
  background:transparent;color:var(--dsw-alias-label-secondary);font:inherit;font-size:11px;cursor:pointer;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.q4-mode[aria-pressed=true]{background:var(--dsw-alias-button-primary-fill);color:var(--dsw-alias-label-primary-foreground);
  border-color:transparent}
.q4-mode:disabled{opacity:.55;cursor:default}
.q4-mode:focus-visible{outline:2px solid var(--dsw-alias-brand-primary);outline-offset:1px}
.q4-note{margin:0;color:var(--dsw-alias-label-tertiary);font-size:11px;line-height:16px}
.q4-note--error{color:var(--dsw-alias-state-error-primary)}
.q4-confirm{padding:8px 9px;border-radius:var(--dsw-radius-sm);background:var(--dsw-alias-interactive-bg-hover-danger);
  color:var(--dsw-alias-label-primary);font-size:11px;line-height:16px}
.q4-actions{display:flex;align-items:center;justify-content:flex-end;gap:8px;margin-top:2px}
.q4-btn{appearance:none;border:0;height:28px;padding:0 10px;border-radius:6px;cursor:pointer;
  background:var(--dsw-alias-bg-layer-2);color:var(--dsw-alias-label-secondary);font:inherit;font-size:11px}
.q4-btn:hover{color:var(--dsw-alias-label-primary)}
.q4-btn:disabled{opacity:.55;cursor:default}
.q4-btn.is-primary{background:var(--dsw-alias-button-primary-fill);color:var(--dsw-alias-label-primary-foreground)}
.q4-btn.is-primary:hover{background:var(--dsw-alias-button-primary-hover)}
.q4-btn.is-danger{color:var(--dsw-alias-state-error-primary);border:.5px solid var(--dsw-alias-state-error-primary);background:transparent}
.q4-btn.is-danger:hover:not(:disabled){background:var(--dsw-alias-interactive-bg-hover-danger)}
.q4-btn:focus-visible{outline:2px solid var(--dsw-alias-brand-primary);outline-offset:1px}
.q4-log{margin:0;padding:7px 8px;border-radius:var(--dsw-radius-sm);background:var(--dsw-alias-bg-layer-1);
  color:var(--dsw-alias-label-secondary);font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  font-size:10px;line-height:15px;white-space:pre-wrap;word-break:break-word;max-height:86px;overflow:auto}
.q4-foot{display:flex;align-items:center;justify-content:space-between;gap:8px;
  border-top:.5px solid var(--dsw-alias-border-l1);padding-top:8px;color:var(--dsw-alias-label-tertiary);font-size:11px}
.q4-link{appearance:none;border:0;background:0 0;color:var(--dsw-alias-brand-primary);cursor:pointer;
  font:inherit;font-size:11px;padding:2px 5px;border-radius:4px}
.q4-link:hover{background:var(--dsw-alias-bg-layer-2)}
.q4-link:disabled{opacity:.55;cursor:default}
.q4-link:focus-visible{outline:2px solid var(--dsw-alias-brand-primary);outline-offset:1px}
.q4-error{color:var(--dsw-alias-state-error-primary)}
@media (max-width:420px){.q4-mode-row{grid-template-columns:1fr 1fr 1fr}}
`;

    /** Load-mode choices; `gpu` only applies to single mode. */
    const MODES = [
      { id: 'single:0', mode: 'single', gpu: 0, labelKey: 'mode.single', gpuLabel: 0 },
      { id: 'single:1', mode: 'single', gpu: 1, labelKey: 'mode.single', gpuLabel: 1 },
      { id: 'dual', mode: 'dual', gpu: null, labelKey: 'mode.dual' },
    ];

    function modeById(id) {
      return MODES.find((entry) => entry.id === id) ?? MODES[2];
    }

    function modeGpus(entry) {
      return entry.mode === 'dual' ? [0, 1] : [entry.gpu ?? 0];
    }

    function formatErrorDetail(error) {
      if (error instanceof Error && error.message !== '') return error.message;
      return String(error);
    }

    /** Format a token count as `1,048,576 (1M)`. */
    function contextText(value) {
      if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) return '—';
      const exact = value.toLocaleString('en-US');
      if (value >= 1048576) {
        const millions = value / 1048576;
        return `${exact} (${Number.isInteger(millions) ? millions : millions.toFixed(1)}M)`;
      }
      if (value >= 1024) {
        return `${exact} (${Math.round(value / 1024)}K)`;
      }
      return `${exact}`;
    }

    /** Short context suffix for the tooltip / accessible name. */
    function shortContext(value) {
      if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) return '';
      if (value >= 1048576) {
        const millions = value / 1048576;
        return `${Number.isInteger(millions) ? millions : millions.toFixed(1)}M`;
      }
      if (value >= 1024) return `${Math.round(value / 1024)}K`;
      return String(value);
    }

    /** Format a duration in seconds. */
    function elapsedText(seconds) {
      if (!Number.isFinite(seconds) || seconds < 0) return '0s';
      const total = Math.round(seconds);
      if (total < 60) return `${total}s`;
      const minutes = Math.floor(total / 60);
      const rest = total % 60;
      return `${minutes}m ${String(rest).padStart(2, '0')}s`;
    }

    /** MiB -> `76.3/80G`. */
    function memoryText(used, total) {
      if (!Number.isFinite(used) || !Number.isFinite(total) || total <= 0) return '—';
      return `${(used / 1024).toFixed(1)}/${Math.round(total / 1024)}G`;
    }

    /** Integer with thousands separators, for KV token counts. */
    function integerText(value) {
      return typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString('en-US') : '—';
    }

    /** Usage percent with useful precision for small values. */
    function percentText(value) {
      if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
      if (value <= 0) return '0.0%';
      if (value < 0.1) return `${value.toFixed(3)}%`;
      if (value < 10) return `${value.toFixed(2)}%`;
      return `${value.toFixed(1)}%`;
    }

    /**
     * One action request against the authenticated Host routes.
     * Returns the parsed payload even for `ok:false`; network/HTTP failures throw.
     */
    async function requestJson(url, options, timeoutMs) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      try {
        const response = await fetch(url, {
          ...options,
          credentials: 'same-origin',
          cache: 'no-store',
          headers: {
            accept: 'application/json',
            ...(options?.body !== undefined ? { 'content-type': 'application/json' } : {}),
          },
          signal: controller.signal,
        });
        const payload = await response.json().catch(() => null);
        if (payload === null || typeof payload !== 'object') throw new Error(`HTTP ${response.status}`);
        return { httpOk: response.ok, status: response.status, payload };
      } finally {
        clearTimeout(timer);
      }
    }

    /** Turn a request/transport failure into a short localized message. */
    function requestErrorText(error, translate) {
      if (error instanceof DOMException && error.name === 'AbortError') return translate('error.timeout');
      if (error instanceof TypeError) return translate('error.network');
      return error instanceof Error && error.message !== '' ? error.message : translate('error.network');
    }

    /**
     * The composer-dock pill and its opened portal panel.
     * @param props - slot props; `t` is bound to this bundle's namespace.
     */
    function Qwen4Pill({ t }) {
      const translate = React.useCallback((key) => (typeof t === 'function' ? t(key) : key), [t]);
      const format = React.useCallback(
        (key, values) => Object.entries(values).reduce(
          (text, [name, value]) => text.split(`{${name}}`).join(String(value)),
          translate(key),
        ),
        [translate],
      );
      const variantLabelFor = React.useCallback((entry) => {
        if (!entry) return '—';
        const key = `variant.${entry.id}`;
        const localized = translate(key);
        return localized === key ? (entry.label ?? entry.id) : localized;
      }, [translate]);

      const [view, setView] = React.useState({ phase: 'loading', data: null, error: null, updatedAt: 0 });
      const [open, setOpen] = React.useState(false);
      const [position, setPosition] = React.useState(undefined);
      const [selection, setSelection] = React.useState('dual');
      const [modelSelection, setModelSelection] = React.useState('uncensored');
      const [busy, setBusy] = React.useState(null);
      const [notice, setNotice] = React.useState(null);
      const [confirming, setConfirming] = React.useState(null);
      const selectionTouched = React.useRef(false);
      const modelTouched = React.useRef(false);
      const anchorRef = React.useRef(null);
      const pillRef = React.useRef(null);
      const panelRef = React.useRef(null);
      const alive = React.useRef(true);
      const offline = view.phase === 'unreachable' || view.error !== null;

      React.useEffect(() => {
        alive.current = true;
        return () => { alive.current = false; };
      }, []);

      const refresh = React.useCallback(async (manual = false) => {
        if (manual) setBusy((current) => current ?? 'refresh');
        try {
          const reply = await requestJson(ROUTES.status, { method: 'GET' }, STATUS_TIMEOUT_MS);
          const data = reply.payload;
          if (!reply.httpOk || data.ok !== true || data.service === null || typeof data.service !== 'object') {
            throw new Error(data.message ?? `HTTP ${reply.status}`);
          }
          if (!alive.current) return;
          setView({ phase: 'ready', data, error: null, updatedAt: Date.now() });
        } catch (error) {
          if (!alive.current) return;
          setView((current) => ({
            ...current,
            phase: current.data ? 'ready' : 'unreachable',
            error: requestErrorText(error, translate),
          }));
        } finally {
          if (manual) setBusy(null);
        }
      }, [translate]);

      React.useEffect(() => {
        void refresh(false);
        const timer = setInterval(() => {
          if (!document.hidden) void refresh(false);
        }, POLL_MS);
        const onVisible = () => {
          if (!document.hidden) void refresh(false);
        };
        document.addEventListener('visibilitychange', onVisible);
        return () => {
          clearInterval(timer);
          document.removeEventListener('visibilitychange', onVisible);
        };
      }, [refresh]);

      const service = view.data?.service ?? null;
      const configured = view.data?.configured ?? null;
      const serviceStatus = service?.status ?? null;
      const active = serviceStatus === 'running' || serviceStatus === 'starting' || serviceStatus === 'unhealthy';
      const selectedOption = modeById(selection);
      const selectedGpus = modeGpus(selectedOption);
      const configuredVariants = Array.isArray(configured?.variants)
        ? configured.variants.filter((entry) => entry !== null && typeof entry === 'object' && typeof entry.id === 'string')
        : [];
      const variantKey = configuredVariants.map((entry) => entry.id).join(',');
      const defaultVariantId = configured?.defaultVariant
        ?? configured?.variant
        ?? configuredVariants[0]?.id
        ?? 'uncensored';
      const selectedVariant = configuredVariants.find((entry) => entry.id === modelSelection)
        ?? configuredVariants.find((entry) => entry.id === defaultVariantId)
        ?? configuredVariants[0]
        ?? { id: 'uncensored', label: 'Uncensored 1.8', modelDir: '', modelName: configured?.model ?? '—' };
      const activeVariant = service?.variant
        ? (configuredVariants.find((entry) => entry.id === service.variant)
          ?? { id: service.variant, label: service.variantLabel ?? service.variant,
            modelDir: service.modelPath ?? '', modelName: service.model ?? '—' })
        : null;
      const displayVariant = active ? activeVariant : selectedVariant;
      const displayVariantLabel = variantLabelFor(displayVariant);

      // Keep the selected mode in sync with a running service unless the user
      // already touched the selector; after unload the last choice is retained.
      React.useEffect(() => {
        if (selectionTouched.current || !service) return;
        if (service.mode === 'dual') setSelection('dual');
        else if (service.mode === 'single' && Number.isInteger(service.gpus?.[0])) {
          setSelection(`single:${service.gpus[0]}`);
        }
      }, [service?.mode, service?.gpus?.[0], service?.status]);

      // Reflect whatever variant the live service reports (or the last state
      // variant when stopped). A stopped manual choice is kept until a new
      // variant becomes active.
      React.useEffect(() => {
        if (service?.variant && configuredVariants.some((entry) => entry.id === service.variant)) {
          setModelSelection(service.variant);
          return;
        }
        if (view.phase === 'ready' && !modelTouched.current) {
          setModelSelection(defaultVariantId);
        }
      }, [service?.variant, view.phase, defaultVariantId, variantKey]);

      // Place the panel above the pill, clamped to the viewport.
      React.useLayoutEffect(() => {
        if (!open) return undefined;
        const place = () => {
          const anchor = anchorRef.current;
          if (anchor === null) return;
          const rect = anchor.getBoundingClientRect();
          const width = Math.min(PANEL_WIDTH, window.innerWidth - 24);
          const left = Math.max(12, Math.min(rect.left + rect.width / 2 - width / 2, window.innerWidth - width - 12));
          setPosition({
            left,
            width,
            bottom: Math.max(12, window.innerHeight - rect.top + 8),
            maxHeight: Math.max(150, rect.top - 20),
          });
        };
        place();
        window.addEventListener('resize', place);
        window.addEventListener('scroll', place, true);
        return () => {
          window.removeEventListener('resize', place);
          window.removeEventListener('scroll', place, true);
        };
      }, [open]);

      /** Close the panel; only explicit Escape/toggle restores focus to the pill. */
      function closePanel(restoreFocus) {
        setOpen(false);
        setConfirming(null);
        if (restoreFocus) {
          requestAnimationFrame(() => pillRef.current?.focus());
        }
      }

      // Focus the panel container when opened (not the destructive Unload
      // button), and keep focus inside when the focused button unmounts.
      React.useEffect(() => {
        if (!open) return;
        const panel = panelRef.current;
        if (panel !== null) panel.focus();
      }, [open]);

      React.useEffect(() => {
        if (!open) return;
        const panel = panelRef.current;
        if (panel === null) return;
        if (!panel.contains(document.activeElement)) {
          const first = panel.querySelector('button:not([disabled]), [href]');
          (first ?? panel).focus();
        }
      }, [open, confirming, busy, serviceStatus]);

      // A confirmation chosen while loading/stopped must not linger after the
      // state changes underneath it (e.g. "Stop loading?" after it is ready).
      React.useEffect(() => {
        if (confirming === null) return;
        if (offline) setConfirming(null);
        else if (confirming === 'stop' && serviceStatus !== 'starting') setConfirming(null);
        else if (confirming === 'unload' && serviceStatus !== 'running' && serviceStatus !== 'unhealthy') {
          setConfirming(null);
        }
      }, [confirming, serviceStatus, offline]);

      // Clear stale notices when an external/status transition changes state.
      const previousStatus = React.useRef(null);
      React.useEffect(() => {
        if (previousStatus.current !== null && previousStatus.current !== serviceStatus) {
          setNotice(null);
        }
        previousStatus.current = serviceStatus;
      }, [serviceStatus]);

      React.useEffect(() => {
        if (!open) {
          setPosition(undefined);
          setConfirming(null);
          return undefined;
        }
        const onPointerDown = (event) => {
          const target = event.target;
          if (panelRef.current?.contains(target) || anchorRef.current?.contains(target)) return;
          closePanel(false);
        };
        const onKeyDown = (event) => {
          if (event.key === 'Escape') closePanel(true);
        };
        document.addEventListener('pointerdown', onPointerDown, true);
        document.addEventListener('keydown', onKeyDown);
        return () => {
          document.removeEventListener('pointerdown', onPointerDown, true);
          document.removeEventListener('keydown', onKeyDown);
        };
      }, [open]);

      const selectMode = (entry) => {
        if (active || busy !== null) return;
        selectionTouched.current = true;
        setSelection(entry.id);
        setNotice(null);
        setConfirming(null);
      };

      const selectVariant = (entry) => {
        if (active || busy !== null) return;
        modelTouched.current = true;
        setModelSelection(entry.id);
        setNotice(null);
        setConfirming(null);
      };

      const load = async () => {
        if (busy !== null || active) return;
        setBusy('load');
        setNotice(null);
        setConfirming(null);
        try {
          const body = selectedOption.mode === 'dual'
            ? { mode: 'dual' }
            : { mode: 'single', gpu: selectedOption.gpu };
          if (configuredVariants.some((entry) => entry.id === selectedVariant.id)) {
            body.model = selectedVariant.id;
          }
          const reply = await requestJson(ROUTES.load, {
            method: 'POST',
            body: JSON.stringify(body),
          }, LOAD_TIMEOUT_MS);
          const result = reply.payload;
          if (result.ok !== true) {
            setNotice({ kind: 'error', text: result.message ?? translate('error.unknown') });
          } else if (result.code === 'already_running') {
            setNotice({ kind: 'info', text: result.message ?? translate('error.unknown') });
          }
          await refresh(false);
        } catch (error) {
          setNotice({ kind: 'error', text: requestErrorText(error, translate) });
        } finally {
          setBusy(null);
        }
      };

      const unload = async () => {
        if (busy !== null) return;
        setBusy('unload');
        setNotice(null);
        setConfirming(null);
        try {
          const reply = await requestJson(ROUTES.unload, {
            method: 'POST',
            body: JSON.stringify({}),
          }, UNLOAD_TIMEOUT_MS);
          const result = reply.payload;
          if (result.ok !== true) {
            setNotice({ kind: 'error', text: result.message ?? translate('error.unknown') });
          } else if (typeof result.message === 'string' && result.message !== '') {
            setNotice({ kind: 'info', text: result.message });
          }
          await refresh(false);
        } catch (error) {
          setNotice({ kind: 'error', text: requestErrorText(error, translate) });
        } finally {
          setBusy(null);
        }
      };

      const statusKey = view.phase === 'loading'
        ? 'loading'
        : offline
          ? 'offline'
          : (serviceStatus === 'port_in_use' ? 'portInUse' : (serviceStatus ?? 'stopped'));
      const badgeClass = statusKey === 'running'
        ? 'is-ok'
        : statusKey === 'starting'
          ? 'is-warn'
          : (statusKey === 'stopped' || statusKey === 'loading')
            ? ''
            : 'is-danger';
      const badgeLabel = translate(`status.${statusKey === 'portInUse' ? 'portInUse' : statusKey}`);

      const progress = service?.progress ?? null;
      const progressPercent = serviceStatus === 'running'
        ? 100
        : Math.max(0, Math.min(100, Math.round(Number(progress?.percent) || 3)));
      const stageKey = `stage.${progress?.stage ?? 'starting'}`;
      const stageLabel = translate(stageKey);
      const shardLabel = progress?.stage === 'weights' || progress?.stage === 'draft'
        ? (Number.isFinite(progress.shardsDone) && Number.isFinite(progress.shardsTotal)
          ? format('progress.shards', { done: progress.shardsDone, total: progress.shardsTotal })
          : '')
        : '';
      const elapsed = service?.startedAt
        ? elapsedText((Date.now() - Date.parse(service.startedAt)) / 1000)
        : '';
      const showProgress = serviceStatus === 'starting';

      const infoTitle = serviceStatus === 'starting'
        ? translate('section.loading')
        : active ? translate('section.model') : translate('section.target');
      const placeholder = view.phase === 'loading'
        ? translate('status.loading')
        : offline ? translate('hint.offline') : translate('hint.stopped');
      const modelName = active
        ? (service?.model ?? displayVariant.modelName ?? configured?.model ?? '—')
        : (displayVariant.modelName ?? configured?.model ?? '—');
      const modelPath = active
        ? (service?.modelPath ?? displayVariant.modelDir ?? configured?.modelPath ?? '—')
        : (displayVariant.modelDir ?? configured?.modelPath ?? '—');
      const contextValue = active
        ? (service?.context ?? configured?.context ?? null)
        : (configured?.context ?? service?.context ?? null);
      const mtpValue = active
        ? (service?.mtp ?? configured?.mtp ?? null)
        : (configured?.mtp ?? service?.mtp ?? null);
      const infoMode = active
        ? (service?.mode === 'dual'
          ? format('mode.dualGPUs', { gpus: (service.gpus ?? [0, 1]).join(',') })
          : service?.mode === 'single'
            ? format('mode.singleGPUs', { gpu: service.gpus?.[0] ?? '?' })
            : '—')
        : format(selectedOption.labelKey, { gpu: selectedOption.gpu ?? '' });
      const infoGpus = active && service?.gpus?.length ? service.gpus : selectedGpus;
      const memoryRows = (view.data?.gpus ?? []).filter((gpu) => infoGpus.includes(gpu.index));
      const memoryValue = memoryRows.length > 0
        ? memoryRows.map((gpu) => `GPU${gpu.index} ${memoryText(gpu.usedMiB, gpu.totalMiB)}`).join(' · ')
        : '—';
      const serviceValue = service?.port
        ? `127.0.0.1:${service.port}${service.pid ? ` · PID ${service.pid}` : ''}`
        : configured?.port
          ? `127.0.0.1:${configured.port}${active ? '' : ` · ${translate('status.stopped')}`}`
          : '—';
      const logPath = service?.logPath ?? null;

      const kvCache = service?.kvCache ?? null;
      const showKv = serviceStatus === 'running' && kvCache !== null
        && (kvCache.totalTokens != null || kvCache.usagePercent != null || kvCache.totalGiB != null);
      const kvTotalParts = [];
      const kvUsedParts = [];
      if (showKv) {
        if (kvCache.totalTokens != null) kvTotalParts.push(`${integerText(kvCache.totalTokens)} tokens`);
        if (kvCache.totalGiB != null) kvTotalParts.push(`${kvCache.totalGiB.toFixed(2)} GiB`);
        if (kvCache.usagePercent != null) kvUsedParts.push(percentText(kvCache.usagePercent));
        if (kvCache.usedTokens != null) kvUsedParts.push(`${integerText(kvCache.usedTokens)} tokens`);
        if (kvCache.usedGiB != null) kvUsedParts.push(`${kvCache.usedGiB.toFixed(2)} GiB`);
      }
      const kvTotalValue = kvTotalParts.join(' · ') || '—';
      const kvUsedValue = kvUsedParts.join(' · ') || '—';
      const kvTotalTitle = showKv
        ? [
            kvCache.maxConcurrency != null && contextValue ? `${kvCache.maxConcurrency.toFixed(2)}× ${shortContext(contextValue)}` : '',
            kvCache.perGpuGiB != null && Number.isInteger(service?.tp)
              ? `${kvCache.perGpuGiB.toFixed(2)} GiB/GPU × ${service.tp}` : '',
          ].filter((part) => part !== '').join(' · ')
        : '';
      const kvUsedTitle = showKv && kvCache.usedGiB != null ? `${kvCache.usedGiB.toFixed(2)} GiB` : '';

      const showModelInfo = view.phase === 'ready';
      const logTail = Array.isArray(view.data?.logTail) ? view.data.logTail.slice(-LOG_TAIL_LINES) : [];
      const showLog = logTail.length > 0 && serviceStatus !== 'running' && view.phase === 'ready';

      const pillLabel = translate('pill.label');
      const pillDot = view.phase === 'loading'
        ? 'is-warn is-pulse'
        : offline
          ? 'is-danger'
          : serviceStatus === 'running'
            ? 'is-ok'
            : serviceStatus === 'starting'
              ? 'is-warn is-pulse'
              : (serviceStatus === 'stopped' || serviceStatus === null)
                ? ''
                : 'is-danger';
      const contextShort = serviceStatus === 'running' && contextValue
        ? shortContext(contextValue)
        : '';
      const kvPill = showKv && kvCache.usagePercent != null
        ? `KV ${percentText(kvCache.usagePercent)}${kvCache.usedTokens != null && kvCache.totalTokens != null
          ? ` · ${integerText(kvCache.usedTokens)} / ${integerText(kvCache.totalTokens)} tokens` : ''}`
        : '';
      const pillTitle = [
        translate('pill.aria'),
        service ? `${displayVariantLabel} · ${badgeLabel}${service.mode ? ` · ${infoMode}` : ''}` : badgeLabel,
        showKv ? kvPill : (contextShort ? `${translate('label.context')} ${contextShort}` : ''),
        service?.baseUrl ?? '',
        view.error ?? '',
      ].filter((line) => line !== '').join('\n');

      const canLoad = view.phase === 'ready' && !offline && (serviceStatus === 'stopped' || serviceStatus === 'failed'
        || serviceStatus === null) && busy === null;
      const canStop = view.phase === 'ready' && !offline && (serviceStatus === 'running' || serviceStatus === 'starting'
        || serviceStatus === 'unhealthy') && busy === null;
      const showLoad = canLoad || busy === 'load';
      const showStop = canStop || busy === 'unload';
      const loadLabel = busy === 'load'
        ? translate('action.loading')
        : selectedOption.mode === 'dual'
          ? translate('action.loadDual')
          : format('action.loadSingle', { gpu: selectedOption.gpu });
      const stopLabel = busy === 'unload'
        ? translate('action.unloading')
        : serviceStatus === 'starting'
          ? translate('action.stopLoading')
          : translate('action.unload');

      const hint = offline || view.phase === 'loading'
        ? ''
        : serviceStatus === 'port_in_use'
        ? translate('hint.portInUse')
        : serviceStatus === 'starting'
          ? translate('hint.starting')
          : serviceStatus === 'unhealthy'
            ? translate('hint.unhealthy')
            : serviceStatus === 'failed'
              ? translate('hint.failed')
              : view.phase === 'unreachable'
                ? translate('hint.offline')
                : serviceStatus === 'running'
                  ? ''
                  : translate('hint.stopped');

      const onPanelKeyDown = (event) => {
        if (event.key === 'Escape') {
          event.preventDefault();
          event.stopPropagation();
          closePanel(true);
          return;
        }
        if (event.key !== 'Tab') return;
        const root = panelRef.current;
        if (root === null) return;
        const focusable = [...root.querySelectorAll('button:not([disabled]), [href]')];
        if (focusable.length === 0) {
          event.preventDefault();
          root.focus();
          return;
        }
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (event.shiftKey && (document.activeElement === first || document.activeElement === root)) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      };

      let overlay = null;
      if (open) {
        const rows = [];
        if (showModelInfo) {
          rows.push(
            h('div', { className: 'q4-row', key: 'model' },
              h('span', { className: 'q4-row-label' }, translate('label.model')),
              h('span', { className: 'q4-row-value', title: modelName }, modelName)),
          );
          if (displayVariantLabel !== '—') {
            rows.push(h('div', { className: 'q4-row', key: 'variant' },
              h('span', { className: 'q4-row-label' }, translate('label.variant')),
              h('span', { className: 'q4-row-value' }, displayVariantLabel)));
          }
          if (showKv) {
            rows.push(
              h('div', { className: 'q4-row', key: 'kv-total' },
                h('span', { className: 'q4-row-label' }, translate('label.kvTotal')),
                h('span', { className: 'q4-row-value', title: kvTotalTitle === '' ? undefined : kvTotalTitle }, kvTotalValue)),
              h('div', { className: 'q4-row', key: 'kv-used' },
                h('span', { className: 'q4-row-label' }, translate('label.kvUsed')),
                h('span', { className: 'q4-row-value', title: kvUsedTitle === '' ? undefined : kvUsedTitle }, kvUsedValue)),
            );
          } else {
            rows.push(h('div', { className: 'q4-row', key: 'context' },
              h('span', { className: 'q4-row-label' }, translate('label.context')),
              h('span', { className: 'q4-row-value', title: contextValue ?? '' }, contextText(contextValue))));
          }
          rows.push(
            h('div', { className: 'q4-row', key: 'mode' },
              h('span', { className: 'q4-row-label' }, translate('label.mode')),
              h('span', { className: 'q4-row-value' }, infoMode)),
            h('div', { className: 'q4-row', key: 'service' },
              h('span', { className: 'q4-row-label' }, translate('label.service')),
              h('span', { className: 'q4-row-value', title: service?.baseUrl ?? '' }, serviceValue)),
            h('div', { className: 'q4-row', key: 'mtp' },
              h('span', { className: 'q4-row-label' }, translate('label.mtp')),
              h('span', { className: 'q4-row-value' },
                typeof mtpValue === 'number'
                  ? (mtpValue > 0 ? format('mtp.label', { n: mtpValue }) : translate('mtp.off'))
                  : '—')),
            h('div', { className: 'q4-row', key: 'memory' },
              h('span', { className: 'q4-row-label' }, translate('label.memory')),
              h('span', { className: 'q4-row-value' }, memoryValue)),
            h('div', { className: 'q4-row is-stack', key: 'path' },
              h('span', { className: 'q4-row-label' }, translate('label.path')),
              h('span', { className: 'q4-row-value is-small is-mono', title: modelPath }, modelPath)),
          );
          if (logPath !== null) {
            rows.push(h('div', { className: 'q4-row is-stack', key: 'log' },
              h('span', { className: 'q4-row-label' }, translate('label.log')),
              h('span', { className: 'q4-row-value is-small is-mono', title: logPath }, logPath)));
          }
        }

        const progressBlock = showProgress
          ? h('div', { className: 'q4-progress', role: 'status', 'aria-live': 'polite' },
              h('div', { className: 'q4-progress-head' },
                h('span', { className: 'q4-progress-stage' },
                  `${stageLabel}${shardLabel === '' ? '' : ` · ${shardLabel}`}`),
                h('span', { className: 'q4-progress-pct' }, `${progressPercent}%`)),
              h('div', { className: 'q4-bar', role: 'progressbar', 'aria-valuemin': 0,
                'aria-valuemax': 100, 'aria-valuenow': progressPercent },
                h('div', { className: 'q4-bar-fill', style: { width: `${progressPercent}%` } })),
              h('div', { className: 'q4-progress-meta' },
                h('span', null, elapsed === '' ? translate('progress.waiting') : format('progress.elapsed', { time: elapsed })),
                h('span', null, translate('progress.note'))))
          : null;

        const variantRow = configuredVariants.length > 1
          ? h('div', { className: 'q4-modes' },
              h('div', { className: 'q4-mode-row q4-mode-row--2', role: 'group', 'aria-label': translate('section.variant') },
                configuredVariants.map((entry) => h('button', {
                  key: entry.id,
                  type: 'button',
                  className: 'q4-mode',
                  'aria-pressed': modelSelection === entry.id,
                  disabled: active || busy !== null,
                  onClick: () => selectVariant(entry),
                }, variantLabelFor(entry)))))
          : null;

        const modeRow = h('div', { className: 'q4-modes' },
          h('div', { className: 'q4-mode-row', role: 'group', 'aria-label': translate('section.mode') },
            MODES.map((entry) => h('button', {
              key: entry.id,
              type: 'button',
              className: 'q4-mode',
              'aria-pressed': selection === entry.id,
              disabled: active || busy !== null,
              onClick: () => selectMode(entry),
            }, format(entry.labelKey, { gpu: entry.gpuLabel ?? '' })))),
          h('p', { className: 'q4-note' }, translate(active ? 'mode.locked' : 'mode.hint')));

        const actionArea = confirming !== null
          ? h('div', { className: 'q4-confirm' },
              h('p', { className: 'q4-note' }, translate(confirming === 'stop' ? 'confirm.stop' : 'confirm.unload')),
              h('div', { className: 'q4-actions' },
                h('button', {
                  type: 'button',
                  className: 'q4-btn',
                  disabled: busy !== null,
                  onClick: () => setConfirming(null),
                }, translate('action.cancel')),
                h('button', {
                  type: 'button',
                  className: 'q4-btn is-danger',
                  disabled: busy !== null,
                  onClick: () => { void unload(); },
                }, confirming === 'stop' ? translate('action.confirmStop') : translate('action.confirmUnload'))))
          : h('div', { className: 'q4-actions' },
              showStop
                ? h('button', {
                    type: 'button',
                    className: 'q4-btn is-danger',
                    disabled: busy !== null,
                    onClick: () => setConfirming(serviceStatus === 'starting' ? 'stop' : 'unload'),
                  }, stopLabel)
                : null,
              showLoad
                ? h('button', {
                    type: 'button',
                    className: 'q4-btn is-primary',
                    disabled: busy !== null,
                    onClick: () => { void load(); },
                  }, loadLabel)
                : null);

        const shownNotice = notice ?? (view.error ? { kind: 'error', text: view.error } : null);
        const noticeBlock = shownNotice === null
          ? null
          : h('p', {
              className: `q4-note${shownNotice.kind === 'error' ? ' q4-note--error' : ''}`,
              role: shownNotice.kind === 'error' ? 'alert' : 'status',
            }, shownNotice.text);

        const logBlock = showLog
          ? h('div', { className: 'q4-section' },
              h('span', { className: 'q4-info-title' }, translate('log.tail')),
              h('pre', { className: 'q4-log' }, logTail.join('\n')))
          : null;

        const hintBlock = hint === ''
          ? null
          : h('p', { className: 'q4-note' }, hint);

        const canRefresh = busy === null;
        const footer = h('div', { className: 'q4-foot' },
          h('span', null, view.phase === 'unreachable'
            ? translate('footer.offline')
            : format('footer.updated', {
                time: view.updatedAt ? new Date(view.updatedAt).toLocaleTimeString() : '—',
              })),
          h('button', {
            type: 'button',
            className: 'q4-link',
            disabled: !canRefresh,
            onClick: () => { void refresh(true); },
          }, translate(busy === 'refresh' ? 'action.refreshing' : 'action.refresh')));

        overlay = ReactDOM.createPortal(h('div', {
          ref: panelRef,
          className: 'q4-panel',
          role: 'dialog',
          'aria-modal': 'true',
          'aria-labelledby': 'q4-panel-title',
          tabIndex: -1,
          onKeyDown: onPanelKeyDown,
          style: position === undefined
            ? { visibility: 'hidden', left: 0, bottom: 0, width: PANEL_WIDTH }
            : position,
        },
        h('div', { className: 'q4-head' },
          h('span', { className: 'q4-title', id: 'q4-panel-title' }, translate('panel.title')),
          h('span', { className: 'q4-badge' },
            h('span', { className: `q4-dot ${badgeClass}` }),
            badgeLabel)),
        h('div', { className: 'q4-section' },
          h('span', { className: 'q4-info-title' }, infoTitle),
          rows.length > 0 ? h('div', { className: 'q4-info' }, rows) : h('p', { className: 'q4-note' }, placeholder)),
        progressBlock,
        variantRow === null ? null : h('div', { className: 'q4-section' },
          h('span', { className: 'q4-info-title' }, translate('section.variant')),
          variantRow),
        h('div', { className: 'q4-section' },
          h('span', { className: 'q4-info-title' }, translate('section.mode')),
          modeRow),
        hintBlock,
        noticeBlock,
        actionArea,
        logBlock,
        footer), document.body);
      }

      return h(React.Fragment, null,
        h('style', null, CSS),
        h('span', { className: 'q4-anchor', ref: anchorRef },
          h('button', {
            ref: pillRef,
            type: 'button',
            className: 'q4-pill',
            title: pillTitle,
            'aria-label': `${translate('pill.aria')}: ${badgeLabel}${service?.mode ? `, ${infoMode}` : ''}${service?.variant ? `, ${displayVariantLabel}` : ''}${showKv && kvCache.usagePercent != null ? `, KV ${percentText(kvCache.usagePercent)}` : (contextShort === '' ? '' : `, ${translate('label.context')} ${contextShort}`)}`,
            'aria-expanded': open,
            'aria-haspopup': 'dialog',
            onClick: () => { if (open) closePanel(false); else setOpen(true); },
          },
          h('span', { className: `q4-dot ${pillDot}` }),
          h('span', null, pillLabel)),
          overlay));
    }

    return {
      inject: ['slots', 'locale'],
      /**
       * Register dictionaries and the composer-dock occupant.
       * @param ctx - Client root context.
       */
      apply(ctx) {
        ctx.effect(() => ctx.locale.register(NS, { en, zh }), 'qwen4-service: dictionaries');
        ctx.slots.inject('conversation.composer.dock', () =>
          ctx.slots.register(
            { name: 'conversation.composer.dock', id: 'qwen4-service', order: 2, locale: NS },
            Qwen4Pill,
          ));
      },
    };
  },
});
