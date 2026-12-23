const page = document.getElementById('page-assistive');
if (page) {
  const $ = id => document.getElementById(id);
  const modeSelect = $('assistive-launch-mode');
  const startBtn = $('assistive-start');
  const stopBtn = $('assistive-stop');
  const rvizFrame = $('assistive-rviz-frame');
  const rvizPlaceholder = $('assistive-rviz-placeholder');
  const rvizMessage = $('assistive-rviz-message');
  const rvizDetail = $('assistive-rviz-detail');
  const rvizSurface = $('assistive-rviz-surface');
  const rvizReconnect = $('assistive-rviz-reconnect');
  const rvizFullscreen = $('assistive-rviz-fullscreen');
  const rvizBadge = $('assistive-rviz-badge');
  const statStatus = $('assistive-stat-status');
  const statTarget = $('assistive-stat-target');
  const statPhase = $('assistive-stat-phase');
  const statLlm = $('assistive-stat-llm');
  const llmForm = $('assistive-llm-form');
  const llmInput = $('assistive-llm-input');
  const llmSend = $('assistive-llm-send');
  const llmCancel = $('assistive-llm-cancel');
  const llmFeedback = $('assistive-llm-feedback');
  const actionFeedback = $('assistive-action-feedback');
  const logBox = $('assistive-logs');
  const actionButtons = Array.from(page.querySelectorAll('[data-assistive-action]'));
  const promptChips = Array.from(page.querySelectorAll('[data-assistive-prompt]'));

  let state = null;
  let rvizKey = '';
  let rvizConnected = false;
  let busyRequest = false;
  let pollTimer = null;

  const STATUS_TEXT = {
    stopped: '未启动',
    starting: '启动中…',
    running: '运行中',
    stopping: '停止中…',
    error: '启动异常',
  };

  function setPlaceholder(title, detail, spinning = false) {
    rvizPlaceholder.hidden = false;
    rvizMessage.textContent = title;
    rvizDetail.textContent = detail;
    const ring = rvizPlaceholder.querySelector('.loading-ring');
    if (ring) ring.hidden = !spinning;
  }

  async function api(path = '', options = {}) {
    const response = await fetch('/api/assistive' + path, {
      cache: 'no-store',
      signal: AbortSignal.timeout(12000),
      ...options,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.message || '辅助抓杯服务请求失败。');
    return data;
  }

  function post(path, payload) {
    return api(path, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });
  }

  function formatTarget(s) {
    if (!s || s.status === 'stopped') return '待启动';
    const modeState = s.mode_state || {};
    const target = modeState.target || s.target || 'sim';
    const vision = modeState.vision_mode || s.vision_mode || 'dual';
    if (modeState.switching) return '模式切换中…';
    if (target === 'real') return vision === 'overhead' ? '真机 · 纯顶视' : '真机 · 双相机';
    return '纯仿真 · MuJoCo';
  }

  function formatPhase(s) {
    if (!s || s.status !== 'running') return '—';
    const cup = s.cup_status;
    if (!cup) return s.bridge_ready ? '等待场景就绪…' : '连接 ROS 2 中…';
    const phase = cup.phase || cup.state || cup.raw || 'idle';
    if (cup.safety_latched) return `${phase}（安全锁止）`;
    return String(phase);
  }

  function formatLlm(s) {
    if (!s || s.status !== 'running') return '未运行';
    const llm = s.llm_state;
    if (!llm) return '等待 Ollama 节点…';
    const st = llm.status || llm.state || 'idle';
    const model = llm.model ? ` · ${llm.model}` : '';
    return `${st}${model}`;
  }

  function render() {
    if (!state) return;
    const status = state.status || 'stopped';
    const running = status === 'running';
    const active = status === 'starting' || status === 'running' || status === 'stopping';
    const ready = running && state.bridge_ready;

    statStatus.textContent = STATUS_TEXT[status] || status;
    statTarget.textContent = formatTarget(state);
    statPhase.textContent = formatPhase(state);
    statLlm.textContent = formatLlm(state);

    modeSelect.disabled = active || busyRequest;
    startBtn.disabled = active || busyRequest || !state.available;
    stopBtn.disabled = !active || status === 'stopping' || busyRequest;

    const llmBusy = ['planning', 'executing', 'confirming'].includes(state.llm_state?.status);
    llmInput.disabled = !ready || busyRequest;
    llmSend.disabled = !ready || busyRequest;
    llmCancel.disabled = !ready || busyRequest;
    llmCancel.hidden = !llmBusy;
    promptChips.forEach(chip => { chip.disabled = !ready || busyRequest; });
    actionButtons.forEach(btn => { btn.disabled = !ready || busyRequest; });

    if (!state.available) {
      rvizBadge.textContent = '未就绪';
      setPlaceholder('未检测到辅助抓杯项目或显示依赖', state.project_ready ? '请先运行 web/setup_rviz.py 安装网页 RViz 依赖。' : '未找到已构建的 /home/syh/project 工作空间。', false);
      rvizFrame.hidden = true;
    } else if (running && state.rviz_ready) {
      rvizBadge.textContent = `RViz · 域 ${state.domain_id}`;
      const key = `${state.generation}`;
      if (rvizKey !== key) {
        rvizKey = key;
        rvizConnected = false;
        rvizFrame.src = `assistive-rviz.html?session=${state.generation}`;
      }
      rvizFrame.hidden = false;
      if (rvizConnected) {
        rvizPlaceholder.hidden = true;
      } else {
        setPlaceholder('正在连接辅助抓杯 RViz…', '正在建立本机交互画面，内含完整抓杯、倒水与大模型面板', true);
      }
    } else {
      rvizKey = '';
      rvizConnected = false;
      if (rvizFrame.src && rvizFrame.src !== 'about:blank') rvizFrame.src = 'about:blank';
      rvizFrame.hidden = true;
      if (status === 'starting') {
        rvizBadge.textContent = '启动中';
        setPlaceholder('正在启动 MuJoCo + MoveIt 2 + RViz…', '首次加载物理仿真、规划器与 Ollama 节点通常需要 8–20 秒，请稍候。', true);
      } else if (status === 'stopping') {
        rvizBadge.textContent = '停止中';
        setPlaceholder('正在安全停止辅助抓杯系统…', '正在清理 RViz、MoveIt 2、MuJoCo 及相关节点。', true);
      } else if (status === 'error') {
        rvizBadge.textContent = '启动失败';
        setPlaceholder('辅助抓杯系统启动失败', state.error || '请展开下方日志查看详细信息。', false);
      } else {
        rvizBadge.textContent = '待启动';
        setPlaceholder('点击上方「启动辅助系统」运行项目', '将在此嵌入原生 RViz 2 窗口（含抓杯、嘴边递水、双杯倒水、两级扫描与 Ollama 大模型面板）。', false);
      }
    }

    if (state.llm_state) {
      const llm = state.llm_state;
      const msg = llm.summary || llm.message || llm.reply || llm.error || llm.raw || '';
      if (msg) llmFeedback.textContent = `[${llm.status || 'LLM'}] ${msg}`;
    } else if (!running) {
      llmFeedback.textContent = '启动辅助系统后，可直接输入中文/英文自然语言控制机械臂（基于本地 Ollama）。';
    }

    if (state.cup_status?.message) {
      actionFeedback.textContent = state.cup_status.message;
    } else if (state.mode_state?.message) {
      actionFeedback.textContent = state.mode_state.message;
    }

    const lines = Array.isArray(state.logs) ? state.logs : [];
    logBox.textContent = lines.length ? lines.join('\n') : '尚无运行日志。';
  }

  async function refresh() {
    try {
      state = await api();
      render();
    } catch (error) {
      rvizBadge.textContent = '连接失败';
      setPlaceholder('无法读取辅助系统状态', error.message, false);
    }
  }

  function schedulePoll() {
    clearTimeout(pollTimer);
    const active = state && ['starting', 'running', 'stopping'].includes(state.status);
    const visible = location.hash === '#assistive';
    const interval = active ? (state.status === 'starting' ? 700 : 1200) : (visible ? 2500 : 5000);
    pollTimer = setTimeout(async () => {
      if (location.hash === '#assistive' || active) await refresh();
      schedulePoll();
    }, interval);
  }

  startBtn.addEventListener('click', async () => {
    if (busyRequest) return;
    busyRequest = true;
    actionFeedback.textContent = '正在提交启动请求…';
    render();
    try {
      const [target, mode] = modeSelect.value.split(':');
      const result = await post('/start', {target, mode});
      state = result.assistive;
      actionFeedback.textContent = '已启动辅助抓杯系统，正在等待 RViz 窗口上线…';
    } catch (error) {
      actionFeedback.textContent = `启动失败：${error.message}`;
    } finally {
      busyRequest = false;
      render();
      schedulePoll();
    }
  });

  stopBtn.addEventListener('click', async () => {
    if (busyRequest) return;
    busyRequest = true;
    actionFeedback.textContent = '正在停止辅助抓杯系统…';
    render();
    try {
      const result = await post('/stop', {});
      state = result.assistive;
      actionFeedback.textContent = '正在停止全部仿真与控制节点…';
    } catch (error) {
      actionFeedback.textContent = `停止失败：${error.message}`;
    } finally {
      busyRequest = false;
      render();
      schedulePoll();
    }
  });

  actionButtons.forEach(btn => {
    btn.addEventListener('click', async () => {
      if (busyRequest || btn.disabled) return;
      const action = btn.dataset.assistiveAction;
      busyRequest = true;
      actionFeedback.textContent = `正在执行：${btn.textContent.trim()}…`;
      render();
      try {
        const result = await post('/action', {action});
        actionFeedback.textContent = result.message || '操作已提交。';
      } catch (error) {
        actionFeedback.textContent = `执行失败：${error.message}`;
      } finally {
        busyRequest = false;
        await refresh();
      }
    });
  });

  async function submitPrompt(text) {
    const cleaned = text.trim();
    if (!cleaned || busyRequest) return;
    busyRequest = true;
    llmFeedback.textContent = `正在发送给本地大模型：「${cleaned}」…`;
    render();
    try {
      const result = await post('/prompt', {text: cleaned});
      llmFeedback.textContent = result.message || '已发送到大模型规划节点。';
      llmInput.value = '';
    } catch (error) {
      llmFeedback.textContent = `发送失败：${error.message}`;
    } finally {
      busyRequest = false;
      await refresh();
    }
  }

  llmForm.addEventListener('submit', event => {
    event.preventDefault();
    submitPrompt(llmInput.value);
  });

  promptChips.forEach(chip => {
    chip.addEventListener('click', () => {
      if (chip.disabled) return;
      submitPrompt(chip.dataset.assistivePrompt || '');
    });
  });

  llmCancel.addEventListener('click', async () => {
    if (busyRequest) return;
    busyRequest = true;
    render();
    try {
      const result = await post('/action', {action: 'llm_cancel'});
      llmFeedback.textContent = result.message || '已中止当前大模型执行。';
    } catch (error) {
      llmFeedback.textContent = `中止失败：${error.message}`;
    } finally {
      busyRequest = false;
      await refresh();
    }
  });

  rvizReconnect.addEventListener('click', () => {
    rvizKey = '';
    rvizConnected = false;
    refresh();
  });

  rvizFullscreen.addEventListener('click', () => {
    rvizSurface.requestFullscreen?.().catch(error => {
      actionFeedback.textContent = `全屏失败：${error.message}`;
    });
  });

  window.addEventListener('message', event => {
    if (event.origin !== location.origin || event.source !== rvizFrame.contentWindow) return;
    if (event.data?.type === 'rebotarm-assistive-rviz-connected') {
      rvizConnected = true;
      rvizPlaceholder.hidden = true;
    }
    if (event.data?.type === 'rebotarm-assistive-rviz-disconnected') {
      rvizConnected = false;
      setPlaceholder('RViz 显示连接已断开', '点击下方「重新连接」即可恢复画面。', false);
    }
    if (event.data?.type === 'rebotarm-assistive-rviz-error') {
      rvizConnected = false;
      setPlaceholder('RViz 显示连接失败', event.data.message || '请重试。', false);
    }
  });

  window.addEventListener('hashchange', () => {
    if (location.hash === '#assistive') {
      refresh();
      schedulePoll();
    }
  });

  if (location.hash === '#assistive') refresh();
  schedulePoll();
}
