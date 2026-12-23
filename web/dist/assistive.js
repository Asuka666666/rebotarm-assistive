const page = document.getElementById('page-assistive');
if (page) {
  const $ = id => document.getElementById(id);

  // Top bar & status elements
  const modeSelect = $('assistive-launch-mode');
  const startBtn = $('assistive-start');
  const stopBtn = $('assistive-stop');
  const powerGroup = $('assistive-power-group');
  const errorBanner = $('assistive-error-banner');
  const actionFeedback = $('assistive-action-feedback');
  const statStatus = $('assistive-stat-status');
  const statTarget = $('assistive-stat-target');
  const statPhase = $('assistive-stat-phase');
  const statLlm = $('assistive-stat-llm');

  // 3D viewport elements
  const rvizFrame = $('assistive-rviz-frame');
  const rvizPlaceholder = $('assistive-rviz-placeholder');
  const rvizMessage = $('assistive-rviz-message');
  const rvizDetail = $('assistive-rviz-detail');
  const rvizSurface = $('assistive-rviz-surface');
  const rvizReconnect = $('assistive-rviz-reconnect');
  const rvizFullscreen = $('assistive-rviz-fullscreen');
  const rvizBadge = $('assistive-rviz-badge');

  // Camera stream elements
  const camConfigs = [
    {key: 'user', img: $('assistive-cam-user'), empty: $('assistive-cam-user-empty'), badge: $('assistive-cam-user-badge')},
    {key: 'overhead', img: $('assistive-cam-overhead'), empty: $('assistive-cam-overhead-empty'), badge: $('assistive-cam-overhead-badge')},
    {key: 'wrist', img: $('assistive-cam-wrist'), empty: $('assistive-cam-wrist-empty'), badge: $('assistive-cam-wrist-badge')},
  ];
  const camStreaming = {user: false, overhead: false, wrist: false};

  // LLM / Voice / Vision elements
  const llmForm = $('assistive-llm-form');
  const llmInput = $('assistive-llm-input');
  const llmSend = $('assistive-llm-send');
  const llmVoice = $('assistive-llm-voice');
  const llmCancel = $('assistive-llm-cancel');
  const llmFeedback = $('assistive-llm-feedback');
  const voiceContBtn = $('assistive-voice-cont');
  const voiceFeedback = $('assistive-voice-feedback');
  const visionGestureBtn = $('assistive-vision-gesture');
  const visionFaceBtn = $('assistive-vision-face');
  const visionFeedback = $('assistive-vision-feedback');

  // Mouth / Pour / Move / Scene / Grasp inputs
  const headStatus = $('assistive-head-status');
  const autoLocateHead = $('assistive-auto-locate-head');
  const mouthX = $('assistive-mouth-x');
  const mouthY = $('assistive-mouth-y');
  const mouthZ = $('assistive-mouth-z');
  const mouthDist = $('assistive-mouth-dist');
  const retractBtn = $('assistive-retract-btn');

  const pourStatus = $('assistive-pour-status');
  const pourTilt = $('assistive-pour-tilt');
  const pourRadial = $('assistive-pour-radial');

  const moveStep = $('assistive-move-step');
  const targetX = $('assistive-target-x');
  const targetY = $('assistive-target-y');

  const sceneSection = $('assistive-scene-section');
  const cupX = $('assistive-cup-x');
  const cupY = $('assistive-cup-y');
  const trayX = $('assistive-tray-x');
  const trayY = $('assistive-tray-y');
  const resetSceneBtn = $('assistive-reset-scene');

  const recommendedLabel = $('assistive-recommended');
  const strategyHint = $('assistive-strategy-hint');
  const pitchMode = $('assistive-pitch-mode');
  const pitchDeg = $('assistive-pitch-deg');
  const graspRadial = $('assistive-grasp-radial');
  const graspZ = $('assistive-grasp-z');
  const placeZ = $('assistive-place-z');
  const graspClose = $('assistive-grasp-close');
  const motionSpeed = $('assistive-motion-speed');

  // Single-switch scan elements
  const scanToggle = $('assistive-scan-toggle');
  const scanSlower = $('assistive-scan-slower');
  const scanFaster = $('assistive-scan-faster');
  const scanIntervalLabel = $('assistive-scan-interval');
  const scanBanner = $('assistive-scan-banner');
  const scanGrid = $('assistive-scan-grid');

  const logBox = $('assistive-logs');
  const actionButtons = Array.from(page.querySelectorAll('[data-assistive-action]'));
  const promptChips = Array.from(page.querySelectorAll('[data-assistive-prompt]'));
  const allInputs = [
    autoLocateHead, mouthX, mouthY, mouthZ, mouthDist,
    pourTilt, pourRadial, moveStep, targetX, targetY,
    cupX, cupY, trayX, trayY,
    pitchMode, pitchDeg, graspRadial, graspZ, placeZ, graspClose, motionSpeed,
  ];

  let state = null;
  let rvizKey = '';
  let rvizConnected = false;
  let busyRequest = false;
  let pollTimer = null;
  let localError = '';
  let lastSessionId = '';
  let graspSynced = false;
  let recommendedPitch = null;
  let paramTimers = {};

  // Two-level single-switch scan state
  let scanEnabled = false;
  let scanIntervalMs = 1200;
  let scanTimer = null;
  let scanLevel = 'groups'; // 'groups' | 'items'
  let scanGroupIndex = 0;
  let scanItemIndex = 0;
  let scanInnerCycles = 0;
  let scanActiveGroupId = '';
  let scanLastTrigger = 0;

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
      signal: AbortSignal.timeout(32000),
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

  function syncNumberInput(input, value, decimals = 1) {
    if (!input || document.activeElement === input || !Number.isFinite(value)) return;
    const factor = 10 ** decimals;
    const rounded = Math.round(value * factor) / factor;
    const current = Number(input.value);
    if (!Number.isFinite(current) || Math.abs(current - rounded) > (0.5 / factor)) {
      input.value = decimals === 0 ? String(Math.round(rounded)) : rounded.toFixed(decimals);
    }
  }

  function collectGraspParams() {
    const manual = pitchMode.value === 'manual';
    return {
      grasp_pitch_deg: manual ? Number(pitchDeg.value) : 0.0,
      grasp_radial_offset_m: Number(graspRadial.value) / 1000.0,
      grasp_z_offset_m: Number(graspZ.value) / 1000.0,
      place_z_offset_m: Number(placeZ.value) / 1000.0,
      grasp_close_margin_m: Number(graspClose.value) / 1000.0,
      motion_speed_scale: Number(motionSpeed.value) / 100.0,
    };
  }

  function collectMouthParams() {
    return {
      ...collectGraspParams(),
      mouth_x: Number(mouthX.value) / 100.0,
      mouth_y: Number(mouthY.value) / 100.0,
      mouth_z: Number(mouthZ.value) / 100.0,
      mouth_safety_distance_m: Number(mouthDist.value) / 100.0,
      auto_locate_head_before_serve: Boolean(autoLocateHead.checked),
    };
  }

  function collectPourParams() {
    return {
      ...collectGraspParams(),
      pour_tilt_deg: Number(pourTilt.value),
      pour_radial_offset_m: Number(pourRadial.value) / 1000.0,
    };
  }

  function collectMoveParams() {
    return {
      ...collectGraspParams(),
      move_step_m: Number(moveStep.value) / 100.0,
      target_x: Number(targetX.value) / 100.0,
      target_y: Number(targetY.value) / 100.0,
    };
  }

  function collectSceneParams() {
    return {
      cup_x: Number(cupX.value) / 100.0,
      cup_y: Number(cupY.value) / 100.0,
      tray_x: Number(trayX.value) / 100.0,
      tray_y: Number(trayY.value) / 100.0,
    };
  }

  async function pushParams(params, silent = false) {
    if (!state || state.status !== 'running' || !state.bridge_ready) return true;
    try {
      await post('/params', {params});
      localError = '';
      if (!silent) actionFeedback.textContent = '参数已同步到机械臂节点。';
      return true;
    } catch (error) {
      localError = error.message;
      actionFeedback.textContent = `参数同步失败：${error.message}`;
      renderErrorBanner();
      return false;
    }
  }

  function scheduleParamPush(key, builder) {
    clearTimeout(paramTimers[key]);
    paramTimers[key] = setTimeout(() => {
      pushParams(builder(), true);
    }, 260);
  }

  function updateStrategyHint() {
    const manual = pitchMode.value === 'manual';
    pitchDeg.disabled = !manual || pitchMode.disabled;
    if (!manual && recommendedPitch === null) {
      strategyHint.textContent = '策略：≤35° 水平侧推，>35° 斜上垂直下插';
      return;
    }
    const angle = manual ? Number(pitchDeg.value) : recommendedPitch;
    if (!Number.isFinite(angle)) return;
    const strat = angle <= 35 ? '水平侧推（杯后退让推入）' : '斜上垂直下插（适合近距）';
    strategyHint.textContent = `本次执行：${Math.round(angle)}° · ${strat}`;
  }

  function renderErrorBanner() {
    const backendErr = state?.cup_status?.error_reason || state?.error || '';
    const msg = localError || backendErr;
    if (msg) {
      errorBanner.hidden = false;
      errorBanner.textContent = `注意：${msg}`;
    } else {
      errorBanner.hidden = true;
      errorBanner.textContent = '';
    }
  }

  function updateCameras() {
    const cams = state?.cameras || {};
    const visible = location.hash === '#assistive';
    for (const cfg of camConfigs) {
      const info = cams[cfg.key];
      const active = Boolean(visible && state?.status === 'running' && info?.active);
      if (active) {
        if (!camStreaming[cfg.key]) {
          camStreaming[cfg.key] = true;
          cfg.img.src = `/api/assistive/camera/${cfg.key}?t=${Date.now()}`;
        }
        cfg.img.hidden = false;
        cfg.empty.hidden = true;
        cfg.badge.textContent = 'LIVE';
        cfg.badge.dataset.live = 'true';
      } else {
        if (camStreaming[cfg.key]) {
          camStreaming[cfg.key] = false;
          cfg.img.removeAttribute('src');
        }
        cfg.img.hidden = true;
        cfg.empty.hidden = false;
        cfg.badge.textContent = state?.status === 'running' ? '待机' : '未启动';
        delete cfg.badge.dataset.live;
      }
    }
  }

  function formatTarget(s) {
    if (!s || s.status === 'stopped') return '待启动';
    const modeState = s.mode_state || {};
    if (modeState.switching) return '切换运行模式中…';
    const arm = s.arm_status;
    const hw = Boolean(s.cup_status?.hardware_mode || arm?.mode === 'hardware' || (modeState.target || s.target) === 'real' && s.cup_status?.hardware_mode !== false);
    if (s.cup_status?.hardware_mode || arm?.mode === 'hardware') {
      const power = arm ? (arm.enabled ? '已使能' : '已失能') : '';
      return `真机${power ? ' · ' + power : ''}`;
    }
    if (hw && !s.cup_status) return '真机检测中…';
    return '纯仿真 · MuJoCo';
  }

  function formatPhase(s) {
    if (!s || s.status !== 'running') return '—';
    const cup = s.cup_status;
    const arm = s.arm_status;
    if (!cup && !arm) return s.bridge_ready ? '等待场景就绪…' : '连接 ROS 2 中…';
    const phase = cup?.phase || arm?.state_machine || 'IDLE';
    if (cup?.safety_latched || arm?.state_machine === 'SAFETY_STOPPED') return `${phase}（已急停锁止）`;
    return String(phase);
  }

  function formatLlmCard(s) {
    if (!s || s.status !== 'running') return '未运行';
    const llm = s.llm_state;
    if (!llm) return '等待 Ollama 节点…';
    const model = llm.model || 'Ollama';
    if (!llm.ready) return `${model} · 未就绪`;
    if (llm.busy) return `${model} · 执行中`;
    return `${model} · 就绪`;
  }

  function syncTelemetryToForm() {
    const cup = state?.cup_status;
    if (!cup) return;

    const sessionId = cup.session_id || '';
    if (sessionId && sessionId !== lastSessionId) {
      lastSessionId = sessionId;
      graspSynced = false;
      localError = '';
    }

    if (Array.isArray(cup.cup_target_xy_m) && cup.cup_target_xy_m.length === 2) {
      syncNumberInput(cupX, cup.cup_target_xy_m[0] * 100, 1);
      syncNumberInput(cupY, cup.cup_target_xy_m[1] * 100, 1);
    }
    if (Array.isArray(cup.tray_target_xy_m) && cup.tray_target_xy_m.length === 2) {
      syncNumberInput(trayX, cup.tray_target_xy_m[0] * 100, 1);
      syncNumberInput(trayY, cup.tray_target_xy_m[1] * 100, 1);
    }
    if (Array.isArray(cup.place_target_xy_m) && cup.place_target_xy_m.length === 2) {
      syncNumberInput(targetX, cup.place_target_xy_m[0] * 100, 1);
      syncNumberInput(targetY, cup.place_target_xy_m[1] * 100, 1);
    }
    if (typeof cup.move_step_m === 'number') syncNumberInput(moveStep, cup.move_step_m * 100, 1);
    if (Array.isArray(cup.mouth_xyz_m) && cup.mouth_xyz_m.length === 3) {
      syncNumberInput(mouthX, cup.mouth_xyz_m[0] * 100, 1);
      syncNumberInput(mouthY, cup.mouth_xyz_m[1] * 100, 1);
      syncNumberInput(mouthZ, cup.mouth_xyz_m[2] * 100, 1);
    }
    if (typeof cup.mouth_safety_distance_m === 'number') syncNumberInput(mouthDist, cup.mouth_safety_distance_m * 100, 1);
    if (typeof cup.auto_locate_head_before_serve === 'boolean' && document.activeElement !== autoLocateHead) {
      autoLocateHead.checked = cup.auto_locate_head_before_serve;
    }
    if (typeof cup.pour_tilt_deg === 'number') syncNumberInput(pourTilt, cup.pour_tilt_deg, 0);
    if (typeof cup.pour_radial_offset_m === 'number') syncNumberInput(pourRadial, cup.pour_radial_offset_m * 1000, 1);

    // Head tracking status text
    const lockSrc = cup.head_lock_source || 'manual';
    const hasDepth = Boolean(cup.wrist_depth_available);
    const mouthSeen = Boolean(cup.wrist_mouth_detected);
    if (lockSrc === 'wrist_rgbd' && Array.isArray(cup.mouth_xyz_m)) {
      const [mx, my, mz] = cup.mouth_xyz_m.map(v => (v * 100).toFixed(1));
      const age = Math.round(cup.head_locked_age_sec || 0);
      headStatus.textContent = `腕部已锁定嘴部 (${mx}, ${my}, ${mz}) cm（${age}s 前）`;
    } else if (hasDepth && mouthSeen && Array.isArray(cup.wrist_mouth_base_xyz_m)) {
      const [mx, my, mz] = cup.wrist_mouth_base_xyz_m.map(v => (v * 100).toFixed(1));
      headStatus.textContent = `腕部实时检测到嘴部 (${mx}, ${my}, ${mz}) cm`;
    } else if (hasDepth) {
      headStatus.textContent = '腕部 D435i 深度已就绪 · 可点击「腕部识别头部」扫描';
    } else {
      headStatus.textContent = '头部定位：使用下方坐标或直接在三维画面拖拽假人（双相机真机支持腕部 3D 识别）';
    }

    // Dual-cup pouring status text
    if (cup.cup_pair && typeof cup.cup_pair === 'object') {
      const pair = cup.cup_pair;
      const a = Array.isArray(pair.A_xy_m) ? pair.A_xy_m : [];
      const b = Array.isArray(pair.B_xy_m) ? pair.B_xy_m : [];
      if (pair.locked && a.length === 2 && b.length === 2) {
        const dir = pair.direction === 'BA' ? 'B → A' : 'A → B';
        pourStatus.textContent = `倒水执行中（${dir}）· A(${(a[0]*100).toFixed(1)}, ${(a[1]*100).toFixed(1)}) · B(${(b[0]*100).toFixed(1)}, ${(b[1]*100).toFixed(1)}) cm`;
      } else if (pair.four_tag_ready && a.length === 2 && b.length === 2) {
        pourStatus.textContent = `双杯就绪（4 标记 · 波动 ${(pair.spread_mm || 0).toFixed(1)} mm）· A(${(a[0]*100).toFixed(1)}, ${(a[1]*100).toFixed(1)}) · B(${(b[0]*100).toFixed(1)}, ${(b[1]*100).toFixed(1)}) cm`;
      } else if (pair.ready) {
        pourStatus.textContent = `双杯已识别（当前 ${pair.marker_count || 0} 个标记，等待 4 标记稳定）`;
      } else {
        pourStatus.textContent = `等待顶视相机识别 A、B 两杯（候选 ${pair.candidate_count || 0}，标记 ${pair.marker_count || 0}）`;
      }
    } else if (!cup.hardware_mode) {
      pourStatus.textContent = '仿真模式：A = 仿真杯子位置 · B = 仿真托盘位置（可直接点击下方按钮预演倒水）';
    }

    // Grasp recommendation & initial parameter sync
    if (typeof cup.recommended_pitch_deg === 'number') {
      recommendedPitch = cup.recommended_pitch_deg;
      recommendedLabel.textContent = `系统推荐：${cup.recommended_reason || `${Math.round(recommendedPitch)}°`}`;
    } else if (cup.recommended_reason) {
      recommendedPitch = null;
      recommendedLabel.textContent = `系统推荐：${cup.recommended_reason}`;
    }

    if (!graspSynced && ('grasp_pitch_mode' in cup || 'motion_speed_scale' in cup)) {
      const manual = cup.grasp_pitch_mode === 'manual';
      pitchMode.value = manual ? 'manual' : 'auto';
      if (manual && typeof cup.grasp_pitch_deg === 'number') syncNumberInput(pitchDeg, cup.grasp_pitch_deg, 0);
      else if (recommendedPitch !== null) syncNumberInput(pitchDeg, recommendedPitch, 0);
      if (typeof cup.grasp_radial_offset_m === 'number') syncNumberInput(graspRadial, cup.grasp_radial_offset_m * 1000, 1);
      if (typeof cup.grasp_z_offset_m === 'number') syncNumberInput(graspZ, cup.grasp_z_offset_m * 1000, 1);
      if (typeof cup.place_z_offset_m === 'number') syncNumberInput(placeZ, cup.place_z_offset_m * 1000, 1);
      if (typeof cup.grasp_close_margin_m === 'number') syncNumberInput(graspClose, cup.grasp_close_margin_m * 1000, 1);
      if (typeof cup.motion_speed_scale === 'number') syncNumberInput(motionSpeed, cup.motion_speed_scale * 100, 0);
      graspSynced = true;
    } else if (pitchMode.value === 'auto' && recommendedPitch !== null) {
      syncNumberInput(pitchDeg, recommendedPitch, 0);
    }
    updateStrategyHint();
  }

  function renderInteractionStates(ready) {
    // LLM detailed status
    const llm = state?.llm_state;
    if (llm) {
      const lines = [];
      if (llm.model) {
        const ms = llm.last_latency_ms > 0 ? `（${Math.round(llm.last_latency_ms)} ms）` : '';
        lines.push(`模型：${llm.model}${ms}`);
      }
      if (llm.status_message) lines.push(llm.status_message);
      if (Array.isArray(llm.last_execution) && llm.last_execution.length) {
        for (const item of llm.last_execution) {
          lines.push(`${item.ok ? '✓' : '✗'} ${item.label_zh || ''}：${item.message || ''}`);
        }
      } else if (llm.last_reply && llm.last_reply !== llm.status_message) {
        lines.push(`回复：${llm.last_reply}`);
      }
      if (lines.length) llmFeedback.textContent = lines.join('\n');
    } else if (!ready) {
      llmFeedback.textContent = '启动辅助系统后，可直接输入中/英文自然语言控制机械臂（本地 Ollama 规划原子动作）。';
    }

    // Whisper Voice status
    const voice = state?.voice_state;
    const voiceCont = Boolean(voice?.continuous);
    voiceContBtn.textContent = voiceCont ? '停止持续监听' : '持续免手监听';
    voiceContBtn.classList.toggle('button-green', voiceCont);
    if (voice) {
      const parts = [];
      if (voice.last_transcript) {
        parts.push(`识别："${voice.last_transcript}"${voice.last_action ? ' → ' + voice.last_action : ''}`);
      }
      if (voice.last_result) parts.push(voice.last_result);
      if (parts.length) voiceFeedback.textContent = parts.join(' · ');
    } else if (!ready) {
      voiceFeedback.textContent = '端侧离线 Whisper 语音（口令：drink / retract / tray / target / left·right·forward·back / home / stop）。';
    }

    // Front camera Gesture & Face status
    const vision = state?.vision_state;
    const gestureOn = Boolean(vision?.gesture_enabled);
    const faceOn = Boolean(vision?.face_enabled);
    visionGestureBtn.textContent = gestureOn ? '关闭手势控制' : '开启手势控制';
    visionFaceBtn.textContent = faceOn ? '关闭面部控制' : '开启面部控制';
    visionGestureBtn.classList.toggle('button-green', gestureOn);
    visionFaceBtn.classList.toggle('button-green', faceOn);
    if (vision) {
      if (vision.error) {
        visionFeedback.textContent = vision.error;
      } else if (gestureOn || faceOn) {
        let live = '前置相机实时识别中';
        if (gestureOn && vision.current_gesture_zh) {
          live = `手势：${vision.current_gesture_zh} (${Math.round((vision.gesture_progress || 0) * 100)}%)`;
        } else if (faceOn && vision.face_hint) {
          live = `面部：${vision.face_hint}`;
        }
        const tail = vision.last_result || vision.last_action || '';
        visionFeedback.textContent = tail ? `${live} · ${tail}` : live;
      } else if (vision.last_result) {
        visionFeedback.textContent = vision.last_result;
      }
    } else if (!ready) {
      visionFeedback.textContent = '手势：✋急停 ✊解锁 👍送嘴 👌缩回 ✌️托盘 ☝👇👈👉四向 · 面部：张嘴送水 / 摇头缩回 / 点头夹杯。';
    }
  }

  // ---- Two-Level Hierarchical Single-Switch Scanning (Spacebar) ----
  function currentScanContext() {
    if (!state || state.status !== 'running' || !state.bridge_ready) return 'offline';
    const arm = state.arm_status;
    const cup = state.cup_status;
    const locked = Boolean(cup?.safety_latched || arm?.state_machine === 'SAFETY_STOPPED');
    if (locked) return 'locked';
    const idle = !arm || arm.state_machine === 'IDLE';
    if (!idle || busyRequest) return 'moving';
    if (cup?.holding_at_mouth) return 'holding';
    return 'idle';
  }

  function buildScanGroups() {
    const isSim = !state?.cup_status?.hardware_mode;
    const groups = [
      {
        id: 'mouth', label: '🥤 送杯到嘴边',
        items: [
          {label: '送杯到嘴边', run: () => runParamAction('serve_to_mouth', collectMouthParams)},
          {label: '腕部识别头部', run: () => runAction('locate_head')},
          {label: '↩ 返回上级模块', back: true},
        ],
      },
      {
        id: 'pour', label: '💧 自动倒水',
        items: [
          {label: 'A → B 倒水', run: () => runParamAction('pour_ab', collectPourParams)},
          {label: 'B → A 倒水', run: () => runParamAction('pour_ba', collectPourParams)},
          {label: '↩ 返回上级模块', back: true},
        ],
      },
      {
        id: 'move', label: '🧭 水杯移动',
        items: [
          {label: '↑ 向前（推远）', run: () => runParamAction('move_forward', collectMoveParams)},
          {label: '↓ 向后（拉近）', run: () => runParamAction('move_backward', collectMoveParams)},
          {label: '← 向左移', run: () => runParamAction('move_left', collectMoveParams)},
          {label: '→ 向右移', run: () => runParamAction('move_right', collectMoveParams)},
          {label: '移至绿点目标', run: () => runParamAction('move_to_target', collectMoveParams)},
          {label: '↩ 返回上级模块', back: true},
        ],
      },
      {
        id: 'cup_ops', label: '📦 夹杯与归位',
        items: [
          {label: '一键夹杯到托盘', run: () => runParamAction('replay', collectGraspParams)},
          {label: '机械臂归位', run: () => runAction('home')},
          {label: '↩ 返回上级模块', back: true},
        ],
      },
      {
        id: 'interact', label: '🎙 语音与视觉',
        items: [
          {label: '按一下说话', run: () => runAction('voice_listen')},
          {label: state?.voice_state?.continuous ? '停止持续监听' : '持续免手监听', run: () => runAction('voice_toggle_continuous')},
          {label: state?.vision_state?.gesture_enabled ? '关闭手势控制' : '开启手势控制', run: () => runAction('vision_toggle_gesture')},
          {label: state?.vision_state?.face_enabled ? '关闭面部控制' : '开启面部控制', run: () => runAction('vision_toggle_face')},
          {label: '↩ 返回上级模块', back: true},
        ],
      },
    ];
    if (isSim) {
      groups.push({
        id: 'scene', label: '🎲 仿真场景',
        items: [
          {label: '随机摆放场景', run: () => runAction('randomize_scene')},
          {label: '恢复默认位置', run: () => resetDefaultScene()},
          {label: '↩ 返回上级模块', back: true},
        ],
      });
    }
    return groups;
  }

  function buildHoldingItems() {
    return [
      {label: '安全缩回并放回', run: () => runAction('retract_from_mouth')},
      {label: '机械臂归位', run: () => runAction('home')},
      {label: '软件急停', run: () => runAction('safety_stop')},
    ];
  }

  function renderScanUi() {
    scanIntervalLabel.textContent = `${(scanIntervalMs / 1000).toFixed(1)} s`;
    scanToggle.textContent = scanEnabled ? '关闭单开关扫描' : '开启单开关扫描';
    scanToggle.classList.toggle('button-green', scanEnabled);
    if (!scanEnabled) {
      scanGrid.hidden = true;
      scanBanner.dataset.tone = 'idle';
      scanBanner.textContent = '两级扫描：开启后按「空格键」先选大模块，再触发模块内功能（运动中按空格立即急停）。';
      return;
    }
    const ctx = currentScanContext();
    if (ctx === 'offline') {
      scanGrid.hidden = true;
      scanBanner.dataset.tone = 'idle';
      scanBanner.textContent = '等待辅助系统运行就绪后开始扫描…';
      return;
    }
    if (ctx === 'moving') {
      scanGrid.hidden = true;
      scanBanner.dataset.tone = 'danger';
      scanBanner.textContent = '⚠ 机械臂正在执行动作 · 按【空格键】立即触发软件急停';
      return;
    }
    if (ctx === 'locked') {
      scanGrid.hidden = true;
      scanBanner.dataset.tone = 'warn';
      scanBanner.textContent = '🔒 机械臂已急停锁止 · 按【空格键】解除锁止恢复控制';
      return;
    }
    if (ctx === 'holding') {
      const items = buildHoldingItems();
      if (scanItemIndex >= items.length) scanItemIndex = 0;
      scanBanner.dataset.tone = 'active';
      scanBanner.textContent = `🥤 嘴边持杯中 · 当前：${items[scanItemIndex].label}（按【空格键】执行）`;
      scanGrid.hidden = false;
      scanGrid.innerHTML = items.map((it, idx) =>
        `<div class="scan-tile${idx === scanItemIndex ? ' active' : ''}">${idx === scanItemIndex ? '▶ ' : ''}${it.label}</div>`
      ).join('');
      return;
    }

    const groups = buildScanGroups();
    if (scanLevel === 'groups') {
      if (scanGroupIndex >= groups.length) scanGroupIndex = 0;
      const cur = groups[scanGroupIndex];
      scanBanner.dataset.tone = 'warn';
      scanBanner.textContent = `【1/2 大模块扫描】当前：${cur.label} · 按【空格键】进入`;
      scanGrid.hidden = false;
      scanGrid.innerHTML = groups.map((g, idx) =>
        `<div class="scan-tile${idx === scanGroupIndex ? ' active' : ''}">${idx === scanGroupIndex ? '▶ ' : ''}${g.label}</div>`
      ).join('');
    } else {
      const gIdx = groups.findIndex(g => g.id === scanActiveGroupId);
      if (gIdx < 0) {
        scanLevel = 'groups';
        renderScanUi();
        return;
      }
      const items = groups[gIdx].items;
      if (scanItemIndex >= items.length) scanItemIndex = 0;
      const cur = items[scanItemIndex];
      scanBanner.dataset.tone = 'active';
      scanBanner.textContent = `【2/2 ${groups[gIdx].label}】当前：${cur.label} · 按【空格键】${cur.back ? '返回上级' : '执行'}`;
      scanGrid.hidden = false;
      scanGrid.innerHTML = items.map((it, idx) =>
        `<div class="scan-tile${idx === scanItemIndex ? ' active' : ''}${it.back ? ' back' : ''}">${idx === scanItemIndex ? '▶ ' : ''}${it.label}</div>`
      ).join('');
    }
  }

  function advanceScan() {
    if (!scanEnabled) return;
    const ctx = currentScanContext();
    if (ctx === 'holding') {
      const items = buildHoldingItems();
      scanItemIndex = (scanItemIndex + 1) % items.length;
    } else if (ctx === 'idle') {
      const groups = buildScanGroups();
      if (scanLevel === 'groups') {
        scanGroupIndex = (scanGroupIndex + 1) % groups.length;
      } else {
        const g = groups.find(item => item.id === scanActiveGroupId);
        if (!g) {
          scanLevel = 'groups';
        } else {
          const next = (scanItemIndex + 1) % g.items.length;
          if (next === 0) {
            scanInnerCycles += 1;
            if (scanInnerCycles >= 2) {
              scanLevel = 'groups';
              scanInnerCycles = 0;
              renderScanUi();
              return;
            }
          }
          scanItemIndex = next;
        }
      }
    }
    renderScanUi();
  }

  function restartScanTimer() {
    clearInterval(scanTimer);
    if (scanEnabled) scanTimer = setInterval(advanceScan, scanIntervalMs);
  }

  function triggerScanSpace() {
    const ctx = currentScanContext();
    if (ctx === 'moving') {
      runAction('safety_stop', true);
      return;
    }
    const now = performance.now();
    if (now - scanLastTrigger < 380) return;
    scanLastTrigger = now;

    if (ctx === 'locked') {
      runAction('safety_release');
      return;
    }
    if (ctx === 'holding') {
      const items = buildHoldingItems();
      items[scanItemIndex % items.length]?.run();
      return;
    }
    if (ctx !== 'idle') return;
    const groups = buildScanGroups();
    if (scanLevel === 'groups') {
      const g = groups[scanGroupIndex % groups.length];
      scanLevel = 'items';
      scanActiveGroupId = g.id;
      scanItemIndex = 0;
      scanInnerCycles = 0;
      restartScanTimer();
      renderScanUi();
      return;
    }
    const g = groups.find(item => item.id === scanActiveGroupId);
    if (!g) {
      scanLevel = 'groups';
      renderScanUi();
      return;
    }
    const chosen = g.items[scanItemIndex % g.items.length];
    if (chosen?.back) {
      scanLevel = 'groups';
      scanGroupIndex = (groups.indexOf(g) + 1) % groups.length;
      restartScanTimer();
      renderScanUi();
      return;
    }
    scanInnerCycles = 0;
    chosen?.run();
  }

  function render() {
    if (!state) return;
    const status = state.status || 'stopped';
    const running = status === 'running';
    const active = status === 'starting' || status === 'running' || status === 'stopping';
    const switching = Boolean(state.mode_state?.switching);
    const ready = running && state.bridge_ready && !switching;
    const isHardware = Boolean(state.cup_status?.hardware_mode || state.arm_status?.mode === 'hardware');
    const holdingMouth = Boolean(state.cup_status?.holding_at_mouth);

    statStatus.textContent = switching ? '模式切换中…' : (STATUS_TEXT[status] || status);
    statTarget.textContent = formatTarget(state);
    statPhase.textContent = formatPhase(state);
    statLlm.textContent = formatLlmCard(state);

    modeSelect.disabled = active || busyRequest;
    startBtn.disabled = active || busyRequest || !state.available;
    stopBtn.disabled = !active || status === 'stopping' || busyRequest;

    powerGroup.hidden = !isHardware;
    sceneSection.hidden = isHardware;
    retractBtn.classList.toggle('assistive-warn', holdingMouth);

    const llmBusy = Boolean(state.llm_state?.busy);
    llmInput.disabled = !ready || busyRequest;
    llmSend.disabled = !ready || busyRequest;
    llmVoice.disabled = !ready || busyRequest;
    llmCancel.disabled = !ready;
    llmCancel.hidden = !llmBusy;
    promptChips.forEach(chip => { chip.disabled = !ready || busyRequest; });

    const modeActions = new Set(['switch_simulation', 'connect_hardware_dual', 'connect_hardware_overhead']);
    const curVision = (state.mode_state?.vision_mode || state.vision_mode || 'dual');
    actionButtons.forEach(btn => {
      const act = btn.dataset.assistiveAction;
      if (act === 'safety_stop') {
        btn.disabled = !(running && state.bridge_ready);
      } else if (modeActions.has(act)) {
        btn.disabled = !state.available || busyRequest || switching || status === 'starting' || status === 'stopping';
        const isCur = running && (
          (act === 'switch_simulation' && !isHardware) ||
          (act === 'connect_hardware_dual' && isHardware && curVision === 'dual') ||
          (act === 'connect_hardware_overhead' && isHardware && curVision === 'overhead')
        );
        btn.classList.toggle('button-green', isCur);
      } else {
        btn.disabled = !ready || busyRequest;
      }
    });

    if (location.hash === '#assistive') {
      const runtimeBar = $('runtime-bar');
      if (runtimeBar) runtimeBar.hidden = true;
      const topMode = $('mode-label');
      if (topMode) {
        topMode.textContent = !running ? (status === 'starting' ? '辅助系统启动中' : '辅助系统待启动')
          : (isHardware ? '辅助真机已连接' : '辅助纯仿真运行中');
      }
      const topConnect = $('connect-button');
      if (topConnect) {
        topConnect.disabled = !state.available || busyRequest || switching || status === 'starting' || status === 'stopping';
        const label = (running && isHardware) ? '真机已连接 · 切仿真' : '连接真机（辅助系统）';
        const span = topConnect.querySelector('span') || topConnect;
        if (topConnect.querySelector('svg')) {
          const svgHtml = topConnect.querySelector('i')?.outerHTML || '';
          topConnect.innerHTML = `${svgHtml}${label}`;
        } else {
          span.textContent = label;
        }
      }
    }

    allInputs.forEach(input => {
      if (!input) return;
      input.disabled = !ready || busyRequest;
    });
    resetSceneBtn.disabled = !ready || busyRequest || isHardware;

    syncTelemetryToForm();
    updateStrategyHint();
    renderInteractionStates(ready);
    renderErrorBanner();
    updateCameras();
    renderScanUi();

    // Pure 3D simulation viewport
    if (!state.available) {
      rvizBadge.textContent = '未就绪';
      setPlaceholder('未检测到辅助抓杯项目或显示依赖', state.project_ready ? '请运行 web/setup_rviz.py 安装虚拟显示依赖。' : '未找到已构建的 /home/syh/project 工作空间。', false);
      rvizFrame.hidden = true;
    } else if (running && state.rviz_ready) {
      rvizBadge.textContent = `纯三维画面 · 域 ${state.domain_id}`;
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
        setPlaceholder('正在连接三维仿真画面…', '已去除所有 Qt 界面，仅传输纯净三维机械臂与桌面场景', true);
      }
    } else {
      rvizKey = '';
      rvizConnected = false;
      if (rvizFrame.src && rvizFrame.src !== 'about:blank') rvizFrame.src = 'about:blank';
      rvizFrame.hidden = true;
      if (status === 'starting') {
        rvizBadge.textContent = '启动中';
        setPlaceholder('正在启动 MuJoCo 物理仿真与 MoveIt 2…', '首次加载物理场景、运动规划器与本地大模型节点约需 8–20 秒。', true);
      } else if (status === 'stopping') {
        rvizBadge.textContent = '停止中';
        setPlaceholder('正在停止辅助抓杯系统…', '正在安全关闭仿真、规划器与控制节点。', true);
      } else if (status === 'error') {
        rvizBadge.textContent = '启动失败';
        setPlaceholder('辅助抓杯系统启动失败', state.error || '请展开底部实时日志查看详情。', false);
      } else {
        rvizBadge.textContent = '待启动';
        setPlaceholder('点击上方「启动辅助系统」加载三维仿真', '此处仅呈现纯净无边框三维机械臂与杯子场景（鼠标可直接旋转视角或拖拽杯子、托盘与假人），全部控制选项均在网页下方。', false);
      }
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
      setPlaceholder('无法连接本机工作台服务', error.message, false);
    }
  }

  function schedulePoll() {
    clearTimeout(pollTimer);
    const active = state && ['starting', 'running', 'stopping'].includes(state.status);
    const visible = location.hash === '#assistive';
    const interval = active ? (state.status === 'starting' ? 700 : 1000) : (visible ? 2500 : 5000);
    pollTimer = setTimeout(async () => {
      if (location.hash === '#assistive' || active) await refresh();
      schedulePoll();
    }, interval);
  }

  async function runAction(action, urgent = false) {
    if (!urgent && busyRequest) return;
    if (action === 'disable' && !window.confirm('确认使真机电机失能？失能后机械臂将失去保持力矩，请确保机械臂已有支撑且无悬空负载。')) {
      return;
    }
    if ((action === 'connect_hardware_dual' || action === 'connect_hardware_overhead') &&
        !window.confirm('即将连接 B601 DM 真机，请确认 24V 电源、USB 串口及所需相机已就绪，且桌面无碰撞风险。')) {
      return;
    }
    if (!urgent) busyRequest = true;
    localError = '';
    actionFeedback.textContent = `正在执行指令：${action}…`;
    render();
    try {
      const result = await post('/action', {action});
      actionFeedback.textContent = result.message || '指令已受理。';
    } catch (error) {
      localError = error.message;
      actionFeedback.textContent = `执行失败：${error.message}`;
    } finally {
      if (!urgent) busyRequest = false;
      await refresh();
    }
  }

  async function runParamAction(action, paramBuilder) {
    if (busyRequest) return;
    busyRequest = true;
    localError = '';
    actionFeedback.textContent = '正在同步参数并启动任务…';
    render();
    try {
      await post('/params', {params: paramBuilder()});
      const result = await post('/action', {action});
      actionFeedback.textContent = result.message || '任务已启动。';
    } catch (error) {
      localError = error.message;
      actionFeedback.textContent = `执行失败：${error.message}`;
    } finally {
      busyRequest = false;
      await refresh();
    }
  }

  async function resetDefaultScene() {
    cupX.value = '32.0';
    cupY.value = '-13.5';
    trayX.value = '35.0';
    trayY.value = '13.5';
    await pushParams(collectSceneParams(), false);
    await refresh();
  }

  async function startSessionWith(target, mode) {
    if (busyRequest) return;
    if (target === 'real' &&
        !window.confirm('即将以真机优先模式启动辅助抓杯系统（若基础工作台已占用串口将自动切换移交）。请确认 24V 电源、USB 串口及所需相机已就绪，且桌面安全。')) {
      return;
    }
    busyRequest = true;
    localError = '';
    graspSynced = false;
    modeSelect.value = `${target}:${mode}`;
    actionFeedback.textContent = target === 'real'
      ? '正在自动移交串口并连接 B601 DM 真机与相机…'
      : '正在启动辅助抓杯纯仿真系统…';
    render();
    try {
      const result = await post('/start', {target, mode});
      state = result.assistive;
      actionFeedback.textContent = '正在加载三维仿真、MoveIt 2 与相机通道…';
    } catch (error) {
      localError = error.message;
      actionFeedback.textContent = `启动失败：${error.message}`;
    } finally {
      busyRequest = false;
      render();
      schedulePoll();
    }
  }

  // Event bindings
  startBtn.addEventListener('click', () => {
    const [target, mode] = modeSelect.value.split(':');
    startSessionWith(target, mode);
  });

  stopBtn.addEventListener('click', async () => {
    if (busyRequest) return;
    busyRequest = true;
    localError = '';
    actionFeedback.textContent = '正在停止辅助抓杯系统…';
    render();
    try {
      const result = await post('/stop', {});
      state = result.assistive;
    } catch (error) {
      localError = error.message;
      actionFeedback.textContent = `停止失败：${error.message}`;
    } finally {
      busyRequest = false;
      render();
      schedulePoll();
    }
  });

  const PARAM_ACTION_BUILDERS = {
    replay: collectGraspParams,
    serve_to_mouth: collectMouthParams,
    pour_ab: collectPourParams,
    pour_ba: collectPourParams,
    move_forward: collectMoveParams,
    move_backward: collectMoveParams,
    move_left: collectMoveParams,
    move_right: collectMoveParams,
    move_to_target: collectMoveParams,
  };

  actionButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      const action = btn.dataset.assistiveAction;
      const status = state?.status || 'stopped';
      const notRunning = status === 'stopped' || status === 'error';
      if (notRunning && action === 'switch_simulation') {
        startSessionWith('sim', 'dual');
        return;
      }
      if (notRunning && action === 'connect_hardware_dual') {
        startSessionWith('real', 'dual');
        return;
      }
      if (notRunning && action === 'connect_hardware_overhead') {
        startSessionWith('real', 'overhead');
        return;
      }
      if (action === 'safety_stop') {
        runAction('safety_stop', true);
      } else if (PARAM_ACTION_BUILDERS[action]) {
        runParamAction(action, PARAM_ACTION_BUILDERS[action]);
      } else {
        runAction(action);
      }
    });
  });

  window.addEventListener('rebotarm-assistive-connect', () => {
    if (location.hash !== '#assistive' || busyRequest) return;
    const status = state?.status || 'stopped';
    const isHardware = Boolean(state?.cup_status?.hardware_mode || state?.arm_status?.mode === 'hardware');
    const selectedVision = (modeSelect.value.split(':')[1]) || 'dual';
    if (status === 'stopped' || status === 'error') {
      startSessionWith('real', selectedVision);
    } else if (status === 'running') {
      if (isHardware) {
        runAction('switch_simulation');
      } else {
        runAction(selectedVision === 'overhead' ? 'connect_hardware_overhead' : 'connect_hardware_dual');
      }
    }
  });

  // Live parameter auto-sync on user edits
  pitchMode.addEventListener('change', () => {
    if (pitchMode.value === 'auto' && recommendedPitch !== null) {
      pitchDeg.value = String(Math.round(recommendedPitch));
    }
    updateStrategyHint();
    scheduleParamPush('grasp', collectGraspParams);
  });
  for (const el of [pitchDeg, graspRadial, graspZ, placeZ, graspClose, motionSpeed]) {
    el.addEventListener('change', () => {
      updateStrategyHint();
      scheduleParamPush('grasp', collectGraspParams);
    });
  }
  autoLocateHead.addEventListener('change', () => scheduleParamPush('mouth', collectMouthParams));
  for (const el of [mouthX, mouthY, mouthZ, mouthDist]) {
    el.addEventListener('change', () => scheduleParamPush('mouth', collectMouthParams));
  }
  for (const el of [pourTilt, pourRadial]) {
    el.addEventListener('change', () => scheduleParamPush('pour', collectPourParams));
  }
  for (const el of [moveStep, targetX, targetY]) {
    el.addEventListener('change', () => scheduleParamPush('move', collectMoveParams));
  }
  for (const el of [cupX, cupY, trayX, trayY]) {
    el.addEventListener('change', () => scheduleParamPush('scene', collectSceneParams));
  }
  resetSceneBtn.addEventListener('click', () => resetDefaultScene());

  // LLM prompt submission
  async function submitPrompt(text) {
    const cleaned = text.trim();
    if (!cleaned || busyRequest) return;
    busyRequest = true;
    localError = '';
    llmFeedback.textContent = `正在规划并执行：「${cleaned}」…`;
    render();
    try {
      const result = await post('/prompt', {text: cleaned});
      llmFeedback.textContent = result.message || '已发送到大模型规划节点。';
      llmInput.value = '';
    } catch (error) {
      localError = error.message;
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
      if (!chip.disabled) submitPrompt(chip.dataset.assistivePrompt || '');
    });
  });

  // Single-switch scan controls & Spacebar listener
  scanToggle.addEventListener('click', () => {
    scanEnabled = !scanEnabled;
    scanLevel = 'groups';
    scanGroupIndex = 0;
    scanItemIndex = 0;
    scanInnerCycles = 0;
    restartScanTimer();
    renderScanUi();
  });
  scanSlower.addEventListener('click', () => {
    scanIntervalMs = Math.min(3000, scanIntervalMs + 300);
    restartScanTimer();
    renderScanUi();
  });
  scanFaster.addEventListener('click', () => {
    scanIntervalMs = Math.max(600, scanIntervalMs - 300);
    restartScanTimer();
    renderScanUi();
  });
  window.addEventListener('keydown', event => {
    if (!scanEnabled || location.hash !== '#assistive') return;
    const tag = document.activeElement?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    if (event.code === 'Space' && !event.repeat) {
      event.preventDefault();
      triggerScanSpace();
    }
  });

  // 3D viewport toolbar & postMessage handshake
  rvizReconnect.addEventListener('click', () => {
    rvizKey = '';
    rvizConnected = false;
    for (const key of Object.keys(camStreaming)) camStreaming[key] = false;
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
      setPlaceholder('三维仿真画面已断开', '点击下方「重新连接」即可恢复画面。', false);
    }
    if (event.data?.type === 'rebotarm-assistive-rviz-error') {
      rvizConnected = false;
      setPlaceholder('三维仿真画面连接失败', event.data.message || '请重试。', false);
    }
  });

  window.addEventListener('hashchange', () => {
    updateCameras();
    if (location.hash === '#assistive') {
      refresh();
      schedulePoll();
    }
  });

  if (location.hash === '#assistive') refresh();
  schedulePoll();
}
