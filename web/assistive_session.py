"""Manage the chromeless 3D simulation + native web camera & control session for rebotarm-assistive.

Reuses the workbench's single global hardware/simulation connection:
- When the workbench is connected to real DM hardware (domain 188, /rebotarm_web_hardware),
  assistive cup transfer attaches directly to that already-running /reBotArmController
  without opening a second driver or conflicting on the USB serial port.
- When the workbench is in simulation mode, assistive runs isolated MuJoCo + MoveIt 2 (domain 205).
"""
from __future__ import annotations

import base64
from collections import deque
import ctypes
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'web/.rviz-runtime'
BRIDGE_SCRIPT = Path(__file__).resolve().with_name('assistive_ros_bridge.py')
ASSISTIVE_SIM_DOMAIN_ID = 205
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 800
CAMERA_NAMES = ('user', 'overhead', 'wrist')
CAMERA_ACTIVE_TTL_SEC = 4.0

ALLOWED_ACTIONS = frozenset({
    'replay',
    'home',
    'safety_stop',
    'safety_release',
    'enable',
    'disable',
    'move_forward',
    'move_backward',
    'move_left',
    'move_right',
    'move_to_target',
    'locate_head',
    'serve_to_mouth',
    'retract_from_mouth',
    'pour_ab',
    'pour_ba',
    'randomize_scene',
    'voice_listen',
    'voice_listen_llm',
    'voice_toggle_continuous',
    'vision_toggle_gesture',
    'vision_toggle_face',
    'llm_cancel',
    'llm_confirm',
})


def resolve_assistive_root() -> Path | None:
    env_root = os.environ.get('REBOTARM_ASSISTIVE_ROOT', '').strip()
    candidates = []
    if env_root:
        candidates.append(Path(env_root).expanduser())
    candidates.append(ROOT)
    candidates.append(Path('/home/syh/project'))
    for path in candidates:
        if (path / 'src/rebotarm_assistive_sim/launch/cup_transfer.launch.py').is_file():
            return path.resolve()
    return None


def find_overhead_camera() -> str:
    by_id = Path('/dev/v4l/by-id')
    if not by_id.is_dir():
        return ''
    for candidate in sorted(by_id.glob('*JYU2C*video-index0')):
        if candidate.exists():
            return str(candidate)
    return ''


def _resolve_calibration_file(project_root: Path, filename: str) -> Path:
    local_path = project_root / 'build' / filename
    if local_path.is_file():
        return local_path
    default_path = project_root / 'config/calibration' / filename
    if default_path.is_file():
        return default_path
    return local_path


def _ensure_user_settings_file(project_root: Path) -> Path:
    settings_path = project_root / 'build/cup-transfer-user-settings.json'
    if not settings_path.is_file():
        default_settings = project_root / 'config/calibration/cup-transfer-user-settings.json'
        if default_settings.is_file():
            try:
                settings_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(default_settings, settings_path)
            except Exception:
                return default_settings
    return settings_path


def build_launch_args(
    project_root: Path,
    *,
    execute_hardware: bool,
    vision_mode: str = 'dual',
    arm_namespace: str = 'rebotarm_web_hardware',
    overhead_cam: str = '',
) -> list[str]:
    settings_file = _ensure_user_settings_file(project_root)
    if not execute_hardware:
        return [
            'execute_hardware:=false',
            'sync_hardware:=false',
            'auto_start:=false',
            'use_rviz:=false',
            'use_moveit:=true',
            'auto_home_after_transfer:=true',
            f'user_settings_file:={settings_file}',
            'user_settings_profile:=sim',
        ]
    profile = 'real_dual' if vision_mode == 'dual' else 'real_overhead'
    ns = arm_namespace.strip('/') or 'rebotarm_web_hardware'
    args = [
        'execute_hardware:=true',
        'sync_hardware:=true',
        f'arm_namespace:={ns}',
        'auto_start:=false',
        'use_rviz:=false',
        'use_moveit:=true',
        f'camera_device:={overhead_cam}',
        f'calibration_file:={_resolve_calibration_file(project_root, "overhead-table-calibration-current.json")}',
        f'aruco_layout_file:={_resolve_calibration_file(project_root, "aruco_table_layout.json")}',
        'grasp_close_margin_m:=0.009',
        'grasp_radial_offset_m:=0.0',
        'allow_soft_cup_grasp:=true',
        'auto_home_after_transfer:=true',
        f'user_settings_file:={settings_file}',
        f'user_settings_profile:={profile}',
    ]
    if vision_mode == 'dual':
        args += [
            'wrist_camera_device:=auto',
            f'wrist_ibvs_calibration_file:={_resolve_calibration_file(project_root, "wrist-ibvs-calibration.json")}',
            'grasp_z_offset_m:=0.045',
            'place_z_offset_m:=0.037',
            'pour_radial_offset_m:=-0.015',
        ]
        steep_cal = _resolve_calibration_file(project_root, 'wrist-ibvs-calibration-45.json')
        if steep_cal.is_file():
            args.append(f'wrist_ibvs_steep_calibration_file:={steep_cal}')
        wrist_ext = _resolve_calibration_file(project_root, 'wrist-camera-extrinsics.json')
        args.append(f'wrist_extrinsics_file:={wrist_ext}')
    return args


def available_port() -> int:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def binary(name: str) -> str | None:
    bundled = RUNTIME / 'usr/bin' / name
    return str(bundled) if bundled.is_file() else shutil.which(name)


def build_pure_3d_rviz_config(project_root: Path) -> dict:
    source = project_root / 'src/rebotarm_assistive_sim/rviz/cup_transfer.rviz'
    config = yaml.safe_load(source.read_text(encoding='utf-8'))
    config['Panels'] = []
    config['Window Geometry'] = {
        'Width': DISPLAY_WIDTH,
        'Height': DISPLAY_HEIGHT,
        'X': 0,
        'Y': 0,
    }
    manager = config.get('Visualization Manager', {})
    if 'Global Options' in manager:
        manager['Global Options']['Frame Rate'] = 30
    return config


class AssistiveSession:
    def __init__(self, bridge, origins, project_root: Path | None = None):
        self.bridge = bridge
        self.origins = tuple(origins)
        self.project_root = project_root if project_root is not None else resolve_assistive_root()
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.processes: list[subprocess.Popen] = []
        self.launch_proc: subprocess.Popen | None = None
        self.rviz_proc: subprocess.Popen | None = None
        self.ros_bridge_proc: subprocess.Popen | None = None
        self.pending_replies: dict[str, tuple[threading.Event, dict]] = {}
        self.status = 'stopped'
        self.error = ''
        self.notice = ''
        self.attached_mode = 'sim'  # 'hardware' | 'sim'
        self.active_domain_id = ASSISTIVE_SIM_DOMAIN_ID
        self.active_arm_namespace = ''
        self.vision_mode = 'dual'
        self.ws_port: int | None = None
        self.password: str | None = None
        self.generation = 0
        self.rviz_ready = False
        self.bridge_ready = False
        self.cup_status = None
        self.arm_status = None
        self.mode_state = None
        self.llm_state = None
        self.voice_state = None
        self.vision_state = None
        self.cameras = {name: {'seq': 0, 'jpeg': b'', 'time': 0.0} for name in CAMERA_NAMES}
        self.logs: deque[str] = deque(maxlen=80)

    def _display_available(self) -> bool:
        return bool(binary('Xvfb') and binary('x11vnc'))

    def shared_connection(self) -> dict:
        try:
            st = self.bridge.state()
        except Exception:
            st = {}
        rt = st.get('runtime', {}) if isinstance(st, dict) else {}
        kind = rt.get('kind', 'fake')
        status = rt.get('status', 'stopped')
        switching_to = rt.get('switching_to')
        namespace = str(rt.get('namespace') or st.get('namespace') or 'rebotarm_web').strip('/')
        domain_id = int(rt.get('domain_id') or 187)
        hw_connected = kind == 'hardware' and status == 'running' and not switching_to
        overhead_cam = find_overhead_camera()
        return {
            'managed': bool(rt.get('managed', False)),
            'kind': kind,
            'status': status,
            'switching_to': switching_to,
            'namespace': namespace,
            'domain_id': domain_id,
            'hardware_connected': hw_connected,
            'overhead_camera': overhead_cam,
            'overhead_camera_found': bool(overhead_cam),
        }

    def _reset_telemetry_locked(self):
        self.cup_status = None
        self.arm_status = None
        self.mode_state = None
        self.llm_state = None
        self.voice_state = None
        self.vision_state = None
        self.cameras = {name: {'seq': 0, 'jpeg': b'', 'time': 0.0} for name in CAMERA_NAMES}

    def camera_frame(self, name: str) -> tuple[int, bytes, bool]:
        if name not in CAMERA_NAMES:
            return 0, b'', False
        with self.lock:
            cam = self.cameras[name]
            age = (time.monotonic() - cam['time']) if cam['time'] else 999.0
            active = self.status == 'running' and bool(cam['jpeg']) and age <= CAMERA_ACTIVE_TTL_SEC
            return cam['seq'], cam['jpeg'], active

    def state(self, credentials: bool = False) -> dict:
        shared = self.shared_connection()
        with self.lock:
            now = time.monotonic()
            project_ready = bool(self.project_root and (self.project_root / 'install/setup.bash').is_file())
            cam_summary = {}
            for name in CAMERA_NAMES:
                cam = self.cameras[name]
                age = (now - cam['time']) if cam['time'] else None
                cam_summary[name] = {
                    'seq': cam['seq'],
                    'active': bool(self.status == 'running' and cam['jpeg'] and age is not None and age <= CAMERA_ACTIVE_TTL_SEC),
                    'age_sec': round(age, 2) if age is not None else None,
                }
            result = {
                'available': project_ready and self._display_available(),
                'project_ready': project_ready,
                'display_available': self._display_available(),
                'project_root': str(self.project_root) if self.project_root else '',
                'domain_id': self.active_domain_id,
                'status': self.status,
                'error': self.error,
                'notice': self.notice,
                'target': 'real' if self.attached_mode == 'hardware' else 'sim',
                'attached_mode': self.attached_mode,
                'arm_namespace': self.active_arm_namespace,
                'vision_mode': self.vision_mode,
                'shared_connection': shared,
                'generation': self.generation,
                'rviz_ready': self.rviz_ready,
                'bridge_ready': self.bridge_ready,
                'width': DISPLAY_WIDTH,
                'height': DISPLAY_HEIGHT,
                'cup_status': self.cup_status,
                'arm_status': self.arm_status,
                'mode_state': self.mode_state,
                'llm_state': self.llm_state,
                'voice_state': self.voice_state,
                'vision_state': self.vision_state,
                'cameras': cam_summary,
                'logs': list(self.logs),
            }
            if credentials and self.status == 'running' and self.rviz_ready:
                result.update(ws_port=self.ws_port, password=self.password)
            return result

    def start(self, vision_mode: str = 'dual', target: str | None = None) -> dict:
        if vision_mode not in ('dual', 'overhead'):
            raise ValueError('相机方案仅支持 dual（双相机）或 overhead（单相机纯顶视）。')
        if target is not None and target not in ('auto', 'sim', 'real'):
            raise ValueError('启动模式参数无效。')

        shared = self.shared_connection()
        if shared['switching_to']:
            raise ValueError('工作台正在切换真机/仿真连接，请等待切换完成后再启动。')

        execute_hardware = False
        domain_id = ASSISTIVE_SIM_DOMAIN_ID
        arm_namespace = ''
        overhead_cam = ''
        notice = ''

        if shared['kind'] == 'hardware':
            if not shared['hardware_connected']:
                raise ValueError('当前工作台目标为真机但尚未连接，请先点击顶部「真机连接」连接一次，全站即可共用真机。')
            overhead_cam = shared['overhead_camera']
            if overhead_cam:
                execute_hardware = True
                domain_id = shared['domain_id']
                arm_namespace = shared['namespace']
            else:
                execute_hardware = False
                domain_id = ASSISTIVE_SIM_DOMAIN_ID
                notice = '已检测到全站真机已连接，但未检测到顶部标定相机（JYU2C），当前自动以仿真场景运行；接好顶部相机后重新启动即可直接共用真机。'

        with self.lock:
            if not self.project_root or not (self.project_root / 'install/setup.bash').is_file():
                raise ValueError('未找到已构建的辅助抓杯项目工作空间（/home/syh/project）。')
            if not self._display_available():
                raise ValueError('三维画面显示依赖尚未安装，请先运行 web/setup_rviz.py。')
            if self.status in ('starting', 'running', 'stopping'):
                return self.state()
            self.stop_event.clear()
            self.status = 'starting'
            self.error = ''
            self.notice = notice
            self.attached_mode = 'hardware' if execute_hardware else 'sim'
            self.active_domain_id = domain_id
            self.active_arm_namespace = arm_namespace
            self.vision_mode = vision_mode
            self.rviz_ready = False
            self.bridge_ready = False
            self._reset_telemetry_locked()
            self.logs.clear()
            self.generation += 1
            self.worker = threading.Thread(
                target=self._run,
                args=(execute_hardware, vision_mode, domain_id, arm_namespace, overhead_cam),
                name='assistive-web-session',
                daemon=True,
            )
            self.worker.start()
            return self.state()

    def _append_log(self, line: str):
        cleaned = line.rstrip()
        if not cleaned:
            return
        with self.lock:
            self.logs.append(cleaned)

    def _spawn(self, args, env, *, stdout=None, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=None):
        proc = subprocess.Popen(
            args,
            env=env,
            cwd=cwd,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        self.processes.append(proc)
        return proc

    def _wait(self, condition, timeout: float, description: str, watched=()):
        until = time.monotonic() + timeout
        while not condition():
            if self.stop_event.wait(0.1):
                raise InterruptedError('辅助系统已停止')
            for proc in watched:
                if proc is not None and proc.poll() is not None:
                    raise RuntimeError(f'{description}失败（进程提前退出）；请查看下方运行日志。')
            if time.monotonic() > until:
                raise RuntimeError(f'{description}超时；请查看下方运行日志。')

    @staticmethod
    def _listening(port: int) -> bool:
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=0.2):
                return True
        except OSError:
            return False

    def _tail_stream(self, stream, logfile):
        try:
            for raw in stream:
                text = raw.decode('utf-8', errors='replace')
                try:
                    logfile.write(text)
                    logfile.flush()
                except Exception:
                    pass
                self._append_log(text)
        except Exception:
            pass

    def _read_bridge_stdout(self, stream):
        try:
            for raw in stream:
                line = raw.decode('utf-8', errors='replace').strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception:
                    continue
                msg_type = msg.get('type')
                if msg_type == 'ready':
                    with self.lock:
                        self.bridge_ready = True
                elif msg_type == 'topic':
                    topic = msg.get('topic')
                    data = msg.get('data')
                    with self.lock:
                        if topic in ('cup_status', 'arm_status', 'mode_state', 'llm_state', 'voice_state', 'vision_state'):
                            setattr(self, topic, data)
                elif msg_type == 'camera':
                    cam_name = msg.get('camera')
                    b64 = msg.get('jpeg_b64')
                    if cam_name in CAMERA_NAMES and isinstance(b64, str) and b64:
                        try:
                            jpeg = base64.b64decode(b64)
                        except Exception:
                            continue
                        with self.lock:
                            slot = self.cameras[cam_name]
                            slot['seq'] += 1
                            slot['jpeg'] = jpeg
                            slot['time'] = time.monotonic()
                elif msg_type == 'reply':
                    req_id = str(msg.get('id', ''))
                    with self.lock:
                        waiter = self.pending_replies.get(req_id)
                    if waiter is not None:
                        event, box = waiter
                        box['success'] = bool(msg.get('success'))
                        box['message'] = str(msg.get('message', ''))
                        event.set()
        except Exception:
            pass

    def _send_bridge_request(self, payload: dict, timeout: float = 12.0) -> dict:
        with self.lock:
            if self.status != 'running' or not self.ros_bridge_proc or self.ros_bridge_proc.poll() is not None:
                raise ValueError('辅助抓杯系统尚未运行，请先启动。')
            if not self.ros_bridge_proc.stdin:
                raise ValueError('ROS 指令通道不可用，请重新启动辅助系统。')
            req_id = secrets.token_hex(8)
            event = threading.Event()
            box: dict = {}
            self.pending_replies[req_id] = (event, box)
            proc = self.ros_bridge_proc
        try:
            line = json.dumps({'id': req_id, **payload}, ensure_ascii=False) + '\n'
            proc.stdin.write(line.encode('utf-8'))
            proc.stdin.flush()
        except Exception as exc:
            with self.lock:
                self.pending_replies.pop(req_id, None)
            raise RuntimeError(f'发送指令失败：{exc}')
        completed = event.wait(timeout=timeout)
        with self.lock:
            self.pending_replies.pop(req_id, None)
        if not completed:
            raise RuntimeError('等待辅助系统响应超时。')
        return {'success': bool(box.get('success')), 'message': str(box.get('message', ''))}

    def trigger_action(self, action: str) -> dict:
        if action not in ALLOWED_ACTIONS:
            raise ValueError(f'不支持的操作：{action}')
        return self._send_bridge_request({'op': 'action', 'action': action}, timeout=15.0)

    def update_parameters(self, params: dict) -> dict:
        if not isinstance(params, dict) or not params or len(params) > 25:
            raise ValueError('参数列表无效。')
        return self._send_bridge_request({'op': 'params', 'params': params}, timeout=8.0)

    def send_prompt(self, text: str) -> dict:
        cleaned = text.strip()
        if not 1 <= len(cleaned) <= 300:
            raise ValueError('请输入 1–300 字的自然语言指令。')
        return self._send_bridge_request({'op': 'prompt', 'text': cleaned}, timeout=6.0)

    @staticmethod
    def _terminate_process_group(proc: subprocess.Popen, *, grace_sec: float = 4.0):
        if proc.poll() is not None:
            return
        try:
            pgid = os.getpgid(proc.pid)
        except Exception:
            pgid = None
        try:
            proc.terminate()
        except Exception:
            pass
        deadline = time.monotonic() + grace_sec
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        if pgid is not None:
            for sig, wait_s in ((signal.SIGTERM, 2.0), (signal.SIGKILL, 1.0)):
                try:
                    os.killpg(pgid, sig)
                except ProcessLookupError:
                    return
                except Exception:
                    break
                end = time.monotonic() + wait_s
                while proc.poll() is None and time.monotonic() < end:
                    time.sleep(0.1)
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass

    def _run(self, execute_hardware: bool, vision_mode: str, domain_id: int, arm_namespace: str, overhead_cam: str):
        failure = ''
        cache = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'rebotarm-studio'
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='rebotarm-assistive-') as temporary, \
                (cache / 'assistive-web.log').open('w', encoding='utf-8') as logfile:
            try:
                directory = Path(temporary)
                display_number = next(
                    n for n in range(120, 220)
                    if not Path(f'/tmp/.X11-unix/X{n}').exists() and not Path(f'/tmp/.X{n}-lock').exists()
                )
                display = f':{display_number}'
                auth = directory / 'Xauthority'
                subprocess.run(
                    ['xauth', '-f', str(auth)],
                    input=f'add {display} . {secrets.token_hex(16)}\n'.encode(),
                    stdout=logfile,
                    stderr=logfile,
                    check=True,
                )
                auth.chmod(0o600)

                base_env = os.environ.copy()
                base_env.update(
                    DISPLAY=display,
                    XAUTHORITY=str(auth),
                    QT_QPA_PLATFORM='xcb',
                    ROS_DOMAIN_ID=str(domain_id),
                    ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
                    ROS_LOCALHOST_ONLY='1',
                    PYTHONUNBUFFERED='1',
                )
                base_env['XDG_RUNTIME_DIR'] = str(directory / 'xdg')
                Path(base_env['XDG_RUNTIME_DIR']).mkdir(mode=0o700)

                project_env = base_env.copy()
                for key in (
                    'AMENT_PREFIX_PATH',
                    'CMAKE_PREFIX_PATH',
                    'COLCON_PREFIX_PATH',
                    'LD_LIBRARY_PATH',
                    'PYTHONPATH',
                    'ROS_PACKAGE_PATH',
                    'CONDA_PREFIX',
                    'CONDA_DEFAULT_ENV',
                    'CONDA_PROMPT_MODIFIER',
                    'CONDA_SHLVL',
                ):
                    project_env.pop(key, None)

                vnc_env = base_env.copy()
                vnc_env['LD_LIBRARY_PATH'] = (
                    str(RUNTIME / 'usr/lib/x86_64-linux-gnu') + os.pathsep + vnc_env.get('LD_LIBRARY_PATH', '')
                )
                vnc_env['PYTHONPATH'] = (
                    str(RUNTIME / 'usr/lib/python3/dist-packages') + os.pathsep + vnc_env.get('PYTHONPATH', '')
                )

                self._append_log(f'[工作台] 正在启动无边框三维显示通道 {display} ({DISPLAY_WIDTH}x{DISPLAY_HEIGHT})…')
                xvfb = self._spawn(
                    [
                        binary('Xvfb'), display,
                        '-screen', '0', f'{DISPLAY_WIDTH}x{DISPLAY_HEIGHT}x24',
                        '-nolisten', 'tcp', '-auth', str(auth), '-noreset',
                    ],
                    vnc_env,
                    stdout=logfile,
                )
                self._wait(lambda: Path(f'/tmp/.X11-unix/X{display_number}').exists(), 8, '虚拟显示启动', watched=(xvfb,))

                self.password = secrets.token_urlsafe(8)[:8]
                password_file = directory / 'vnc.passwd'
                library_path = RUNTIME / 'usr/lib/x86_64-linux-gnu/libvncserver.so.1'
                library = ctypes.CDLL(str(library_path) if library_path.exists() else 'libvncserver.so.1')
                library.rfbEncryptAndStorePasswd.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
                library.rfbEncryptAndStorePasswd.restype = ctypes.c_int
                if library.rfbEncryptAndStorePasswd(self.password.encode(), os.fsencode(password_file)) != 0:
                    raise RuntimeError('VNC 会话认证初始化失败。')
                password_file.chmod(0o600)

                vnc_port, self.ws_port = available_port(), available_port()
                x11vnc = self._spawn(
                    [
                        binary('x11vnc'), '-display', display, '-auth', str(auth),
                        '-localhost', '-rfbport', str(vnc_port), '-rfbauth', str(password_file),
                        '-forever', '-shared', '-noxdamage', '-wait', '16', '-defer', '16', '-quiet',
                    ],
                    vnc_env,
                    stdout=logfile,
                )
                self._wait(lambda: self._listening(vnc_port), 10, 'VNC 显示服务启动', watched=(xvfb, x11vnc))

                ws = self._spawn(
                    [
                        '/usr/bin/python3', '-m', 'websockify',
                        '--auth-plugin', 'ExpectOrigin',
                        '--auth-source', ' '.join(self.origins),
                        f'127.0.0.1:{self.ws_port}',
                        f'127.0.0.1:{vnc_port}',
                    ],
                    vnc_env,
                    stdout=logfile,
                )
                self._wait(lambda: self._listening(self.ws_port), 8, '浏览器显示通道启动', watched=(xvfb, x11vnc, ws))

                pure_rviz_file = directory / 'pure_3d.rviz'
                pure_rviz_file.write_text(
                    yaml.safe_dump(build_pure_3d_rviz_config(self.project_root), sort_keys=False),
                    encoding='utf-8',
                )
                rviz_cmd = (
                    'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"; '
                    'source /opt/ros/jazzy/setup.bash; '
                    'source "$1/install/setup.bash"; '
                    'exec rviz2 --fullscreen -s "" -d "$2"'
                )
                rviz_proc = self._spawn(
                    ['/usr/bin/bash', '-ec', rviz_cmd, '_', str(self.project_root), str(pure_rviz_file)],
                    project_env,
                    stdout=logfile,
                    cwd=str(self.project_root),
                )
                self.rviz_proc = rviz_proc

                launch_args = build_launch_args(
                    self.project_root,
                    execute_hardware=execute_hardware,
                    vision_mode=vision_mode,
                    arm_namespace=arm_namespace,
                    overhead_cam=overhead_cam,
                )
                if execute_hardware:
                    self._append_log(
                        f'[工作台] 直接复用全站真机连接 /{arm_namespace}（ROS 域 {domain_id}，{vision_mode} 相机，顶部相机 {overhead_cam}）…'
                    )
                else:
                    self._append_log(f'[工作台] 正在启动辅助抓杯纯仿真（MuJoCo + MoveIt 2，ROS 域 {domain_id}）…')

                launch_cmd = (
                    'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"; '
                    'unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_SHLVL; '
                    'source /opt/ros/jazzy/setup.bash; '
                    'source "$1/install/setup.bash"; '
                    'export PYTHONPATH="$1/build/cup-physics-deps${PYTHONPATH:+:$PYTHONPATH}"; '
                    'shift; '
                    'exec ros2 launch rebotarm_assistive_sim cup_transfer.launch.py "$@"'
                )
                launch_proc = self._spawn(
                    ['/usr/bin/bash', '-ec', launch_cmd, '_', str(self.project_root), *launch_args],
                    project_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    cwd=str(self.project_root),
                )
                self.launch_proc = launch_proc
                threading.Thread(
                    target=self._tail_stream,
                    args=(launch_proc.stdout, logfile),
                    name='assistive-log-tail',
                    daemon=True,
                ).start()

                bridge_cmd = (
                    'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"; '
                    'unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_SHLVL; '
                    'source /opt/ros/jazzy/setup.bash; '
                    'source "$1/install/setup.bash"; '
                    'exec /usr/bin/python3 "$2"'
                )
                ros_bridge = self._spawn(
                    ['/usr/bin/bash', '-ec', bridge_cmd, '_', str(self.project_root), str(BRIDGE_SCRIPT)],
                    project_env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=logfile,
                    cwd=str(self.project_root),
                )
                self.ros_bridge_proc = ros_bridge
                threading.Thread(
                    target=self._read_bridge_stdout,
                    args=(ros_bridge.stdout,),
                    name='assistive-bridge-read',
                    daemon=True,
                ).start()

                self._wait(
                    lambda: 'RViz' in subprocess.run(
                        ['xwininfo', '-display', display, '-root', '-tree'],
                        env=vnc_env,
                        capture_output=True,
                        text=True,
                    ).stdout,
                    35,
                    '纯三维仿真画面启动',
                    watched=(xvfb, x11vnc, ws, rviz_proc, launch_proc),
                )
                with self.lock:
                    self.rviz_ready = True
                    self.status = 'running'
                self._append_log('[工作台] 辅助抓杯系统已就绪。')

                while not self.stop_event.wait(0.5):
                    if launch_proc.poll() is not None:
                        raise RuntimeError('辅助抓杯后台进程已退出，请点击重新启动或查看日志。')
                    if rviz_proc.poll() is not None:
                        raise RuntimeError('三维仿真渲染进程已退出，请重新启动。')
                    if any(p.poll() is not None for p in (xvfb, x11vnc, ws)):
                        raise RuntimeError('网页三维显示通道已退出，请重新启动。')
            except InterruptedError:
                pass
            except Exception as exc:
                failure = str(exc)
                self._append_log(f'[错误] {failure}')
                print(f'Assistive web: {failure}', flush=True)
            finally:
                with self.lock:
                    for _, (event, box) in list(self.pending_replies.items()):
                        box['success'] = False
                        box['message'] = '辅助系统已停止。'
                        event.set()
                    self.pending_replies.clear()
                if self.launch_proc is not None:
                    self._terminate_process_group(self.launch_proc, grace_sec=5.0)
                if self.rviz_proc is not None:
                    self._terminate_process_group(self.rviz_proc, grace_sec=2.5)
                if self.ros_bridge_proc is not None:
                    self._terminate_process_group(self.ros_bridge_proc, grace_sec=2.0)
                for proc in reversed(self.processes):
                    if proc in (self.launch_proc, self.rviz_proc, self.ros_bridge_proc):
                        continue
                    self._terminate_process_group(proc, grace_sec=2.0)
                self.processes.clear()
                self.launch_proc = None
                self.rviz_proc = None
                self.ros_bridge_proc = None
                with self.lock:
                    self.status, self.error = ('error', failure) if failure else ('stopped', '')
                    self.password = None
                    self.ws_port = None
                    self.rviz_ready = False
                    self.bridge_ready = False
                    self._reset_telemetry_locked()

    def stop(self) -> dict:
        with self.lock:
            if self.status in ('starting', 'running'):
                self.status = 'stopping'
                self.stop_event.set()
            return self.state()

    def close(self):
        self.stop()
        worker = self.worker
        if worker:
            worker.join(timeout=25)
