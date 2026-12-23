"""Manage the rebotarm-assistive cup transfer / pouring / Ollama LLM project inside the web workbench."""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'web/.rviz-runtime'
BRIDGE_SCRIPT = Path(__file__).resolve().with_name('assistive_ros_bridge.py')
ASSISTIVE_DOMAIN_ID = 205
DISPLAY_WIDTH = 1620
DISPLAY_HEIGHT = 900

ALLOWED_ACTIONS = frozenset({
    'replay',
    'home',
    'serve_to_mouth',
    'retract_from_mouth',
    'pour_ab',
    'pour_ba',
    'randomize_scene',
    'safety_stop',
    'safety_release',
    'switch_simulation',
    'connect_hardware_dual',
    'connect_hardware_overhead',
    'llm_cancel',
    'llm_confirm',
})

HARDWARE_ACTIONS = frozenset({'connect_hardware_dual', 'connect_hardware_overhead'})


def resolve_assistive_root() -> Path | None:
    env_root = os.environ.get('REBOTARM_ASSISTIVE_ROOT', '').strip()
    candidates = []
    if env_root:
        candidates.append(Path(env_root).expanduser())
    candidates.append(ROOT)
    candidates.append(Path('/home/syh/project'))
    for path in candidates:
        if (path / 'scripts/start_cup_transfer.sh').is_file() and (path / 'scripts/cup_transfer_launcher.py').is_file():
            return path.resolve()
    return None


def available_port() -> int:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def binary(name: str) -> str | None:
    bundled = RUNTIME / 'usr/bin' / name
    return str(bundled) if bundled.is_file() else shutil.which(name)


class AssistiveSession:
    def __init__(self, bridge, origins, project_root: Path | None = None):
        self.bridge = bridge
        self.origins = tuple(origins)
        self.project_root = project_root if project_root is not None else resolve_assistive_root()
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.processes: list[subprocess.Popen] = []
        self.launcher_proc: subprocess.Popen | None = None
        self.ros_bridge_proc: subprocess.Popen | None = None
        self.pending_replies: dict[str, tuple[threading.Event, dict]] = {}
        self.status = 'stopped'
        self.error = ''
        self.target = 'sim'
        self.vision_mode = 'dual'
        self.ws_port: int | None = None
        self.password: str | None = None
        self.generation = 0
        self.rviz_ready = False
        self.bridge_ready = False
        self.cup_status = None
        self.mode_state = None
        self.llm_state = None
        self.logs: deque[str] = deque(maxlen=80)

    def _display_available(self) -> bool:
        return bool(binary('Xvfb') and binary('x11vnc'))

    def _studio_hardware_active(self) -> bool:
        try:
            state = self.bridge.state()
            runtime = state.get('runtime', {})
            return runtime.get('kind') == 'hardware' and runtime.get('status') in ('starting', 'running')
        except Exception:
            return False

    def state(self, credentials: bool = False) -> dict:
        with self.lock:
            project_ready = bool(self.project_root and (self.project_root / 'install/setup.bash').is_file())
            result = {
                'available': project_ready and self._display_available(),
                'project_ready': project_ready,
                'display_available': self._display_available(),
                'project_root': str(self.project_root) if self.project_root else '',
                'domain_id': ASSISTIVE_DOMAIN_ID,
                'status': self.status,
                'error': self.error,
                'target': self.target,
                'vision_mode': self.vision_mode,
                'generation': self.generation,
                'rviz_ready': self.rviz_ready,
                'bridge_ready': self.bridge_ready,
                'width': DISPLAY_WIDTH,
                'height': DISPLAY_HEIGHT,
                'cup_status': self.cup_status,
                'mode_state': self.mode_state,
                'llm_state': self.llm_state,
                'logs': list(self.logs),
            }
            if credentials and self.status == 'running' and self.rviz_ready:
                result.update(ws_port=self.ws_port, password=self.password)
            return result

    def start(self, target: str = 'sim', vision_mode: str = 'dual') -> dict:
        if target not in ('sim', 'real'):
            raise ValueError('启动目标仅支持 sim（纯仿真）或 real（真机优先）。')
        if vision_mode not in ('dual', 'overhead'):
            raise ValueError('视觉模式仅支持 dual（双相机）或 overhead（纯顶视）。')
        if target == 'real' and self._studio_hardware_active():
            raise ValueError('工作台「真机连接」正在占用机械臂，请先断开后再启动辅助系统真机模式。')
        with self.lock:
            if not self.project_root or not (self.project_root / 'install/setup.bash').is_file():
                raise ValueError('未找到已构建的辅助抓杯项目工作空间（/home/syh/project）。')
            if not self._display_available():
                raise ValueError('RViz 网页显示依赖尚未安装，请先运行 web/setup_rviz.py。')
            if self.status in ('starting', 'running', 'stopping'):
                return self.state()
            self.stop_event.clear()
            self.status = 'starting'
            self.error = ''
            self.target = target
            self.vision_mode = vision_mode
            self.rviz_ready = False
            self.bridge_ready = False
            self.cup_status = None
            self.mode_state = None
            self.llm_state = None
            self.logs.clear()
            self.generation += 1
            self.worker = threading.Thread(
                target=self._run,
                args=(target, vision_mode),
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
                        if topic == 'cup_status':
                            self.cup_status = data
                        elif topic == 'mode_state':
                            self.mode_state = data
                        elif topic == 'llm_state':
                            self.llm_state = data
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

    def _send_bridge_request(self, payload: dict, timeout: float = 10.0) -> dict:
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
            raise RuntimeError('等待辅助系统响应超时，请查看 RViz 面板状态。')
        return {'success': bool(box.get('success')), 'message': str(box.get('message', ''))}

    def trigger_action(self, action: str) -> dict:
        if action not in ALLOWED_ACTIONS:
            raise ValueError(f'不支持的操作：{action}')
        if action in HARDWARE_ACTIONS and self._studio_hardware_active():
            raise ValueError('工作台「真机连接」正在占用机械臂，请先断开后再切换辅助系统真机模式。')
        return self._send_bridge_request({'op': 'action', 'action': action}, timeout=10.0)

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
        # First send SIGTERM directly to the launcher so its cleanup handler terminates ROS children cleanly.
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

    def _run(self, target: str, vision_mode: str):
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
                    ROS_DOMAIN_ID=str(ASSISTIVE_DOMAIN_ID),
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

                self._append_log(f'[工作台] 正在启动虚拟显示 {display} ({DISPLAY_WIDTH}x{DISPLAY_HEIGHT})…')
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

                self._append_log(f'[工作台] 正在启动辅助抓杯项目 ({target} / {vision_mode}，ROS 域 {ASSISTIVE_DOMAIN_ID})…')
                launcher = self._spawn(
                    [
                        '/usr/bin/bash',
                        str(self.project_root / 'scripts/start_cup_transfer.sh'),
                        '--mode', vision_mode,
                        f'--{target}',
                    ],
                    project_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    cwd=str(self.project_root),
                )
                self.launcher_proc = launcher
                threading.Thread(
                    target=self._tail_stream,
                    args=(launcher.stdout, logfile),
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
                    40,
                    '辅助抓杯 RViz 窗口启动',
                    watched=(xvfb, x11vnc, ws, launcher),
                )
                with self.lock:
                    self.rviz_ready = True
                    self.status = 'running'
                self._append_log('[工作台] 辅助抓杯 RViz 窗口与网页控制已就绪。')

                while not self.stop_event.wait(0.5):
                    if launcher.poll() is not None:
                        raise RuntimeError('辅助抓杯系统进程已退出，请点击重新启动或查看日志。')
                    if any(p.poll() is not None for p in (xvfb, x11vnc, ws)):
                        raise RuntimeError('网页 RViz 显示通道已退出，请重新启动。')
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
                if self.launcher_proc is not None:
                    self._terminate_process_group(self.launcher_proc, grace_sec=6.0)
                if self.ros_bridge_proc is not None:
                    self._terminate_process_group(self.ros_bridge_proc, grace_sec=2.0)
                for proc in reversed(self.processes):
                    if proc is self.launcher_proc or proc is self.ros_bridge_proc:
                        continue
                    self._terminate_process_group(proc, grace_sec=2.0)
                self.processes.clear()
                self.launcher_proc = None
                self.ros_bridge_proc = None
                with self.lock:
                    self.status, self.error = ('error', failure) if failure else ('stopped', '')
                    self.password = None
                    self.ws_port = None
                    self.rviz_ready = False
                    self.bridge_ready = False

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
