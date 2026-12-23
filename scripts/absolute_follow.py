"""Compare live absolute targets to DM feedback. By default only read feedback."""
import argparse
from collections import deque
import math
import os
from pathlib import Path
import select
import subprocess
import sys
import termios
import time
import tty

from leader_preview import INPUT_NAMES, INPUT_TOPIC, RELATIVE_TOPIC, limits
from relative_mapping import RelativeMapping
import leader_gripper as grip

DM = Path('/dev/serial/by-id/usb-HDSC_CDC_Device_00000000050C-if00')
MAX_LEAD = math.radians(3)  # bound outstanding travel without aborting follow
SPEED = math.radians(3)
FOLLOW_SPEED = math.radians(30)
BOUNDS = limits()[:6]


def check(target, actual):
    if len(target) != 6 or len(actual) != 6:
        raise ValueError('Missing axis')
    for q, f, (lo, hi) in zip(target, actual, BOUNDS):
        if not (lo <= q <= hi and lo - .01 <= f <= hi + .01):
            raise ValueError('Invalid angle or outside joint limits')
    return [q - f for q, f in zip(target, actual)]


def next_command(target, actual, last, dt, speed=SPEED):
    """Synchronized slew to fixed absolute targets, independent of initial mismatch."""
    check(target, actual)
    if not 0 < dt <= .15:
        raise ValueError('Stale sample')
    if len(last) != 6:
        raise ValueError('Missing previous command')
    if not all(math.isfinite(c) for c in last):
        raise ValueError('Invalid previous command')
    diff = [q-c for q, c in zip(target, last)]
    distance = max(map(abs, diff))
    step = speed * min(dt, .04)
    if distance <= step:
        return list(target)
    return [c + d*step/distance for c, d in zip(last, diff)]


class Ramp:
    """Keep the absolute target, but limit how far commands run ahead of feedback."""
    def __init__(self):
        self.velocity = [0.] * 6
        self.speed = SPEED
        self.limited = []

    def step(self, target, actual, last, dt):
        # Synchronize the initial approach. After alignment each axis responds
        # independently so a large base turn does not delay a small wrist move.
        desired = next_command(target, actual, last, dt, self.speed)
        if max(abs(t-a) for t, a in zip(target, actual)) < math.radians(1):
            self.speed = FOLLOW_SPEED
        following = self.speed == FOLLOW_SPEED
        dt = min(dt, .04)
        accel = self.speed / (.22 if following else .5)
        dv = accel * dt
        out = []
        self.limited = []
        for i, (goal, prev, measured) in enumerate(zip(target, last, actual)):
            error = goal - prev
            cap = self.speed if following else abs(desired[i] - prev) / dt
            # Discrete braking distance plus a proportional near-target region
            # to attenuate encoder noise without adding a queue of stale targets.
            braking = math.sqrt(dv*dv + 2*accel*abs(error)) - dv
            wanted = math.copysign(min(cap, braking, 15*abs(error)), error)
            v = self.velocity[i]
            v += max(-dv, min(dv, wanted - v))
            move = v * dt
            if move * error <= 0:
                move = 0.
            elif abs(move) > abs(error):
                move = error
            lead = prev - measured
            if move * lead > 0:
                room = max(0., MAX_LEAD - abs(lead))
                allowed = min(room, room * dt * 24)
                if abs(move) > allowed:
                    self.limited.append(i + 1)
                    move = math.copysign(allowed, move)
            # Never apply the feedback limiter to motion reducing the lead.
            self.velocity[i] = move / dt
            out.append(prev + move)
        return out


def check_running(states):
    for i, s in enumerate(states[:6], 1):
        if s.status_code != 1 or not math.isfinite(s.vel):
            raise RuntimeError(f'J{i} 状态码 {s.status_code}，速度 {math.degrees(s.vel):.2f}°/秒')


def release_supported(motors, ctrl):
    """Explicit operator recovery when the previous terminal has exited."""
    if not sys.stdin.isatty():
        raise RuntimeError('需要现场终端')
    print('本窗口仅用于失能，不会启动跟随。失能后机械臂会失去支撑。')
    if input('确认从臂已稳固支撑、无人处于下落范围后，输入 RELEASE 回车失能，其他输入取消：') != 'RELEASE':
        return
    for i, motor in enumerate(motors[:6], 1):
        try:
            motor.disable()
        except Exception as exc:
            print(f'J{i} 失能失败：{exc}', flush=True)
    for _ in range(3):
        for motor in motors[:6]:
            motor.request_feedback()
        time.sleep(.03)
        ctrl.poll_feedback_once()
    codes = [m.get_state() for m in motors[:6]]
    if any(s is None or s.status_code != 0 for s in codes):
        raise RuntimeError('未确认六轴全部失能，请保持支撑并检查硬件。')
    print('六轴反馈均为失能。夹爪状态未修改。')


def sample(node, received, ctrl, motors, *, fresh=False, topic=INPUT_TOPIC):
    import rclpy
    # After a terminal prompt, discard queued data and wait for a new scan.
    cutoff = node.get_clock().now().nanoseconds if fresh else 0
    deadline = time.monotonic() + (.8 if fresh else .1)
    received.clear()
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=max(0., deadline-time.monotonic()))
        if received:
            msg = received.pop()
            stamp = msg.header.stamp
            if stamp.sec * 10**9 + stamp.nanosec >= cutoff:
                break
    else:
        raise RuntimeError('主臂数据超时，已停止跟随。请检查 RViz 和主臂串口。')
    if node.count_publishers(topic) != 1:
        raise RuntimeError('需要且只能有一个主臂数据源')
    if list(msg.name) != INPUT_NAMES or len(msg.position) != 7:
        raise ValueError('Wrong leader joint order')
    for motor in motors:
        motor.request_feedback()
    time.sleep(.008)
    ctrl.poll_feedback_once()
    states = [m.get_state() for m in motors]
    if any(s is None or s.can_id != i or s.arbitration_id != 16+i or
           s.status_code not in (0, 1) or not math.isfinite(s.vel)
           for i, s in enumerate(states, 1)):
        raise RuntimeError('Missing or faulty DM feedback')
    stamp = msg.header.stamp
    if not 0 <= node.get_clock().now().nanoseconds - stamp.sec*10**9 - stamp.nanosec < 150000000:
        raise RuntimeError('Stale leader')
    q = list(msg.position)
    if not math.isfinite(q[6]):
        raise RuntimeError('主臂手柄反馈异常')
    grip.validate(states[6])
    actual = [s.pos for s in states[:6]]
    if topic == RELATIVE_TOPIC:
        if not all(map(math.isfinite, q)):
            raise RuntimeError('主臂角度无效')
        check([min(hi, max(lo, x)) for x,(lo,hi) in zip(actual, BOUNDS)], actual)
        return q, states, None
    return q, states, check(q[:6], actual)


class FollowKeys:
    """Terminal focus reports never start motion. Key repeats can only pause."""
    def __init__(self, fd):
        self.fd = fd
        self.last_space = -math.inf
        self.focused = True

    def poll(self, running):
        if not select.select([self.fd], [], [], 0)[0]:
            return None
        keys = os.read(self.fd, 128)
        if not keys:
            raise RuntimeError('终端已断开')
        if b'\x1b[O' in keys:
            self.focused = keys.rfind(b'\x1b[I') > keys.rfind(b'\x1b[O')
            return 'pause'
        if b'\x1b[I' in keys:
            self.focused = True
            return None
        if keys.lower() == b'c':
            return 'pause'
        if keys.lower() == b'q':
            return 'stop'
        if keys.strip(b' '):
            return 'pause'
        now = time.monotonic()
        quiet = now - self.last_space > .25
        self.last_space = now
        if running:
            return 'pause'
        if self.focused and quiet and keys == b' ':
            return 'start'
        return None


def trial(read, motors, scale=None, recalibrate=False):
    """Toggle following with space. Q ends the session."""
    import motorbridge as mb
    if not sys.stdin.isatty():
        raise RuntimeError('Local terminal required')
    mode = '绝对跟随' if scale is None else f'相对跟随 ×{scale:g}'
    print(f'六轴{mode} + 夹爪。清空工作区，确认硬件急停可用。轻按空格启动，再按暂停或继续。')
    print('按 Q 结束，托稳机械臂后按大写 D 失能。手指远离从臂夹爪。')
    print('仅限空载，未接入碰撞检查。不要同时运行其他从臂驱动。')
    calibration = grip.calibration(read, recalibrate)
    relative = RelativeMapping(scale, calibration) if scale is not None else None
    if relative:
        print('主臂摆在舒适姿态即可。空格接管，C 或空格暂停，调整主臂后再按空格重新接管。')
        print('夹爪在手柄匹配实测开度后接管。RViz 仍显示主臂绝对预览。')
    else:
        print('启动后夹爪会随手柄开合。先将主臂摆到接近从臂的姿态，尽量减少初始偏差。')
    if input('确认现场安全后输入 GO 并回车，其他输入退出：').strip() != 'GO':
        return
    print('轻按一次空格开始，松键仍会跟随。跟随最高 30°/秒。')
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    enabled = []
    history = deque(maxlen=30)
    ramp = Ramp()
    try:
        tty.setcbreak(fd)
        termios.tcflush(fd, termios.TCIFLUSH)
        keys = FollowKeys(fd)
        # stdout may be redirected through tee. Send focus tracking to the TTY.
        os.write(fd, b'\x1b[?1004h')
        while True:
            action = keys.poll(False)
            if action == 'stop':
                return
            if action == 'start':
                break
            time.sleep(.01)
        q, states, _ = read(fresh=True)
        active = states[0].status_code
        if active not in (0, 1) or any(s.status_code != active or abs(s.vel) > .05 for s in states[:6]):
            raise RuntimeError('六轴须静止且使能状态一致')
        print("检查电机模式，按空格可取消启动。", flush=True)
        for motor in motors[:6]:
            if not active:
                motor.ensure_mode(mb.Mode.POS_VEL, 500)
            if motor.damiao_get_param_u32(mb.RID_CTRL_MODE, 100) != mb.MODE_POS_VEL:
                raise RuntimeError('位置速度模式确认失败')
        jaw = motors[6]
        if abs(states[6].vel) > .05 or abs(states[6].torq) >= grip.CONTACT:
            raise RuntimeError('夹爪未静止或受力，请确认空载')
        if jaw.damiao_get_param_u32(mb.RID_CTRL_MODE, 100) != mb.MODE_MIT:
            if states[6].status_code:
                jaw.disable()
                time.sleep(.05)
            jaw.ensure_mode(mb.Mode.MIT, 500)
            if jaw.damiao_get_param_u32(mb.RID_CTRL_MODE, 100) != mb.MODE_MIT:
                raise RuntimeError('夹爪 MIT 模式确认失败')
        q, states, _ = read(fresh=True)
        if any(s.status_code != active or abs(s.vel) > .05 for s in states[:6]):
            raise RuntimeError('准备期间从臂状态变化')
        if keys.poll(True) or not keys.focused:
            print('取消启动。')
            return
        last = [s.pos for s in states[:6]]
        for motor, pos in zip(motors[:6], last):
            enabled.append(motor)
            if not active:
                motor.enable()
            motor.send_pos_vel(pos, SPEED)
        jaw_last = min(grip.CLOSED, max(grip.OPEN, states[6].pos))
        enabled.append(jaw)
        if not states[6].status_code:
            jaw.enable()
        grip.send(jaw, jaw_last)
        if relative:
            relative.engage(q, last, jaw_last)
            ramp.speed = FOLLOW_SPEED
            print(relative.hint())
        last_time = time.monotonic()
        paused = False
        print('跟随中，空格暂停，Q 结束。')
        report = last_time
        while True:
            q, states, _ = read()
            now = time.monotonic()
            action = keys.poll(not paused)
            if action == 'stop':
                break
            history.append((now, list(last), [s.pos for s in states[:6]], [s.vel for s in states[:6]]))
            check_running(states)
            if states[6].status_code != 1:
                raise RuntimeError('夹爪未使能')
            if action == 'pause' and not paused:
                paused = True
                last = [s.pos for s in states[:6]]
                for motor, pos in zip(enabled[:6], last):
                    motor.send_pos_vel(pos, SPEED)
                jaw_last = min(grip.CLOSED, max(grip.OPEN, states[6].pos))
                grip.send(jaw, jaw_last)
                print('已暂停，电机仍使能。轻按空格重新接管，Q 结束。')
            if paused:
                if action == 'start':
                    last = [s.pos for s in states[:6]]
                    jaw_last = min(grip.CLOSED, max(grip.OPEN, states[6].pos))
                    ramp = Ramp()
                    last_time = now
                    paused = False
                    if relative:
                        relative.engage(q, last, jaw_last)
                        ramp.speed = FOLLOW_SPEED
                        print('已重新记录主从参考姿态。', relative.hint())
                    else:
                        print('已恢复，将从当前姿态重新对齐。')
                continue
            if relative:
                was_matched = relative.matched
                q[:6] = relative.update(q)
                if relative.matched and not was_matched:
                    print('夹爪已接管。')
            if now - report >= .5:
                gap = max(abs(qi-s.pos) for qi, s in zip(q[:6], states[:6]))
                phase = '对齐' if ramp.speed == SPEED else '跟随'
                slow = '，等待反馈 ' + ','.join(f'J{i}' for i in ramp.limited) if ramp.limited else ''
                if relative and not relative.matched:
                    slow += '，' + relative.hint()
                displayed_goal = jaw_last if relative and not relative.matched else grip.goal(q[6], calibration)
                print(f'{phase}中，最大目标偏差 {math.degrees(gap):.1f}°{slow}，'
                      f'夹爪目标/实测 {displayed_goal:.2f}/{states[6].pos:.2f} rad', flush=True)
                report = now
            if not relative or relative.matched:
                jaw_last = grip.step(q[6], calibration, states[6], jaw_last, now-last_time)
            last = ramp.step(q[:6], [s.pos for s in states[:6]], last, now-last_time)
            last_time = now
            for motor, pos in zip(enabled[:6], last):
                motor.send_pos_vel(pos, ramp.speed)
            grip.send(jaw, jaw_last)
    except Exception as exc:
        print(f'跟随中止：{exc}', flush=True)
        for stamp, command, measured, velocity in history:
            print(f'{stamp:.3f} 上次指令/反馈/速度 (°、°/s)', *(
                [round(math.degrees(x), 3) for x in row] for row in (command, measured, velocity)))
        raise
    finally:
        try:
            if enabled:
                # No new moving targets. Never go home on exit or disable under load.
                print('已停止更新目标。请托稳机械臂，按大写 D 失能。')
                termios.tcflush(fd, termios.TCIFLUSH)
                while True:
                    try:
                        key = os.read(fd, 1)
                        if key == b'D':
                            break
                        if not key:
                            raise RuntimeError('终端断开，请用硬件急停')
                    except KeyboardInterrupt:
                        print('请托稳后按大写 D 失能。')
                for motor in enabled:
                    try:
                        motor.disable()
                    except Exception as exc:
                        print('失能失败，请使用硬件急停', exc, file=sys.stderr)
        finally:
            try:
                os.write(fd, b'\x1b[?1004l')
            finally:
                termios.tcsetattr(fd, termios.TCSANOW, old)


def main():
    import rclpy
    import motorbridge as mb
    from sensor_msgs.msg import JointState
    p = argparse.ArgumentParser(description=__doc__)
    opts = p.add_mutually_exclusive_group()
    opts.add_argument('--release-supported', action='store_true')
    opts.add_argument('--watch', action='store_true')
    opts.add_argument('--follow', action='store_true', help='physical J1-J6 + gripper, tap space to toggle')
    opts.add_argument('--relative', action='store_true', help='joint clutch with handle pickup')
    p.add_argument('--recalibrate', action='store_true', help='measure and save handle endpoints')
    p.add_argument('--scale', type=float, default=.5)
    args = p.parse_args()
    if not 0 < args.scale <= 1:
        p.error('scale must be in (0, 1]')
    topic = RELATIVE_TOPIC if args.relative else INPUT_TOPIC
    path = str(DM.resolve(strict=True))
    if not path.startswith('/dev/ttyACM') or subprocess.run(['fuser', '-s', path]).returncode != 1:
        sys.exit('Check DM port and close other drivers')
    rclpy.init(args=[])
    node = rclpy.create_node('absolute_alignment')
    received = []
    node.create_subscription(JointState, topic, received.append, 1)
    ctrl = mb.Controller.from_dm_serial(path, 921600)
    try:
        motors = [ctrl.add_damiao_motor(i, 16+i, '4340P' if i < 4 else '4310') for i in range(1, 8)]
        if args.release_supported:
            release_supported(motors, ctrl)
            return
        for _ in range(25):
            rclpy.spin_once(node, timeout_sec=.1)
            if received:
                break
        def read(*, fresh=False):
            return sample(node, received, ctrl, motors, fresh=fresh, topic=topic)
        mode = motors[0].damiao_get_param_u32(mb.RID_CTRL_MODE, 150)
        print('J1 CTRL_MODE:', mode)
        while True:
            q, states, errors = read(fresh=True)
            if args.relative:
                print('从臂当前六轴角度 (°)', [round(math.degrees(s.pos),2) for s in states[:6]])
                break
            print('目标 / 实测 / 目标减实测 (°)')
            for i, e in enumerate(errors):
                print(f'J{i+1} {math.degrees(q[i]):7.2f} {math.degrees(states[i].pos):7.2f} '
                      f'{math.degrees(e):+7.2f}', '')
            print('六轴状态码', [s.status_code for s in states[:6]], '速度', [round(s.vel,3) for s in states[:6]])
            print(f'夹爪电机 {states[6].pos:.4f} rad，主臂手柄 {math.degrees(q[6]):.1f}°', flush=True)
            if not args.watch:
                break
            time.sleep(.2)
        if not args.relative:
            print(f'当前目标静止时，理论最短过渡时间 {max(map(abs, errors))/SPEED:.1f} 秒')
        if args.follow or args.relative:
            if all(s.status_code == 1 for s in states[:6]):
                print("六轴已使能。只接管静止的位置速度模式，不重复使能。")
            trial(read, motors, args.scale if args.relative else None, args.recalibrate)
    finally:
        ctrl.close_bus()
        ctrl.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
