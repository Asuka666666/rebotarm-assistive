"""Map the two measured handle endpoints to bounded B601 DM MIT targets."""
import math
import statistics
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[1] / 'src/rebotarm_bringup/config/rebotarm_hardware.yaml'
LIMITS = yaml.safe_load(CONFIG.read_text())['models']['dm']['overrides']['gripper']['position_limits']
OPEN = float(LIMITS['max_open'])
# Teleoperation only, DM bridge 00000000050C, motor 7. On 2026-12-22
# 45 disabled feedback samples at manual fingertip contact read +2.7159147.
# Re-measure after any encoder zero or finger mounting change.
CLOSED = 2.715914726257324
KP = 4.
KD = .18
SPEED = 2.0   # motor rad/s
CONTACT = .35  # feedback threshold, not a guaranteed torque limit


HANDLE_FILE = Path(__file__).with_name('leader_handle.yaml')


def calibration(read, recalibrate=False):
    if recalibrate:
        points = endpoints(read)
        values = dict(zip(('closed_deg', 'open_deg'), map(math.degrees, points)))
        temp = HANDLE_FILE.with_suffix('.yaml.tmp')
        temp.write_text(yaml.safe_dump(values))
        temp.replace(HANDLE_FILE)
        return points
    values = yaml.safe_load(HANDLE_FILE.read_text())
    closed, opened = (float(values[k]) for k in ('closed_deg', 'open_deg'))
    if not all(math.isfinite(v) for v in (closed, opened)) or not 5 <= abs(opened-closed) <= 175:
        raise ValueError('手柄标定参数无效，请用 --recalibrate 重新标定')
    print(f'已加载手柄标定：闭合 {closed:.1f}°，张开 {opened:.1f}°')
    return math.radians(closed), math.radians(opened)


def endpoints(read):
    points = []
    for pose in ('捏到底（闭合）', '完全松开（张开）'):
        input(f'只操作主臂手柄：{pose}，保持不动并按回车。')
        samples = [read(fresh=True)[0][6] for _ in range(6)]
        if max(samples) - min(samples) > math.radians(2):
            raise ValueError('手柄尚未稳定，请重新标定')
        points.append(statistics.median(samples))
    span = points[1] - points[0]
    if not math.radians(5) <= abs(span) <= math.radians(175):
        raise ValueError('手柄行程无效，取消启动')
    print(f'手柄闭合 {math.degrees(points[0]):.1f}°，张开 {math.degrees(points[1]):.1f}°')
    return tuple(points)


def validate(state):
    if not (OPEN-.05 <= state.pos <= CLOSED+.05 and math.isfinite(state.torq)
            and math.isfinite(state.vel)):
        raise ValueError('夹爪反馈异常')


def goal(handle, endpoints):
    closed, opened = endpoints
    if not math.isfinite(handle):
        raise ValueError('手柄反馈异常')
    ratio = max(0., min(1., (handle-closed)/(opened-closed)))
    # Ignore sub-degree variation near the demonstrated closed stop.
    if ratio <= min(.01, math.radians(.5)/abs(opened-closed)):
        return CLOSED
    return CLOSED + (OPEN-CLOSED)*ratio


def step(handle, calibration, state, previous, dt):
    validate(state)
    target = goal(handle, calibration)
    gap = target - state.pos
    if abs(gap) < .012:
        target = state.pos
    elif abs(state.torq) >= CONTACT and gap * (previous-state.pos) > 0:
        target = state.pos
    # Bound the spring component of the MIT command even on contact.
    error = min(.075, max(-.075, target-state.pos))
    change = SPEED * min(dt, .04)
    cmd = previous + max(-change, min(change, state.pos + error - previous))
    cmd = min(state.pos+.075, max(state.pos-.075, cmd))
    return min(CLOSED, max(OPEN, cmd))


def send(motor, position):
    motor.send_mit(position, 0., KP, KD, 0.)
