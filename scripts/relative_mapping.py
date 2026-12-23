"""Joint-space clutch. Positions are signed radians, gripper is a motor angle."""
import math
import leader_gripper as grip
from leader_preview import limits

BOUNDS = limits()[:6]


class RelativeMapping:
    def __init__(self, scale, calibration):
        if not 0 < scale <= 1:
            raise ValueError('运动比例须大于 0 且不超过 1')
        self.scale = scale
        self.calibration = calibration

    def engage(self, leader, follower, jaw):
        if len(leader) != 7 or len(follower) != 6 or not all(
                math.isfinite(v) for v in (*leader, *follower, jaw)):
            raise ValueError('接管数据无效')
        self.previous = list(leader[:6])
        self.target = list(follower)
        self.jaw = jaw
        self.jaw_error = grip.goal(leader[6], self.calibration) - jaw
        self.matched = abs(self.jaw_error) <= .08

    def update(self, leader):
        if len(leader) != 7 or not all(map(math.isfinite, leader)):
            raise ValueError('主臂读数无效')
        changes = [math.remainder(q-p, math.tau) for q,p in zip(leader[:6], self.previous)]
        if max(map(abs, changes)) > math.radians(35):
            raise ValueError('主臂读数跳变，停止跟随')
        self.previous = list(leader[:6])
        # Saturate the target, not the leader: reversing at a stop works immediately.
        for i, (d, (lo, hi)) in enumerate(zip(changes, BOUNDS)):
            self.target[i] = min(hi, max(lo, self.target[i] + self.scale*d))
        error = grip.goal(leader[6], self.calibration) - self.jaw
        if abs(error) <= .08 or error*self.jaw_error <= 0:
            self.matched = True
        self.jaw_error = error
        return list(self.target)

    def hint(self):
        if self.matched:
            return '夹爪跟随中'
        close, opened = self.calibration
        ratio = (self.jaw-grip.CLOSED)/(grip.OPEN-grip.CLOSED)
        return f'夹爪保持，慢慢将手柄移到 {math.degrees(close + ratio*(opened-close)):.1f}° 接管'
