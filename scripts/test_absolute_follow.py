import math
import unittest

from absolute_follow import next_command, FollowKeys, SPEED
from leader_preview import absolute_positions, REFERENCE_DEG, limits


class AbsoluteFollowTests(unittest.TestCase):
    def test_large_start_error_is_slewed(self):
        target = [-1.3, -1., -2., .4, .1, -.5]
        for start in [[0.] * 6, [.07, -.0257, .0036, -.0048, -.0006, -.0185]]:
            last = start
            for _ in range(1400):
                command = next_command(target, last, last, 1/30)
                for x, y, z in zip(last, command, target):
                    self.assertLessEqual(abs(x-y), SPEED/30 + 1e-10)
                    self.assertLessEqual(abs(y-z), abs(x-z))
                last = command
            self.assertEqual(last, target)

    def test_fixed_zero(self):
        r = list(REFERENCE_DEG)
        r[0] += 45
        first = absolute_positions(r, limits())
        absolute_positions(REFERENCE_DEG, limits())
        self.assertEqual(first, absolute_positions(r, limits()))
        self.assertAlmostEqual(first[0], -math.pi/4)

    def test_faults(self):
        zero = [0.] * 6
        for target, last, dt in [([math.nan]*6, zero, .03), (zero, zero, .2),
                                 (zero, [math.nan]*6, .03), ([4.]*6, zero, .03)]:
            with self.assertRaises(ValueError):
                next_command(target, zero, last, dt)
    def test_keys(self):
        import os
        from unittest.mock import patch
        fd, write = os.pipe()
        self.addCleanup(os.close, fd)
        self.addCleanup(os.close, write)
        keys = FollowKeys(fd)
        def poll(data, running):
            os.write(write, data)
            return keys.poll(running)
        with patch('absolute_follow.time.monotonic', return_value=1.) as clock:
            self.assertEqual(poll(b' ', False), 'start')
            self.assertIsNone(keys.poll(True))
            self.assertEqual(poll(b' ', True), 'pause')
            self.assertIsNone(poll(b' ', False))
            clock.return_value = 2.
            self.assertEqual(poll(b' ', False), 'start')
            self.assertEqual(poll(b'\x1b[O', True), 'pause')
            self.assertIsNone(poll(b'\x1b[I', False))
            self.assertEqual(poll(b'q', False), 'stop')

    def test_ramp_and_j6_feedback(self):
        from absolute_follow import Ramp, check_running
        from types import SimpleNamespace
        ramp = Ramp()
        last = [0.] * 6
        q = [.2, -.15, -.01, .04, -.12, .3]
        for i in range(1000):
            cmd = ramp.step(q, last, last, 1/30)
            for j, (x,y,z) in enumerate(zip(last,cmd,q)):
                cap = ramp.speed
                self.assertLessEqual(abs(y-x), cap/30 + 1e-10)
                self.assertLessEqual(abs(z-y), abs(z-x))
                if not i:
                    self.assertLessEqual(abs(y-x),2*cap/900+1e-10)
            last = cmd
        self.assertLess(max(abs(x-y) for x,y in zip(last,q)),1e-5)
        feedback = [SimpleNamespace(status_code=1,vel=0.) for _ in range(6)]
        feedback[5].vel = math.radians(11.33)
        check_running(feedback)
        self.assertAlmostEqual(math.degrees(ramp.speed), 30)
        feedback[5].status_code = 9
        with self.assertRaisesRegex(RuntimeError,'J6'):
            check_running(feedback)

    def test_j4_lag_recovers_without_restart(self):
        from absolute_follow import Ramp
        ramp = Ramp()
        last, actual = [0.] * 6, [0.] * 6
        target = [0., 0., 0., -.5, 0., 0.]
        last[3] = math.radians(-8.634)
        actual[3] = math.radians(-6.59)
        for _ in range(120):
            last = ramp.step(target, actual, last, 1/30)
            self.assertLessEqual(abs(last[3]-actual[3]), math.radians(3)+1e-10)
        self.assertIn(4, ramp.limited)
        self.assertLess(ramp.step(target, last, last, 1/30)[3], last[3])
        ramp.step([0.]*6, actual, last, 1/30)  # brake for one frame on reversal
        self.assertGreater(ramp.step([0.]*6, actual, last, 1/30)[3], last[3])

    def test_wrist_independent_and_bounded(self):
        from absolute_follow import Ramp, MAX_LEAD
        ramp = Ramp()
        last = [0.] * 6
        ramp.step(last, last, last, 1/30)
        for _ in range(90):
            q = [1.,0.,0.,.1,0.,0.]
            actual = last.copy()
            actual[0] = 0.
            last = ramp.step(q, actual, last, 1/30)
            self.assertLessEqual(last[0], MAX_LEAD + 1e-12)
        self.assertAlmostEqual(last[3], .1)

    def test_handle_mapping(self):
        import leader_gripper as g
        from types import SimpleNamespace
        for ends in ((-.4, .2), (.5, -.2)):
            self.assertAlmostEqual(g.goal(ends[0], ends), g.CLOSED)
            self.assertAlmostEqual(g.goal(ends[1], ends), g.OPEN)
            state = SimpleNamespace(pos=0., vel=0., torq=0.)
            for h in ends[::-1]:
                for _ in range(120):
                    c = g.step(h, ends, state, state.pos, .025)
                    self.assertTrue(g.OPEN <= c <= g.CLOSED)
                    self.assertLessEqual(abs(c-state.pos), .050001)
                    state.pos = c
                self.assertAlmostEqual(state.pos, g.goal(h, ends), delta=.012)
        state.torq = .5
        state.pos = -1.
        self.assertEqual(g.step(.5, (.5,-.2), state, -.95, .025), -1.)

    def test_measured_gripper_endpoint(self):
        import leader_gripper as g
        from types import SimpleNamespace
        ends = (0., math.radians(60.4))
        s = SimpleNamespace(pos=2.715914726257324, vel=-.0073, torq=.0024)
        self.assertEqual(g.goal(math.radians(.2), ends), s.pos)
        self.assertEqual(g.step(0., ends, s, s.pos, .025), s.pos)
        self.assertAlmostEqual(g.goal(ends[1], ends), -2.774280548095703)
        self.assertAlmostEqual(g.goal(ends[1]/2, ends), (s.pos+g.OPEN)/2)
        self.assertLess(g.step(ends[1], ends, s, s.pos, .025), s.pos)
