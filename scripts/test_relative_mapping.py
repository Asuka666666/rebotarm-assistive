import math
import unittest
from relative_mapping import RelativeMapping
from leader_gripper import OPEN, CLOSED


class RelativeTests(unittest.TestCase):
    def setUp(self):
        self.mapping = RelativeMapping(.5, (0.,1.))
        self.leader = [.4, .2, -.5, .1, .4, .7, 0.]
        self.actual = [-.9,-1.,-1.2,.8,-.2,-.9]
        self.mapping.engage(self.leader, self.actual, OPEN)

    def test_start_and_clutch(self):
        self.assertEqual(self.mapping.update(self.leader), self.actual)
        self.leader[2] += .2
        target = self.mapping.update(self.leader)
        self.assertAlmostEqual(target[2], -1.1)
        self.leader[2] = 1.
        self.mapping.engage(self.leader, target, OPEN)
        self.assertEqual(self.mapping.update(self.leader), target)

    def test_handle_waits_until_matched(self):
        self.assertFalse(self.mapping.matched)
        self.leader[6] = .5
        self.mapping.update(self.leader)
        self.assertFalse(self.mapping.matched)
        self.leader[6] = 1.
        self.mapping.update(self.leader)
        self.assertTrue(self.mapping.matched)
        self.mapping.engage(self.leader, self.actual, CLOSED)
        self.assertFalse(self.mapping.matched)

    def test_wrap_and_limits(self):
        self.leader[0] = math.radians(179)
        self.actual[1] = -.01
        self.mapping.engage(self.leader, self.actual, OPEN)
        self.leader[0] = math.radians(-179)
        self.leader[1] += .2
        q = self.mapping.update(self.leader)
        self.assertAlmostEqual(q[0], self.actual[0]+math.radians(1))
        self.assertEqual(q[1], 0)
        self.leader[1] -= .02
        self.assertAlmostEqual(self.mapping.update(self.leader)[1], -.01)
        self.leader[1] += 1.
        with self.assertRaises(ValueError):
            self.mapping.update(self.leader)
