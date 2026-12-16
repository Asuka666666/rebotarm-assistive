"""Unit tests for assistive hand gesture classification and hold-to-confirm tracking."""
import math
import unittest

from rebotarm_vision.assistive_gesture_classifier import (
    GestureHoldTracker,
    classify_assistive_gesture,
    classify_single_hand,
)


def _make_hand(
    *,
    index="curled",
    middle="curled",
    ring="curled",
    pinky="curled",
    thumb="curled",
    index_dir=(0.0, -1.0),
    ok_pinch=False,
):
    """Build a synthetic 21-point hand in pixel coordinates (wrist at (300, 360), scale=100)."""
    wx, wy = 300.0, 360.0
    lm = [(wx, wy)] * 21

    # Finger MCP bases around palm top
    mcps = {
        "index": (5, (wx - 36.0, wy - 96.0)),
        "middle": (9, (wx, wy - 100.0)),
        "ring": (13, (wx + 34.0, wy - 94.0)),
        "pinky": (17, (wx + 64.0, wy - 80.0)),
    }
    states = {"index": index, "middle": middle, "ring": ring, "pinky": pinky}

    for name, (mcp_i, mcp_pt) in mcps.items():
        lm[mcp_i] = mcp_pt
        st = states[name]
        if name == "index" and st == "extended":
            dx, dy = index_dir
            n = math.hypot(dx, dy) or 1.0
            ux, uy = dx / n, dy / n
            lm[6] = (mcp_pt[0] + ux * 42.0, mcp_pt[1] + uy * 42.0)
            lm[7] = (mcp_pt[0] + ux * 74.0, mcp_pt[1] + uy * 74.0)
            lm[8] = (mcp_pt[0] + ux * 105.0, mcp_pt[1] + uy * 105.0)
        elif st == "extended":
            vx = (mcp_pt[0] - wx) / 100.0
            vy = (mcp_pt[1] - wy) / 100.0
            n = math.hypot(vx, vy) or 1.0
            ux, uy = vx / n, vy / n
            lm[mcp_i + 1] = (mcp_pt[0] + ux * 42.0, mcp_pt[1] + uy * 42.0)
            lm[mcp_i + 2] = (mcp_pt[0] + ux * 74.0, mcp_pt[1] + uy * 74.0)
            lm[mcp_i + 3] = (mcp_pt[0] + ux * 105.0, mcp_pt[1] + uy * 105.0)
        else:
            # Curled back toward palm center
            lm[mcp_i + 1] = (mcp_pt[0], mcp_pt[1] - 12.0)
            lm[mcp_i + 2] = (mcp_pt[0] * 0.6 + wx * 0.4, mcp_pt[1] * 0.6 + wy * 0.4)
            lm[mcp_i + 3] = (mcp_pt[0] * 0.45 + wx * 0.55, mcp_pt[1] * 0.45 + wy * 0.55)

    # Thumb landmarks (1..4)
    lm[1] = (wx - 34.0, wy - 24.0)
    lm[2] = (wx - 58.0, wy - 58.0)
    if ok_pinch:
        # Index and thumb tips touch in front of palm
        lm[6] = (wx - 48.0, wy - 126.0)
        lm[7] = (wx - 58.0, wy - 118.0)
        lm[8] = (wx - 60.0, wy - 102.0)
        lm[3] = (wx - 64.0, wy - 84.0)
        lm[4] = (wx - 62.0, wy - 100.0)
    elif thumb == "up":
        lm[2] = (wx - 54.0, wy - 86.0)
        lm[3] = (wx - 56.0, wy - 130.0)
        lm[4] = (wx - 56.0, wy - 175.0)
    elif thumb == "extended":
        lm[3] = (wx - 88.0, wy - 84.0)
        lm[4] = (wx - 118.0, wy - 108.0)
    else:
        # Curled across palm
        lm[3] = (wx - 42.0, wy - 68.0)
        lm[4] = (wx - 22.0, wy - 76.0)

    return lm


class AssistiveGestureClassifierTest(unittest.TestCase):
    def test_all_core_single_hand_gestures(self):
        self.assertEqual(
            classify_single_hand(_make_hand(index="extended", middle="extended", ring="extended", pinky="extended", thumb="extended")),
            "open_palm",
        )
        self.assertEqual(classify_single_hand(_make_hand()), "fist")
        self.assertEqual(classify_single_hand(_make_hand(thumb="up")), "thumb_up")
        self.assertEqual(
            classify_single_hand(_make_hand(middle="extended", ring="extended", pinky="extended", ok_pinch=True)),
            "ok",
        )
        self.assertEqual(classify_single_hand(_make_hand(index="extended", middle="extended")), "victory")
        self.assertEqual(
            classify_single_hand(_make_hand(index="extended", middle="extended", ring="extended")),
            "three_fingers",
        )

    def test_four_way_pointing_directions(self):
        self.assertEqual(classify_single_hand(_make_hand(index="extended", index_dir=(0.0, -1.0))), "point_up")
        self.assertEqual(classify_single_hand(_make_hand(index="extended", index_dir=(0.0, 1.0))), "point_down")
        self.assertEqual(classify_single_hand(_make_hand(index="extended", index_dir=(-1.0, 0.0))), "point_left")
        self.assertEqual(classify_single_hand(_make_hand(index="extended", index_dir=(1.0, 0.0))), "point_right")

    def test_two_hands_open_palm_still_triggers_stop(self):
        palm = _make_hand(index="extended", middle="extended", ring="extended", pinky="extended", thumb="extended")
        fist = _make_hand()
        victory = _make_hand(index="extended", middle="extended")
        self.assertEqual(classify_assistive_gesture([palm, fist]), "open_palm")
        self.assertEqual(classify_assistive_gesture([victory, fist]), "none")

    def test_hold_tracker_edge_trigger_grace_and_fast_stop(self):
        tracker = GestureHoldTracker(grace_sec=0.18)
        # Hold thumb_up with a brief 0.1s dropout -> should still complete smoothly
        out = tracker.update("thumb_up", 1.00)
        self.assertIsNone(out.triggered_spec)
        out = tracker.update("thumb_up", 1.40)
        self.assertGreater(out.progress, 0.4)
        out = tracker.update("none", 1.50)  # brief dropout within grace
        self.assertEqual(out.active_gesture, "thumb_up")
        out = tracker.update("thumb_up", 1.90)
        self.assertIsNotNone(out.triggered_spec)
        self.assertEqual(out.triggered_spec.action, "serve_to_mouth")

        # Holding continuously does NOT re-trigger
        out = tracker.update("thumb_up", 2.50)
        self.assertIsNone(out.triggered_spec)

        # Open palm emergency stop bypasses normal cooldown and fires after 0.50s (not 0.25s)
        out = tracker.update("open_palm", 2.60)
        self.assertIsNone(out.triggered_spec)
        out = tracker.update("open_palm", 2.86)
        self.assertIsNone(out.triggered_spec)
        out = tracker.update("open_palm", 3.12)
        self.assertIsNotNone(out.triggered_spec)
        self.assertEqual(out.triggered_spec.action, "safety_stop")

    def test_downward_open_hand_does_not_trigger_stop_palm(self):
        palm = _make_hand(index="extended", middle="extended", ring="extended", pinky="extended", thumb="extended")
        # Flip vertically around wrist (simulating lowering hand back down)
        wy = palm[0][1]
        inverted = [(x, 2 * wy - y) for (x, y) in palm]
        self.assertEqual(classify_single_hand(inverted), "none")


if __name__ == "__main__":
    unittest.main()
