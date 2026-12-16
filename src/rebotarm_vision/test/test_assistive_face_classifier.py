"""Unit tests for facial action recognition (mouth_open, head_shake, head_nod)."""
import unittest

from rebotarm_vision.assistive_face_classifier import (
    CHIN_BOTTOM,
    FOREHEAD_TOP,
    LEFT_CHEEK_EDGE,
    LIP_PAIRS,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    NOSE_TIP,
    RIGHT_CHEEK_EDGE,
    FaceActionDetector,
    FaceMetrics,
    extract_face_metrics,
)


def _make_face_landmarks(*, mar=0.10, yaw=0.0, pitch=0.0):
    lm = [(320.0, 240.0)] * 468
    face_w = 200.0
    face_h = 260.0
    cx, cy = 320.0, 240.0
    lm[LEFT_CHEEK_EDGE] = (cx - face_w / 2.0, cy)
    lm[RIGHT_CHEEK_EDGE] = (cx + face_w / 2.0, cy)
    lm[FOREHEAD_TOP] = (cx, cy - face_h / 2.0)
    lm[CHIN_BOTTOM] = (cx, cy + face_h / 2.0)
    lm[NOSE_TIP] = (cx + yaw * face_w, cy + pitch * face_h)

    mouth_w = 60.0
    my = cy + 50.0
    lm[MOUTH_LEFT] = (cx - mouth_w / 2.0, my)
    lm[MOUTH_RIGHT] = (cx + mouth_w / 2.0, my)
    half_gap = 0.5 * mar * mouth_w
    for idx, (u, d) in enumerate(LIP_PAIRS):
        x = cx + (idx - 1) * 10.0
        lm[u] = (x, my - half_gap)
        lm[d] = (x, my + half_gap)
    return lm


class AssistiveFaceClassifierTest(unittest.TestCase):
    def test_extract_face_metrics_accuracy(self):
        lm = _make_face_landmarks(mar=0.50, yaw=0.12, pitch=-0.08)
        m = extract_face_metrics(lm)
        self.assertIsNotNone(m)
        self.assertAlmostEqual(m.mar, 0.50, places=3)
        self.assertAlmostEqual(m.yaw, 0.12, places=3)
        self.assertAlmostEqual(m.pitch, -0.08, places=3)

    def test_mouth_open_hold_triggers_and_edge_latches(self):
        det = FaceActionDetector(mouth_open_threshold=0.40, mouth_hold_sec=0.80)
        # Neutral frames to establish baseline
        for i in range(5):
            out = det.update(FaceMetrics(mar=0.10, yaw=0.0, pitch=0.0, face_width=200.0), 1.0 + i * 0.05)
            self.assertIsNone(out.triggered_spec)

        # Open mouth steadily for 0.85s
        triggered = None
        for i in range(18):
            t = 1.50 + i * 0.05
            out = det.update(FaceMetrics(mar=0.52, yaw=0.0, pitch=0.0, face_width=200.0), t)
            if out.triggered_spec is not None:
                triggered = out.triggered_spec
                break
        self.assertIsNotNone(triggered)
        self.assertEqual(triggered.name, "mouth_open")
        self.assertEqual(triggered.default_action, "serve_to_mouth")

        # Staying open should not re-trigger
        out = det.update(FaceMetrics(mar=0.52, yaw=0.0, pitch=0.0, face_width=200.0), 5.0)
        self.assertIsNone(out.triggered_spec)

    def test_brief_talking_does_not_trigger_mouth_open(self):
        det = FaceActionDetector(mouth_open_threshold=0.40, mouth_hold_sec=0.85)
        for i in range(10):
            mar = 0.48 if i % 3 == 0 else 0.12
            out = det.update(FaceMetrics(mar=mar, yaw=0.0, pitch=0.0, face_width=200.0), 1.0 + i * 0.15)
            self.assertIsNone(out.triggered_spec)

    def test_head_shake_detection(self):
        det = FaceActionDetector()
        # Neutral baseline
        for i in range(5):
            det.update(FaceMetrics(mar=0.10, yaw=0.02, pitch=0.0, face_width=200.0), 1.0 + i * 0.05)
        # Oscillate left -> right -> left
        yaws = [0.02, -0.14, -0.15, 0.0, 0.16, 0.17, 0.0, -0.14, -0.15]
        triggered = None
        for i, y in enumerate(yaws):
            out = det.update(FaceMetrics(mar=0.10, yaw=y, pitch=0.0, face_width=200.0), 1.40 + i * 0.12)
            if out.triggered_spec is not None:
                triggered = out.triggered_spec
                break
        self.assertIsNotNone(triggered)
        self.assertEqual(triggered.name, "head_shake")

    def test_head_nod_detection(self):
        det = FaceActionDetector()
        for i in range(5):
            det.update(FaceMetrics(mar=0.10, yaw=0.0, pitch=0.01, face_width=200.0), 1.0 + i * 0.05)
        # Oscillate down -> up -> down
        pitches = [0.01, 0.10, 0.11, 0.01, -0.09, -0.10, 0.01, 0.10, 0.11]
        triggered = None
        for i, p in enumerate(pitches):
            out = det.update(FaceMetrics(mar=0.10, yaw=0.0, pitch=p, face_width=200.0), 1.40 + i * 0.12)
            if out.triggered_spec is not None:
                triggered = out.triggered_spec
                break
        self.assertIsNotNone(triggered)
        self.assertEqual(triggered.name, "head_nod")
        self.assertEqual(triggered.default_action, "move_to_tray")


if __name__ == "__main__":
    unittest.main()
