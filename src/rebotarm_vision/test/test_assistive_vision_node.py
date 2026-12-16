"""Unit tests for assistive vision action resolution, camera selection, and HUD rendering."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from rebotarm_vision.assistive_face_classifier import FaceDetectorOutput, FaceMetrics
from rebotarm_vision.assistive_gesture_classifier import GestureTrackerOutput
from rebotarm_vision.assistive_vision_node import render_hud_frame, resolve_vision_action
from rebotarm_vision.camera_selection import find_user_camera


class AssistiveVisionLogicTest(unittest.TestCase):
    def test_open_palm_stops_when_moving_or_holding_and_skips_when_idle(self):
        # Active motion or holding at mouth -> immediate safety_stop
        for sm, holding in (("RUNNING", False), ("IDLE", True)):
            action, _, skip = resolve_vision_action(
                "gesture", "open_palm", arm_state_machine=sm, holding_at_mouth=holding
            )
            self.assertEqual(action, "safety_stop")
            self.assertIsNone(skip)

        # Idle stationary or already safety stopped -> skip to avoid casual hand-raise false locks
        for sm in ("IDLE", "SAFETY_STOPPED"):
            action, _, skip = resolve_vision_action(
                "gesture", "open_palm", arm_state_machine=sm, holding_at_mouth=False
            )
            self.assertIsNone(action)
            self.assertIsNotNone(skip)

    def test_fist_only_unlocks_when_safety_stopped(self):
        action, _, skip = resolve_vision_action(
            "gesture", "fist", arm_state_machine="SAFETY_STOPPED", holding_at_mouth=False
        )
        self.assertEqual(action, "safety_release")
        self.assertIsNone(skip)

        action2, _, skip2 = resolve_vision_action(
            "gesture", "fist", arm_state_machine="IDLE", holding_at_mouth=False
        )
        self.assertIsNone(action2)
        self.assertIsNotNone(skip2)

    def test_head_shake_stops_when_moving_and_retracts_at_mouth(self):
        action, _, skip = resolve_vision_action(
            "face", "head_shake", arm_state_machine="RUNNING", holding_at_mouth=False
        )
        self.assertEqual(action, "safety_stop")
        self.assertIsNone(skip)

        action2, _, skip2 = resolve_vision_action(
            "face", "head_shake", arm_state_machine="IDLE", holding_at_mouth=True
        )
        self.assertEqual(action2, "retract_from_mouth")
        self.assertIsNone(skip2)

        action3, _, skip3 = resolve_vision_action(
            "face", "head_shake", arm_state_machine="IDLE", holding_at_mouth=False
        )
        self.assertIsNone(action3)
        self.assertIsNotNone(skip3)

    def test_mouth_open_and_nod_respect_holding_state(self):
        action, _, skip = resolve_vision_action(
            "face", "mouth_open", arm_state_machine="IDLE", holding_at_mouth=False
        )
        self.assertEqual(action, "serve_to_mouth")
        self.assertIsNone(skip)

        action2, _, skip2 = resolve_vision_action(
            "face", "mouth_open", arm_state_machine="IDLE", holding_at_mouth=True
        )
        self.assertIsNone(action2)
        self.assertIsNotNone(skip2)

        action3, _, skip3 = resolve_vision_action(
            "face", "head_nod", arm_state_machine="IDLE", holding_at_mouth=False
        )
        self.assertEqual(action3, "move_to_tray")
        self.assertIsNone(skip3)

    def test_find_user_camera_excludes_realsense_and_overhead(self):
        paths = [
            Path("/dev/v4l/by-id/usb-Intel_RealSense_D435i-video-index0"),
            Path("/dev/v4l/by-id/usb-JoyandAI_JYU2C-2083-video-index0"),
            Path("/dev/v4l/by-id/usb-Sonix_USB2.0_HD_UVC_WebCam-video-index0"),
        ]
        with patch.object(Path, "exists", return_value=True), patch.object(
            Path, "glob", return_value=paths
        ), patch(
            "rebotarm_vision.camera_selection.colour_capture", return_value=True
        ):
            self.assertEqual(find_user_camera(), str(paths[2]))

    def test_render_hud_frame_preserves_shape(self):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        g_out = GestureTrackerOutput("thumb_up", "thumb_up", 0.65, None)
        f_out = FaceDetectorOutput(
            face_detected=True,
            metrics=FaceMetrics(mar=0.45, yaw=0.02, pitch=-0.01, face_width=180.0),
            mouth_open_progress=0.5,
            yaw_delta=0.02,
            pitch_delta=-0.01,
            active_hint="张嘴保持中 50%",
            triggered_spec=None,
        )
        vis = render_hud_frame(
            img,
            gesture_enabled=True,
            face_enabled=True,
            gesture_out=g_out,
            face_out=f_out,
            last_banner="OK: SERVE_TO_MOUTH",
            last_banner_ok=True,
        )
        self.assertEqual(vis.shape, img.shape)
        self.assertGreater(int(vis.sum()), 0)


if __name__ == "__main__":
    unittest.main()
