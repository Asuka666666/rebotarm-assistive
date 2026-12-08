from pathlib import Path

import numpy as np
import pytest

from rebotarm_assistive_sim.physics import TRAY_FLOOR, CupTransfer


DM_URDF = (
    Path(__file__).resolve().parents[2]
    / "rebotarm_bringup/description/DM/urdf/ReBot_Arm_DM.urdf"
)
PICK = (0.32, -0.135)
TRAY = (0.35, 0.135)


def run_until_result(sim):
    for _ in range(11_000):
        sim.step()
        if sim.result:
            return sim.result
    pytest.fail("Cup transfer did not terminate")


def test_cup_lifts_by_contact_and_settles_on_tray():
    sim = CupTransfer(DM_URDF, PICK, TRAY)
    assert run_until_result(sim).startswith("Success")
    assert sim.ever_grasped
    assert sim.peak_lift > 0.13
    np.testing.assert_allclose(sim.data.body("cup").xpos, (*TRAY, TRAY_FLOOR), atol=0.003)
    fingers, on_tray, collision = sim._contacts(sim.data)
    assert on_tray and not fingers and not collision

    sim.reset()
    assert sim.result is None
    np.testing.assert_allclose(sim.data.body("cup").xpos[:2], PICK)


def test_low_friction_cup_does_not_ride_with_closing_jaws():
    sim = CupTransfer(DM_URDF, PICK, TRAY)
    for geom_id, body_id in enumerate(sim.model.geom_bodyid):
        if body_id == sim.cup_id or body_id in sim.finger_ids:
            sim.model.geom_friction[geom_id] = (0.001, 0.0001, 0.0001)
    assert run_until_result(sim).startswith("Failed")
    assert sim.peak_lift < 0.05


def test_overlapping_pick_and_tray_is_rejected():
    with pytest.raises(ValueError, match="overlap"):
        CupTransfer(DM_URDF, PICK, PICK)
