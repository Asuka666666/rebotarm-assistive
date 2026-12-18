from pathlib import Path

import numpy as np
import pytest

from rebotarm_assistive_sim.pouring import PourPreview

URDF = Path(__file__).resolve().parents[2] / "rebotarm_bringup/description/DM/urdf/ReBot_Arm_DM.urdf"
A, B = (0.39913, -0.08888), (0.39038, 0.12389)


@pytest.mark.parametrize("source, receiver", [(A, B), (B, A)])
def test_free_cups_dry_run(source, receiver):
    sim = PourPreview(URDF, source, receiver)
    assert sim.model.joint("receiver_free").id != sim.model.joint("cup_free").id
    for _ in range(15000):
        sim.step()
        if sim.result:
            break
    assert sim.result == "Success: dry pour complete"
    assert sim.ever_grasped and sim.peak_lift > .11
    assert 90 < sim.peak_angle < 100
    assert sim.max_lip_error < .01
    assert 0 < sim.max_lip_xy_error < .01
    assert sim.max_receiver_shift < .001
    assert np.linalg.norm(sim.data.body("cup").xpos[:2] - source) < .01
    sim.reset()
    assert sim.result is None and sim.peak_angle == 0.


def test_reject_overlapping_cups_and_moved_receiver():
    with pytest.raises(ValueError, match="close"):
        PourPreview(URDF, A, A)
    sim = PourPreview(URDF, A, B)
    sim.data.joint("receiver_free").qpos[0] += .01
    sim.step()
    assert sim.result == "Failed: receiver moved"


def test_vision_requires_a_fresh_identified_pair():
    pytest.importorskip("rclpy")
    from rebotarm_assistive_sim.pour_node import read_pair

    pair = dict(stamp={"sec": 10, "nanosec": 0}, pair_ready=True, aruco_pose={"live": True},
                detections=[dict(base_frame="base_link", cup_id=name, base_xyz_m=[*xy, .104])
                            for name, xy in [("B", B), ("A", A)]])
    np.testing.assert_allclose(read_pair(pair, 10_100_000_000), [A, B])
    with pytest.raises(ValueError):
        read_pair(pair, 11_000_000_000)
    pair["pair_ready"] = False
    with pytest.raises(ValueError):
        read_pair(pair, 10_100_000_000)


@pytest.mark.parametrize("source, receiver", [(A, B), (B, A)])
def test_moveit_pour_keeps_receiver_and_rejoins_same_lift_pose(source, receiver):
    pytest.importorskip("moveit_msgs.srv")
    from types import SimpleNamespace
    from rebotarm_assistive_sim.moveit_transfer import MoveItTransfer, RECEIVER_ID

    sim = PourPreview(URDF, source, receiver)
    planner = object.__new__(MoveItTransfer)
    support = {obj.id: obj for obj in planner._support(sim)}
    assert set(support) == {"assistive_table", RECEIVER_ID}
    pos = support[RECEIVER_ID].pose.position
    np.testing.assert_allclose([pos.x, pos.y], receiver)
    planner._state_validity = lambda q, jaw: SimpleNamespace(valid=True)
    start = next(p.path[-1] for p in sim.phases if p.name == "Lift")
    args = (sim, start, np.r_[source, .20], 25., 0., 0.)
    steps = planner._pour_preview_steps(*args)
    assert [s.phase.name for s in steps] == ["Clearance", "Carry", "Tilt", "Upright", "Return", "Descend"]
    prev = start
    for step in steps:
        phase = step.phase
        np.testing.assert_allclose(prev, phase.path[0], atol=1e-8)
        assert np.all(np.diff(phase.times) > 0)
        prev = phase.path[-1]
    np.testing.assert_array_equal(prev, start)
    planner._state_validity = lambda q, jaw: SimpleNamespace(valid=False, contacts=[])
    with pytest.raises(RuntimeError, match="Dry pour"):
        planner._pour_preview_steps(*args)
