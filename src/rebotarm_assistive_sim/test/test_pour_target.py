from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from rebotarm_assistive_sim.pouring import plan_relative_pour
from rebotarm_assistive_sim.pour_target import PairSnapshot, PairWindow

URDF = Path(__file__).resolve().parents[2] / "rebotarm_bringup/description/DM/urdf/ReBot_Arm_DM.urdf"
A, B = np.array([.399, -.089]), np.array([.390, .124])


def frame(i, generation=1, sensitivity=.004):
    return dict(stamp={"sec": 0, "nanosec": i * 50_000_000}, pair_ready=True,
                pair_generation=generation, aruco_pose={"live": True},
                relative_sensitivity_m=sensitivity,
                detections=[dict(base_frame="base_link", cup_id=name, base_xyz_m=[*xy, .104])
                            for name, xy in [("B", B), ("A", A)]])


def test_window_requires_three_distinct_fresh_frames_and_resets():
    w = PairWindow()
    for i in (1, 2, 2, 1):
        w.observe(frame(i), 100_000_000)
    with pytest.raises(ValueError):
        w.snapshot(100_000_000)
    w.observe(frame(3), 150_000_000)
    assert not w.snapshot(150_000_000).resolve("AB").needs_receiver_check
    w.observe(frame(4, generation=2), 200_000_000)
    with pytest.raises(ValueError):
        w.snapshot(200_000_000)
    for i in (5, 6):
        w.observe(frame(i, generation=2), 300_000_000)
    assert w.snapshot(300_000_000)
    with pytest.raises(ValueError):
        w.snapshot(710_000_000)


@pytest.mark.parametrize("bad", [None, {}, dict(frame(4), pair_ready=False),
                                 dict(frame(4), aruco_pose={"live": False}), frame(4, sensitivity=np.nan)])
def test_bad_observation_clears_pair(bad):
    w = PairWindow()
    for i in (1, 2, 3):
        w.observe(frame(i), 150_000_000)
    w.observe(bad, 200_000_000)
    with pytest.raises(ValueError):
        w.snapshot(200_000_000)


def test_difference_before_median_and_reversed_direction():
    frames = [[A, B], [A + [.002, 0], B + [.006, 0]], [A + [.004, 0], B + [.004, 0]]]
    pair = PairSnapshot.from_frames(frames, .007)
    np.testing.assert_allclose(pair.ab, B - A)
    assert pair.spread_m == pytest.approx(.004)
    for key, src, dst in (("AB", A, B), ("BA", B, A)):
        delta = [.004, -.003]
        result = pair.resolve(key, refined_source_xy=src + delta)
        np.testing.assert_allclose(result.receiver, dst + delta)
        assert result.needs_receiver_check
        verified = pair.resolve(key, refined_source_xy=src + delta, verified_receiver_xy=dst)
        np.testing.assert_allclose(verified.receiver, dst)
        assert not verified.needs_receiver_check


@pytest.mark.parametrize("sensitivity", [None, .0119])
def test_planner_requires_checked_receiver_if_uncertain_and_reuses_grasp(sensitivity):
    planner = Mock()
    pair = PairSnapshot.from_frames([[A, B]], sensitivity)
    args = (planner, URDF, pair, "BA", np.zeros(6), np.eye(3))
    source = B + [.004, -.003]
    with pytest.raises(ValueError, match="Verify cup A"):
        plan_relative_pour(*args, refined_source_xy=source)
    with pytest.raises(ValueError):
        plan_relative_pour(*args, refined_source_xy=None, verified_receiver_xy=A)
    planner.plan_from_pregrasp.assert_not_called()
    plan_relative_pour(*args, refined_source_xy=source, verified_receiver_xy=A, grasp_radial_offset_m=.008)
    call = planner.plan_from_pregrasp.call_args
    sim = call.args[0]
    np.testing.assert_allclose(sim.pick, source)
    np.testing.assert_allclose(sim.target, source)
    np.testing.assert_allclose(sim.receiver_xy, A)
    np.testing.assert_allclose(call.kwargs["place_center_xy"], source)
    assert call.kwargs["preview_pour"] and call.kwargs["grasp_radial_offset_m"] == .008


def test_low_sensitivity_uses_source_only_for_planning():
    planner = Mock()
    pair = PairSnapshot.from_frames([[A, B]], .003)
    delta = [.004, -.003]
    plan_relative_pour(planner, URDF, pair, "AB", np.zeros(6), np.eye(3), refined_source_xy=A + delta)
    sim = planner.plan_from_pregrasp.call_args.args[0]
    np.testing.assert_allclose(sim.receiver_xy, B + delta)


def test_four_tag_gating_allows_relative_pour_and_rejects_three_tags_or_high_spread():
    w = PairWindow()
    for i in (1, 2, 3):
        msg = frame(i, sensitivity=.0119)
        msg["aruco_pose"]["marker_ids"] = [0, 1, 2, 3]
        w.observe(msg, 200_000_000)
    snap = w.snapshot(200_000_000)
    assert snap.marker_count == 4
    assert snap.four_tag_ready()
    # after_ns filters out older frames cleanly (e.g. before homing completed)
    with pytest.raises(ValueError):
        w.snapshot(200_000_000, after_ns=100_000_000)
    for i in (4, 5, 6):
        msg = frame(i, sensitivity=.0119)
        msg["aruco_pose"]["marker_ids"] = [0, 1, 2, 3]
        w.observe(msg, 350_000_000)
    fresh = w.snapshot(350_000_000, after_ns=150_000_000)
    assert fresh.four_tag_ready()

    planner = Mock()
    delta = np.array([.004, -.003])
    plan_relative_pour(
        planner, URDF, fresh, "AB", np.zeros(6), np.eye(3),
        refined_source_xy=A + delta, require_receiver_check=False,
    )
    sim = planner.plan_from_pregrasp.call_args.args[0]
    np.testing.assert_allclose(sim.pick, A + delta)
    np.testing.assert_allclose(sim.receiver_xy, B + delta)
    assert not sim.pick_on_tray

    # Dropping one tag must block require_receiver_check=False
    three_tag = PairSnapshot.from_frames([[A, B]], .0119, marker_count=3)
    assert not three_tag.four_tag_ready()
    with pytest.raises(ValueError, match="Four live ArUco"):
        plan_relative_pour(
            planner, URDF, three_tag, "AB", np.zeros(6), np.eye(3),
            refined_source_xy=A + delta, require_receiver_check=False,
        )

    # High frame-to-frame spread (>5 mm) must also block
    noisy = PairSnapshot.from_frames([[A, B], [A, B + [.008, 0]], [A, B]], .0119, marker_count=4)
    assert not noisy.four_tag_ready()
    with pytest.raises(ValueError, match="Four live ArUco"):
        plan_relative_pour(
            planner, URDF, noisy, "AB", np.zeros(6), np.eye(3),
            refined_source_xy=A + delta, require_receiver_check=False,
        )


def test_pour_steps_respect_speed_cap_and_tilt_hold():
    pytest.importorskip("moveit_msgs.srv")
    from types import SimpleNamespace
    from rebotarm_assistive_sim.moveit_transfer import MoveItTransfer
    from rebotarm_assistive_sim.pouring import PourPreview

    sim = PourPreview(URDF, A, B)
    start = next(p.path[-1] for p in sim.phases if p.name == "Lift")
    args = (sim, start, np.r_[A, .20], 25., 0., 0.)

    planner = object.__new__(MoveItTransfer)
    planner._state_validity = lambda q, jaw: SimpleNamespace(valid=True)
    planner.speed_scale = 1.0
    steps_1x = planner._pour_preview_steps(*args, tilt_deg=90.0)
    tilt_1x = next(s for s in steps_1x if s.phase.name == "Tilt")
    # Peak tilt has 1.5 s stationary drain hold at end
    assert tilt_1x.phase.times[-1] - tilt_1x.phase.times[-2] == pytest.approx(1.50, abs=1e-3)
    np.testing.assert_allclose(tilt_1x.phase.path[-1], tilt_1x.phase.path[-2], atol=1e-9)

    # Speeding up global speed_scale > 1 must NOT make pouring faster
    planner.speed_scale = 2.0
    steps_2x = planner._pour_preview_steps(*args, tilt_deg=90.0)
    assert steps_2x[2].phase.seconds == pytest.approx(tilt_1x.phase.seconds, abs=1e-6)

    # Slowing down speed_scale < 1 MUST slow pouring down
    planner.speed_scale = 0.5
    steps_half = planner._pour_preview_steps(*args, tilt_deg=90.0)
    assert steps_half[2].phase.seconds > tilt_1x.phase.seconds + 1.5

    with pytest.raises(ValueError):
        planner._pour_preview_steps(*args, tilt_deg=120.0)


def test_hardware_pour_flow_reuses_ibvs_and_relative_target(monkeypatch):
    pytest.importorskip("rclpy")
    from types import SimpleNamespace
    from rebotarm_assistive_sim.moveit_transfer import HOME, TransferStep
    from rebotarm_assistive_sim.physics import CLOSED, OPEN, CupTransfer, Phase
    from rebotarm_assistive_sim.transfer_run import TransferRun

    runner = object.__new__(TransferRun)
    runner.urdf = URDF
    runner.grasp_pitch_deg = 0.0
    runner.grasp_z_offset_m = 0.050
    runner.place_z_offset_m = 0.028
    runner.grasp_radial_offset_m = 0.006
    runner.pour_tilt_deg = 95.0
    runner.pour_radial_offset_m = -0.018
    runner.auto_home_after_transfer = True
    runner.locked_objects = None
    runner.locked_pair = None
    runner.stage = ""
    runner.message = ""
    runner._last_ibvs_tangential_m = 0.0

    clock = SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1_000_000_000))
    logger = SimpleNamespace(info=lambda *a: None, warning=lambda *a: None, error=lambda *a: None)
    runner.node = SimpleNamespace(get_clock=lambda: clock, get_logger=lambda: logger)

    cal = SimpleNamespace(
        obs_pitch_deg=25.0,
        obs_height_m=0.175,
        view_offset_xy_m=(-0.055, 0.0),
        stop_tolerance_px=6.0,
        max_iterations=5,
        max_step_m=0.020,
        max_total_correction_m=0.050,
        compute_correction=lambda px, gain=1.0, max_step_m=0.02: (np.array([0.003, -0.004]), 3.0),
    )
    runner.wrist_ibvs = cal

    q0 = HOME.copy()
    q_obs = np.array([0.0, -0.5, -0.5, 0.2, 0.0, 0.0])
    arm_log = []
    jaw_log = []
    pregrasp_calls = []
    planned_calls = []
    homed_sims = []
    verified_args = []

    def mk_step(name, is_arm=True):
        phase = Phase(name, 1.0, np.vstack([q_obs, q_obs]), OPEN, CLOSED)
        return TransferStep(phase, trajectory=object() if is_arm else None)

    def fake_pregrasp(sim, start, opening, **kw):
        pregrasp_calls.append((sim.pick.copy(), sim.receiver_xy.copy(), kw.get("include_open", True)))
        steps = ([mk_step("Open", False)] if kw.get("include_open", True) else []) + [mk_step("Transit", True)]
        return steps, np.eye(3), 0.0, (-0.055, 0.0)

    planner = SimpleNamespace(
        plan_pregrasp=fake_pregrasp,
        bounded_start=lambda sim, q: q,
        plan_from_pregrasp=lambda sim, start, ori, **kw: (
            planned_calls.append((sim, kw))
            or [
                mk_step("PrePushLower", True),
                mk_step("HorizontalPushIn", True),
                mk_step("Grasp", False),
                mk_step("Lift", True),
                mk_step("Clearance", True),
                mk_step("Carry", True),
                mk_step("Tilt", True),
                mk_step("Upright", True),
                mk_step("Return", True),
                mk_step("Descend", True),
                mk_step("Transfer", True),
                mk_step("Lower", True),
                mk_step("Release", False),
                mk_step("Retreat", True),
                mk_step("Settle", False),
            ]
        ),
    )
    runner.planner = planner
    runner._check_pair_unchanged = lambda *a, **kw: None
    runner._hardware_ready = lambda **kw: None
    runner._check_stop = lambda: None
    runner._live_joints = lambda: (q0.copy(), OPEN)
    runner._fresh_wrist_cup = lambda **kw: (320.0, 240.0)
    runner._sweep_table_check = lambda pick, tray, steps, **kw: None
    runner._arm_step = lambda idx, step, **kw: arm_log.append(step.phase.name)
    runner._gripper = lambda name: jaw_log.append(name)
    runner._home = lambda sim, **kw: homed_sims.append((sim, kw))
    runner._verify_pour_return = lambda src, dst, direction: verified_args.append((src, dst, direction))

    monkeypatch.setattr("rebotarm_assistive_sim.transfer_run.time.sleep", lambda _: None)

    pair = PairSnapshot.from_frames([[A, B], [A, B], [A, B]], .0119, marker_count=4)
    sim = CupTransfer(URDF, A, B, target=A, local_plan=False, moveit_home=True, place_on_tray=False, receiver_xy=B)
    runner._pour_with_wrist_ibvs(sim, q0, OPEN, pair, "AB", task_label="倒水 A → B", actual_start=q0)

    # First scans receiver B (with Open), then transits to source A (without redundant Open)
    assert len(pregrasp_calls) == 2
    np.testing.assert_allclose(pregrasp_calls[0][0], B)
    assert pregrasp_calls[0][2] is True
    np.testing.assert_allclose(pregrasp_calls[1][0], A)
    assert pregrasp_calls[1][2] is False

    assert len(planned_calls) == 1
    sim_fine, kw = planned_calls[0]
    assert kw["preview_pour"] is True
    assert kw["place_on_tray"] is False
    assert kw["pour_tilt_deg"] == 95.0
    assert kw["pour_radial_offset_m"] == pytest.approx(-0.018)
    np.testing.assert_allclose(sim_fine.pick, A)
    np.testing.assert_allclose(sim_fine.receiver_xy, B)
    assert jaw_log == ["Open", "Grasp", "Release", "Settle"]
    assert "Tilt" in arm_log and "Upright" in arm_log
    assert len(homed_sims) == 1 and homed_sims[0][1]["check_objects"] is False
    np.testing.assert_allclose(homed_sims[0][0].receiver_xy, sim_fine.receiver_xy)
    assert len(verified_args) == 1 and verified_args[0][2] == "AB"

