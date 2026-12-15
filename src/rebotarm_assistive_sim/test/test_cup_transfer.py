import math
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from rebotarm_assistive_sim.physics import OVERHEAD_CAMERA, TRAY_FLOOR, CupTransfer


DM_URDF = (
    Path(__file__).resolve().parents[2]
    / "rebotarm_bringup/description/DM/urdf/ReBot_Arm_DM.urdf"
)
PICK = (0.32, -0.135)
TRAY = (0.35, 0.135)


def test_alternative_grasp_avoids_rolling_through_the_folded_wrist():
    sim = CupTransfer(DM_URDF, (0.3552, 0.1268), (0.3634, -0.1344), local_plan=False)
    start = np.deg2rad([5.19, -1.37, -5.36, 0.71, -0.01, 24.96])
    _, _, _, _, _, nominal, contacts, _ = sim._grasp_waypoints()
    assert not sim.transit_is_clear(start, nominal, contacts)

    _, _, _, _, _, alternate, contacts, _ = sim._grasp_waypoints(55.0, -50.0, start)
    assert sim.transit_is_clear(start, alternate, contacts)


def test_moveit_preview_tolerates_nominal_home_contact_and_rejects_deeper_overlap():
    sim = CupTransfer(DM_URDF, PICK, TRAY, local_plan=False, moveit_home=True)
    home = np.zeros(6)
    assert sim.sweep_collision([home], sim.data) is None

    folded_past_home = np.deg2rad([1.65, -1.41, 1.32, 1.34, 0.19, 3.22])
    assert sim.sweep_collision([folded_past_home], sim.data) is not None


def test_moveit_home_recovery_requires_shallow_contacts_to_stay_clear(monkeypatch):
    moveit_srv = pytest.importorskip("moveit_msgs.srv")
    from moveit_msgs.msg import ContactInformation
    from rebotarm_assistive_sim.moveit_transfer import HOME, MoveItTransfer

    planner = object.__new__(MoveItTransfer)
    start = HOME.copy()
    start[4] = 0.015
    touching = moveit_srv.GetStateValidity.Response(contacts=[
        ContactInformation(contact_body_1="link2", contact_body_2="link5", depth=0.0005)
    ])
    clear = moveit_srv.GetStateValidity.Response(valid=True)

    outcomes = iter((touching, clear, clear))
    monkeypatch.setattr(planner, "_state_validity", lambda *_: next(outcomes))
    path, _ = planner._recovery_path(start, start, 0.043, touching)
    np.testing.assert_array_equal(path[-1], HOME)

    outcomes = iter((clear, touching, clear))
    with pytest.raises(RuntimeError, match="出现新接触"):
        planner._recovery_path(start, start, 0.043, touching)

    touching.contacts[0].depth = 0.0051
    with pytest.raises(RuntimeError, match="起点超出自碰撞容差"):
        planner._recovery_path(start, start, 0.043, touching)

    touching.contacts[0].depth = 0.0046
    deeper = moveit_srv.GetStateValidity.Response(contacts=[
        ContactInformation(contact_body_1="link2", contact_body_2="link5", depth=0.005)
    ])
    outcomes = iter((touching, deeper, clear))
    path, _ = planner._recovery_path(start, start, 0.043, touching)
    np.testing.assert_array_equal(path[-1], HOME)

    touching.contacts[0].depth = 0.004
    outcomes = iter((deeper, clear, clear))
    with pytest.raises(RuntimeError, match="碰撞超过容差"):
        planner._recovery_path(start, start, 0.043, touching)


def test_recovery_environment_check_still_detects_table_contacts():
    sim = CupTransfer(DM_URDF, PICK, TRAY, local_plan=False, moveit_home=True)
    folded = np.deg2rad([2.87, -1.63, 1.67, 1.21, -0.01, -1.08])
    assert sim.sweep_collision([folded], sim.data) is not None
    assert sim.sweep_collision([folded], sim.data, environment_only=True) is None

    tabletop_contact = np.array([0.0, -1.5, -0.5, 1.0, 0.0, 0.0])
    assert "table" in sim.sweep_collision([tabletop_contact], sim.data, environment_only=True)


def test_j3_feedback_margin_preserves_command_bounds():
    pytest.importorskip("moveit_msgs.srv")
    from rebotarm_assistive_sim.moveit_transfer import HOME, MoveItTransfer

    sim = CupTransfer(DM_URDF, PICK, TRAY, local_plan=False)
    measured = HOME.copy()
    measured[2] = 0.0296
    np.testing.assert_array_equal(MoveItTransfer.bounded_start(sim, measured), HOME)
    assert measured[2] == 0.0296

    measured[2] = 0.036
    with pytest.raises(RuntimeError, match="joint3"):
        MoveItTransfer.bounded_start(sim, measured)

    measured[2] = 0.0296
    measured[1] = 0.003
    with pytest.raises(RuntimeError, match="joint2"):
        MoveItTransfer.bounded_start(sim, measured)


def test_fresh_cup_and_tray_can_come_from_different_camera_frames():
    pytest.importorskip("moveit_msgs.srv")
    from std_msgs.msg import String
    from rebotarm_assistive_sim.transfer_run import TransferRun

    runner = object.__new__(TransferRun)
    runner.lock = threading.RLock()
    runner.vision_lock = threading.RLock()
    runner.objects = {}
    runner.last_detection_stamp = -1
    clock = SimpleNamespace(nanoseconds=4_000_000_000)
    runner.node = SimpleNamespace(get_clock=lambda: SimpleNamespace(now=lambda: clock))
    runner._detections(String(data='{"stamp":{"sec":3,"nanosec":300000000},'
                                  '"detections":[{"label":"cup","base_frame":"base_link","base_xyz_m":[0.3,0.1,0.104]}]}'))
    runner._detections(String(data='{"stamp":{"sec":3,"nanosec":700000000},'
                                  '"detections":[{"label":"tray","base_frame":"base_link","base_xyz_m":[0.4,-0.1,0.02]}]}'))
    assert runner._fresh_objects() == ((0.3, 0.1), (0.4, -0.1))
    clock.nanoseconds += 400_000_000
    assert runner.visible_objects() == {"tray": (0.4, -0.1)}
    with pytest.raises(RuntimeError, match="杯子"):
        runner._fresh_objects()


def test_manual_home_plans_with_fixed_table_when_camera_is_offline(monkeypatch):
    moveit_srv = pytest.importorskip("moveit_msgs.srv")
    from moveit_msgs.msg import AllowedCollisionMatrix, CollisionObject
    from std_srvs.srv import Trigger
    from rebotarm_assistive_sim.moveit_transfer import HOME, MoveItTransfer
    from rebotarm_assistive_sim.node import CupTransferNode
    from rebotarm_assistive_sim.transfer_run import TransferRun

    committed = []
    planner = object.__new__(MoveItTransfer)
    monkeypatch.setattr(planner, "ready", lambda: True)
    monkeypatch.setattr(planner, "_allowed_collisions", AllowedCollisionMatrix)
    monkeypatch.setattr(planner, "_state_validity", lambda *_: moveit_srv.GetStateValidity.Response(valid=True))
    monkeypatch.setattr(planner, "_commit", lambda objects, **_: committed.extend(objects))

    runner = object.__new__(TransferRun)
    runner.node = SimpleNamespace(runner=runner, positions=(PICK, TRAY), safety_latched=False, power_transition=False,
                                  sim=SimpleNamespace(result=None))
    runner.urdf = DM_URDF
    runner.lock = threading.RLock()
    runner.stop = threading.Event()
    runner.thread = None
    runner.execute = True
    runner.vision_topic = "/tabletop/detections"
    runner.vision_lock = threading.RLock()
    runner.objects = {}
    runner.node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=0))
    runner.planner = planner
    monkeypatch.setattr(runner, "_hardware_start_ready", lambda: None)
    monkeypatch.setattr(runner, "_hardware_ready", lambda *, idle: None)
    monkeypatch.setattr(runner, "_live_joints", lambda: (HOME, 0.043))
    sent = []
    monkeypatch.setattr(runner, "_arm_step", lambda _, step, **kwargs: sent.append(step))

    assert CupTransferNode._home(runner.node, None, Trigger.Response()).success
    runner.thread.join(timeout=5)
    assert not runner.thread.is_alive()
    assert len(sent) == 1
    np.testing.assert_array_equal(sent[0].phase.path[-1], HOME)
    assert [(obj.id, obj.operation) for obj in committed] == [
        ("assistive_table", CollisionObject.ADD), ("assistive_table", CollisionObject.REMOVE),
    ]
    with pytest.raises(RuntimeError, match="等待相机识别"):
        runner.start((PICK, TRAY))


def test_motor_commands_forward_only_while_idle_and_unlocked():
    pytest.importorskip("moveit_msgs.srv")
    from std_srvs.srv import Trigger
    from rebotarm_assistive_sim.node import CupTransferNode

    sent = []

    def service(name):
        def call(_request, *, timeout_sec):
            assert node.power_transition
            sent.append(name)
            return Trigger.Response(success=True)
        return SimpleNamespace(service_is_ready=lambda: True, call=call)

    runner = SimpleNamespace(lock=threading.RLock(), controller_state=lambda: "IDLE", thread=None,
                             enable=service("enable"), disable=service("disable"))
    node = SimpleNamespace(runner=runner, safety_latched=False, active=True, auto_pending=True,
                           power_transition=False)
    assert not CupTransferNode._set_power(node, Trigger.Response(), enable=False).success
    node.active = False
    node.safety_latched = True
    assert not CupTransferNode._set_power(node, Trigger.Response(), enable=True).success
    assert sent == []

    node.safety_latched = False
    assert CupTransferNode._set_power(node, Trigger.Response(), enable=False).success
    assert CupTransferNode._set_power(node, Trigger.Response(), enable=True).success
    assert sent == ["disable", "enable"]
    assert not node.power_transition and not node.auto_pending


@pytest.mark.parametrize("has_contact", [True, False])
def test_gripper_searches_below_nominal_opening_but_requires_load(monkeypatch, has_contact):
    pytest.importorskip("moveit_msgs.srv")
    from rebotarm_assistive_sim import transfer_run

    runner = object.__new__(transfer_run.TransferRun)
    runner.gripper_zero_m = 0.0
    clock = 1.0
    motor = SimpleNamespace(position=-4.3, torque=0.0, velocity=0.0)
    requested = []

    def now():
        return clock

    def wait(duration):
        nonlocal clock
        clock += duration

    def hardware_ready():
        runner.motor = now(), motor
        return motor

    def send(_client, goal, _label):
        requested.append(goal.command.position)
        motor.position = goal.command.position
        motor.torque = 0.4 if has_contact and motor.position > -2.9 else 0.0
        wait(0.03)
        hardware_ready()
        return SimpleNamespace(reached_goal=True, stalled=False, effort=motor.torque, position=motor.position)

    monkeypatch.setattr(transfer_run, "time", SimpleNamespace(monotonic=now, sleep=wait))
    runner._hardware_ready = hardware_ready
    runner._check_stop = lambda: None
    runner._send = send
    runner.jaw = object()

    if has_contact:
        runner._gripper("Grasp")
        assert -2.9 < requested[-1] < -2.5
    else:
        with pytest.raises(RuntimeError, match="仍未确认夹住杯子"):
            runner._gripper("Grasp")
        assert -2.6 < requested[-1] < -2.5


def test_real_transfer_uses_calibrated_jaw_opening_at_same_motor_limit(monkeypatch):
    pytest.importorskip("moveit_msgs.srv")
    from rcl_interfaces.msg import ParameterType, ParameterValue
    from rcl_interfaces.srv import GetParameters
    from rebotarm_assistive_sim.moveit_transfer import HOME, joint_state
    from rebotarm_assistive_sim.physics import OPEN
    from rebotarm_assistive_sim.transfer_run import GRASP_CLOSE_MARGIN, GRASP_RADIUS, METRES_PER_MOTOR_RAD, TransferRun

    runner = object.__new__(TransferRun)
    runner.execute = True
    runner.gripper_zero_m = 0.0
    runner.driver_parameters = SimpleNamespace(service_is_ready=lambda: True, call_async=lambda request: request)
    max_open = -2.774280548095703
    result = GetParameters.Response(values=[ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=max_open)])
    monkeypatch.setattr(runner, "_wait", lambda *_: result)
    with pytest.raises(RuntimeError, match="夹杯路径需要"):
        runner._transfer((PICK, TRAY))
    runner.gripper_zero_m = 0.048 + METRES_PER_MOTOR_RAD * max_open
    runner._check_gripper_opening()
    opening = runner._jaw_motor_position(OPEN)
    closing = runner._jaw_motor_position(GRASP_RADIUS - GRASP_CLOSE_MARGIN)
    assert max_open < opening < closing < 0.0
    states = []
    runner.visual_joints = SimpleNamespace(publish=states.append)
    runner._joints(joint_state(HOME, -METRES_PER_MOTOR_RAD * max_open))
    np.testing.assert_allclose(states[0].position[-2:], (0.048, -0.048))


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
    assert sim.peak_lift > 0.10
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


def test_table_matches_bench_and_camera_covers_it():
    sim = CupTransfer(DM_URDF, PICK, TRAY)
    table = sim.model.geom("table")
    np.testing.assert_allclose(table.pos[:2] - table.size[:2], (-0.09, -0.30))
    np.testing.assert_allclose(table.pos[:2] + table.size[:2], (0.51, 0.30))
    assert table.pos[2] + table.size[2] == pytest.approx(0.0)

    camera = sim.data.camera(OVERHEAD_CAMERA)
    np.testing.assert_allclose(camera.xpos, (0.21, 0.0, 0.90))
    np.testing.assert_allclose(camera.xmat.reshape(3, 3)[:, 2], (0.0, 0.0, 1.0))
    vertical_half_span = camera.xpos[2] * math.tan(math.radians(sim.model.camera(OVERHEAD_CAMERA).fovy[0] / 2))
    assert vertical_half_span > max(table.size[:2]) + 0.05


def test_tray_overhanging_far_edge_is_rejected():
    # A tray centred here fit the previous table, whose far edge was at x=0.58.
    with pytest.raises(ValueError, match="inside the table"):
        CupTransfer(DM_URDF, PICK, (0.46, TRAY[1]))


def test_cup_collision_mesh_matches_measured_dimensions():
    sim = CupTransfer(DM_URDF, PICK, TRAY)
    assert 2 * sim.model.geom("cup_base").size[0] == pytest.approx(0.050)

    wall = sim.data.geom("cup_wall_00")
    mesh = sim.model.mesh(int(sim.model.geom_dataid[wall.id]))
    start, count = int(mesh.vertadr[0]), int(mesh.vertnum[0])
    vertices = sim.model.mesh_vert[start:start + count]
    cup_origin = sim.data.body("cup").xpos
    cup_points = vertices @ wall.xmat.reshape(3, 3).T + wall.xpos - cup_origin
    rim = cup_points[np.isclose(cup_points[:, 2], 0.104)]
    assert len(rim) == 4
    assert np.max(np.linalg.norm(rim[:, :2], axis=1)) == pytest.approx(0.075 / 2)


def test_recommend_grasp_pitch_switches_steep_for_close_cup():
    pytest.importorskip("moveit_msgs.srv")
    from rebotarm_assistive_sim.moveit_transfer import recommend_grasp_pitch

    sim = CupTransfer(DM_URDF, PICK, TRAY, local_plan=False, moveit_home=True, table_only=True)
    normal = recommend_grasp_pitch(sim, (0.35, -0.10), (0.35, 0.12), grasp_z_offset_m=0.045, place_z_offset_m=0.053,
                                   prefer_side_push=True)
    assert normal.pitch_deg == 25.0
    assert normal.strategy == "水平侧推"

    close = recommend_grasp_pitch(sim, (0.19, -0.06), (0.35, 0.12), grasp_z_offset_m=0.045, place_z_offset_m=0.053,
                                  prefer_side_push=True)
    assert close.pitch_deg is not None and close.pitch_deg >= 45.0
    assert close.strategy == "斜上抓取"

    very_close = recommend_grasp_pitch(sim, (0.15, -0.05), (0.35, 0.12), grasp_z_offset_m=0.0, place_z_offset_m=0.0,
                                       prefer_side_push=False)
    assert very_close.pitch_deg is not None and very_close.pitch_deg >= 55.0
    assert very_close.strategy == "斜上抓取"

    overhead = recommend_grasp_pitch(sim, PICK, TRAY, prefer_side_push=False)
    assert overhead.pitch_deg == 45.0
    assert overhead.strategy == "斜上抓取"


def test_dynamic_transfer_parameters_update_and_validate():
    pytest.importorskip("moveit_msgs.srv")
    from rebotarm_assistive_sim.transfer_run import TransferRun

    runner = object.__new__(TransferRun)
    runner._recommend_cache = ("stale", None)
    runner.node = SimpleNamespace(get_logger=lambda: SimpleNamespace(info=lambda *_: None))

    res = runner._on_parameters([
        SimpleNamespace(name="grasp_pitch_deg", value=55.0),
        SimpleNamespace(name="grasp_z_offset_m", value=0.042),
        SimpleNamespace(name="place_z_offset_m", value=0.050),
    ])
    assert res.successful
    assert runner.grasp_pitch_deg == 55.0
    assert runner.grasp_z_offset_m == pytest.approx(0.042)
    assert runner.place_z_offset_m == pytest.approx(0.050)
    assert runner._recommend_cache is None

    assert runner._on_parameters([SimpleNamespace(name="grasp_pitch_deg", value=0.0)]).successful
    assert runner.grasp_pitch_deg == 0.0
    assert not runner._on_parameters([SimpleNamespace(name="grasp_pitch_deg", value=10.0)]).successful
    assert not runner._on_parameters([SimpleNamespace(name="grasp_pitch_deg", value=85.0)]).successful
    assert not runner._on_parameters([SimpleNamespace(name="grasp_z_offset_m", value=0.20)]).successful
