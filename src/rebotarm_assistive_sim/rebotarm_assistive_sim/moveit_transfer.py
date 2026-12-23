"""Plan one B601 cup transfer against the shared MoveIt robot model."""

from copy import deepcopy
from dataclasses import dataclass
import math

from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Pose
from moveit_msgs.msg import (
    AllowedCollisionEntry, AttachedCollisionObject, CollisionObject, Constraints, ContactInformation,
    JointConstraint, MoveItErrorCodes, PlanningScene, PlanningSceneComponents,
)
from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan, GetPlanningScene, GetStateValidity
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .physics import ARM_JOINTS, CLOSED, CUP_HEIGHT, CUP_RIM_RADIUS, FINGERS, GRASP_HEIGHT, OPEN, TRAY_FLOOR, Phase

CUP_ID = "assistive_cup"
RECEIVER_ID = "assistive_receiver"
HEAD_ID = "assistive_head"
NECK_ID = "assistive_neck"
TOUCH_LINKS = ("finger_left_link", "finger_right_link", "end_link")
ATTACH_LINK = "end_link"
ARM_SCALE = 0.10
MIN_SPEED_SCALE = 0.5
MAX_SPEED_SCALE = 2.5
MIN_MOUTH_SAFETY_DIST_M = 0.06
MAX_MOUTH_SAFETY_DIST_M = 0.18
DEFAULT_MOUTH_SAFETY_DIST_M = 0.10
NEAR_FACE_PRE_BACKOFF_M = 0.08
NEAR_FACE_MAX_JOINT_SPEED = 0.18  # rad/s hard cap inside near-face zone
START_TOLERANCE = 0.08
J3_INDEX = ARM_JOINTS.index("joint3")
J3_UPPER_FEEDBACK_TOLERANCE = 0.15  # rad above the DM model's folded stop
# The DM SRDF's arm/home state has six zero positions.
HOME = np.zeros(len(ARM_JOINTS))
HOME_RECOVERY_WINDOW = 1.20  # rad
HOME_RECOVERY_DEPTHS = {
    ("link1", "link3"): 0.025,
    ("link1", "link4"): 0.025,
    ("link1", "link5"): 0.030,
    ("link2", "link4"): 0.035,
    ("link2", "link5"): 0.035,
    ("link2", "link6"): 0.025,
    ("link3", "link5"): 0.025,
    ("link4", "link6"): 0.025,
}
HOME_DEPTH_VARIATION = 0.0005  # m, variation between triangle contacts
HOME_SAMPLE_STEP = 0.005  # rad
POUR_SAMPLE_STEP = 0.020  # rad (~1.15 deg, ~1.5 mm at cup rim) for continuous pour collision checks
HOME_SPEED = 0.10  # rad/s
DEFAULT_RADIAL_PITCH_DEG = 25.0
SIDE_PUSH_MAX_PITCH_DEG = 35.0
MIN_GRASP_PITCH_DEG = 20.0
MAX_GRASP_PITCH_DEG = 75.0
MIN_SIDE_PUSH_CUP_RADIUS_M = 0.270
SIDE_PUSH_BACKOFF_M = 0.055
# Hardware 25 deg side-push placement forward compensation (+10 mm) to counter cup-bottom swing & sag.
HARDWARE_SIDE_PUSH_PLACE_RADIAL_M = 0.010
CANDIDATE_PITCHES_SIDE_FIRST = (25.0, 35.0, 45.0, 55.0, 65.0, 70.0)
CANDIDATE_PITCHES_STEEP_FIRST = (45.0, 55.0, 65.0, 70.0, 35.0, 25.0)


@dataclass(frozen=True)
class GraspAngleRecommendation:
    pitch_deg: float | None
    strategy: str
    reason: str
    cup_radius_m: float
    tray_radius_m: float


def _radial_orientation(xy, pitch_deg):
    yaw_rad = math.atan2(float(xy[1]), float(xy[0]))
    ori = Rotation.from_euler("ZY", [math.degrees(yaw_rad), float(pitch_deg)], degrees=True).as_matrix()
    return yaw_rad, ori


def _shift_radial(xy, offset_m):
    x, y = float(xy[0]), float(xy[1])
    off = float(offset_m)
    if abs(off) < 1e-6:
        return (x, y)
    radius = math.hypot(x, y)
    if radius < 1e-6:
        return (x, y)
    scale = (radius + off) / radius
    return (x * scale, y * scale)


def effective_radial_offset(user_radial_offset_m, pitch_deg, *, auto_compensate=True):
    """Auto-add +22 mm forward reach at >=45 deg (and +11 mm at 35 deg) on hardware so angled fingertips
    wrap around the cup center instead of pinching only the back edge; keep 25 deg at 0 mm."""
    pitch = float(pitch_deg)
    auto_off = 0.0
    if auto_compensate and pitch > DEFAULT_RADIAL_PITCH_DEG:
        auto_off = 0.022 * min(1.0, (pitch - DEFAULT_RADIAL_PITCH_DEG) / 20.0)
    return float(user_radial_offset_m) + auto_off


def effective_place_radial_offset(user_radial_offset_m, pitch_deg, *, auto_compensate=True, place_compensate=None):
    """Radial offset at placement: at 25 deg hardware side-push, add +10 mm forward compensation."""
    base = effective_radial_offset(user_radial_offset_m, pitch_deg, auto_compensate=auto_compensate)
    use_place_comp = auto_compensate if place_compensate is None else bool(place_compensate)
    if use_place_comp and float(pitch_deg) <= DEFAULT_RADIAL_PITCH_DEG + 1.0:
        return base + HARDWARE_SIDE_PUSH_PLACE_RADIAL_M
    return base


def effective_z_offset(base_z_offset_m, radius_m, pitch_deg, radial_offset_m=0.0, *, sag_compensate=True):
    """Auto-adjust gravity-sag Z offset by target radius and steep-pitch geometry.

    Hardware calibration (45 mm) is referenced at r_ref = 0.40 m (25 deg). At close radii
    (20-26 cm) J2 stands upright so gravity sag is ~18-20 mm lower, and at >=45 deg the
    angled fingertips need ~8 mm deeper descent to grip the middle of the cup body.
    """
    base = float(base_z_offset_m)
    if base <= 0.0 or not sag_compensate:
        return base
    r = max(0.10, float(radius_m))
    sag_scale = max(0.50, min(1.20, 0.44 + 0.56 * (r / 0.40) ** 2))
    z_scaled = base * sag_scale
    pitch_drop = 0.0
    if float(pitch_deg) > DEFAULT_RADIAL_PITCH_DEG:
        pitch_drop = 0.008 * min(1.0, (float(pitch_deg) - DEFAULT_RADIAL_PITCH_DEG) / 20.0)
    return max(0.015, z_scaled - pitch_drop)


def validate_serve_z_offset(value):
    offset = float(value)
    if not -0.08 <= offset <= 0.08:
        raise ValueError("serve_z_offset_m 须在 -0.08~0.08 m 之间")
    return offset


def _high_heights(grasp_z, place_z):
    return max(0.190, grasp_z + 0.065), max(0.190, place_z + 0.050)


def check_radial_pitch_feasible(
    sim,
    pick_xy,
    tray_xy,
    pitch_deg,
    *,
    grasp_z_offset_m=0.0,
    place_z_offset_m=0.0,
    grasp_radial_offset_m=0.0,
    auto_radial_compensation=True,
    pick_on_tray=False,
    place_on_tray=True,
    ik_data=None,
    limits=None,
):
    """Return True if IK and table/self collision checks pass for pick and place at pitch_deg."""
    pitch = float(pitch_deg)
    if not MIN_GRASP_PITCH_DEG <= pitch <= MAX_GRASP_PITCH_DEG:
        return False
    r_cup = math.hypot(float(pick_xy[0]), float(pick_xy[1]))
    side_push = pitch <= SIDE_PUSH_MAX_PITCH_DEG
    if side_push and r_cup < MIN_SIDE_PUSH_CUP_RADIUS_M:
        return False
    eff_radial = effective_radial_offset(grasp_radial_offset_m, pitch, auto_compensate=auto_radial_compensation)
    eff_place_radial = effective_place_radial_offset(
        grasp_radial_offset_m, pitch, auto_compensate=auto_radial_compensation,
    )
    pick_x, pick_y = _shift_radial(pick_xy, eff_radial)
    tray_x, tray_y = _shift_radial(tray_xy, eff_place_radial)
    r_tray = math.hypot(tray_x, tray_y)

    eff_grasp_z = effective_z_offset(
        grasp_z_offset_m, r_cup, pitch, eff_radial, sag_compensate=auto_radial_compensation,
    )
    eff_place_z = effective_z_offset(
        place_z_offset_m, r_tray, pitch, eff_place_radial, sag_compensate=auto_radial_compensation,
    )
    pick_base_z = TRAY_FLOOR if pick_on_tray else 0.0
    place_base_z = TRAY_FLOOR if place_on_tray else 0.0
    grasp_z = GRASP_HEIGHT + pick_base_z + eff_grasp_z
    place_z = GRASP_HEIGHT + place_base_z + 0.008 + eff_place_z
    if not auto_radial_compensation:
        place_z = max(place_z, place_base_z + (grasp_z - pick_base_z) + 0.006)
    pick_high_z, place_high_z = _high_heights(grasp_z, place_z)

    grasp_yaw, grasp_ori = _radial_orientation((pick_x, pick_y), pitch)
    place_yaw, place_ori = _radial_orientation((tray_x, tray_y), pitch)

    if limits is None:
        limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
    data = mujoco.MjData(sim.model) if ik_data is None else ik_data
    data.qpos[sim.finger_qpos] = (OPEN, -OPEN)

    pick_seed = np.array([grasp_yaw, -0.85, -1.0, 0.35, 0.0, 0.0])
    place_seed = np.array([place_yaw, -0.85, -1.0, 0.35, 0.0, 0.0])
    try:
        q_pick_high = sim._solve(np.array((pick_x, pick_y, pick_high_z)), grasp_ori, pick_seed, data, limits)
        q_pick = sim._solve(np.array((pick_x, pick_y, grasp_z)), grasp_ori, q_pick_high, data, limits)
        check_qs = [q_pick_high, q_pick]
        if side_push:
            r_pre = r_cup - SIDE_PUSH_BACKOFF_M
            pre_push = np.array((r_pre * math.cos(grasp_yaw), r_pre * math.sin(grasp_yaw), grasp_z))
            pre_high = np.array((r_pre * math.cos(grasp_yaw), r_pre * math.sin(grasp_yaw), pick_high_z))
            q_pre_high = sim._solve(pre_high, grasp_ori, q_pick_high, data, limits)
            q_pre = sim._solve(pre_push, grasp_ori, q_pre_high, data, limits)
            check_qs.extend((q_pre_high, q_pre))
        q_place_high = sim._solve(np.array((tray_x, tray_y, place_high_z)), place_ori, place_seed, data, limits)
        q_place = sim._solve(np.array((tray_x, tray_y, place_z)), place_ori, q_place_high, data, limits)
        check_qs.extend((q_place_high, q_place))
    except ValueError:
        return False

    return sim.sweep_collision(check_qs, data) is None


def recommend_grasp_pitch(
    sim,
    pick_xy,
    tray_xy,
    *,
    grasp_z_offset_m=0.0,
    place_z_offset_m=0.0,
    grasp_radial_offset_m=0.0,
    prefer_side_push=True,
    auto_radial_compensation=True,
    pick_on_tray=False,
    place_on_tray=True,
):
    """Recommend a reachable, collision-free grasp pitch angle for the current cup and tray."""
    r_cup = math.hypot(float(pick_xy[0]), float(pick_xy[1]))
    r_tray = math.hypot(float(tray_xy[0]), float(tray_xy[1]))
    limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
    ik_data = mujoco.MjData(sim.model)
    candidates = CANDIDATE_PITCHES_SIDE_FIRST if prefer_side_push else CANDIDATE_PITCHES_STEEP_FIRST

    for pitch in candidates:
        if check_radial_pitch_feasible(
            sim, pick_xy, tray_xy, pitch,
            grasp_z_offset_m=grasp_z_offset_m,
            place_z_offset_m=place_z_offset_m,
            grasp_radial_offset_m=grasp_radial_offset_m,
            auto_radial_compensation=auto_radial_compensation,
            pick_on_tray=pick_on_tray,
            place_on_tray=place_on_tray,
            ik_data=ik_data,
            limits=limits,
        ):
            strategy = "水平侧推" if pitch <= SIDE_PUSH_MAX_PITCH_DEG else "斜上抓取"
            if prefer_side_push and pitch > SIDE_PUSH_MAX_PITCH_DEG:
                reason = f"距底座 {r_cup * 100:.0f} cm，25° 不可达，推荐 {pitch:.0f}° {strategy}"
            elif prefer_side_push and pitch > DEFAULT_RADIAL_PITCH_DEG:
                reason = f"距底座 {r_cup * 100:.0f} cm，25° 受限，推荐 {pitch:.0f}° {strategy}"
            else:
                reason = f"距底座 {r_cup * 100:.0f} cm，推荐 {pitch:.0f}° {strategy}"
            return GraspAngleRecommendation(pitch, strategy, reason, r_cup, r_tray)

    return GraspAngleRecommendation(
        None, "", f"距底座 {r_cup * 100:.0f} cm，20°~75° 均不可达或存在碰撞", r_cup, r_tray,
    )


def joint_state(q, jaw):
    return JointState(name=list(ARM_JOINTS + FINGERS), position=[*map(float, q), jaw, -jaw])


def _pose(xyz, xyzw=(0.0, 0.0, 0.0, 1.0)):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = map(float, xyz)
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, xyzw)
    return pose


def _collision_object(name, frame, kind, dimensions, xyz, xyzw=(0.0, 0.0, 0.0, 1.0)):
    obj = CollisionObject(id=name, operation=CollisionObject.ADD)
    obj.header.frame_id = frame
    obj.pose = _pose(xyz, xyzw)
    obj.primitives = [SolidPrimitive(type=kind, dimensions=list(map(float, dimensions)))]
    obj.primitive_poses = [_pose((0.0, 0.0, 0.0))]
    return obj


def _remove(name):
    return CollisionObject(id=name, operation=CollisionObject.REMOVE)


def _duration(seconds):
    ns = round(seconds * 1_000_000_000)
    return Duration(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def _cup(frame, xyz, xyzw=(0.0, 0.0, 0.0, 1.0)):
    # Leave 1 mm under the planning primitive so support contact is modeled in MuJoCo.
    return _collision_object(CUP_ID, frame, SolidPrimitive.CYLINDER,
                             (CUP_HEIGHT - 0.002, CUP_RIM_RADIUS), xyz, xyzw)


def _head_obstacles(mouth_xyz):
    """Build MoveIt head + neck collision obstacles behind mouth_xyz (user seated at +X facing -X)."""
    mx, my, mz = map(float, mouth_xyz)
    head = _collision_object(
        HEAD_ID, "base_link", SolidPrimitive.SPHERE,
        (0.088,), (mx + 0.095, my, mz + 0.040),
    )
    neck_h = max(0.10, mz - 0.04)
    neck = _collision_object(
        NECK_ID, "base_link", SolidPrimitive.CYLINDER,
        (neck_h, 0.060), (mx + 0.105, my, neck_h * 0.5),
    )
    return [head, neck]


@dataclass(frozen=True)
class TransferStep:
    phase: Phase
    trajectory: JointTrajectory | None = None


class MoveItTransfer:
    speed_scale = 1.0

    def __init__(self, node, group, wait):
        self.wait = wait
        self.speed_scale = 1.0
        self.motion = node.create_client(GetMotionPlan, "/plan_kinematic_path", callback_group=group)
        self.apply = node.create_client(ApplyPlanningScene, "/apply_planning_scene", callback_group=group)
        self.scene = node.create_client(GetPlanningScene, "/get_planning_scene", callback_group=group)
        self.validity = node.create_client(GetStateValidity, "/check_state_validity", callback_group=group)

    def ready(self):
        return all(client.service_is_ready() for client in (self.motion, self.apply, self.scene, self.validity))

    def _commit(self, objects=(), attached=(), acm=None, *, cleanup=False):
        scene = PlanningScene(is_diff=True)
        scene.world.collision_objects = list(objects)
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects = list(attached)
        if acm is not None:
            scene.allowed_collision_matrix = acm
        for attempt in range(3):
            response = self.wait(self.apply.call_async(ApplyPlanningScene.Request(scene=scene)),
                                 4.0, "MoveIt planning scene", ignore_stop=cleanup)
            if response.success:
                return
            if cleanup or attempt == 2:
                raise RuntimeError("MoveIt rejected the tabletop planning scene")
            import time
            time.sleep(0.35)

    @staticmethod
    def _support(sim):
        objects = [
            _collision_object("assistive_" + geom.name, "base_link", SolidPrimitive.BOX,
                              2.0 * geom.size, sim.data.geom(i).xpos)
            for i in range(sim.model.ngeom)
            if (geom := sim.model.geom(i)).name == "table" or geom.name.startswith("tray_")
        ]
        receiver = getattr(sim, "receiver_xy", None)
        if receiver is not None:
            # Only the source is ever attached or allowed to touch the gripper.
            objects.append(_collision_object(
                RECEIVER_ID, "base_link", SolidPrimitive.CYLINDER,
                (CUP_HEIGHT, CUP_RIM_RADIUS), (*receiver, CUP_HEIGHT / 2),
            ))
        return objects

    @staticmethod
    def _allow_contacts(acm, pairs):
        # MoveIt PlanningScene diffs carry the entire ACM, including its SRDF entries.
        for first, second in pairs:
            indices = []
            for name in (first, second):
                if name not in acm.entry_names:
                    for row in acm.entry_values:
                        row.enabled.append(False)
                    acm.entry_names.append(name)
                    acm.entry_values.append(AllowedCollisionEntry(enabled=[False] * len(acm.entry_names)))
                indices.append(acm.entry_names.index(name))
            i, j = indices
            acm.entry_values[i].enabled[j] = True
            acm.entry_values[j].enabled[i] = True
        return acm

    def _state_validity(self, q, jaw):
        request = GetStateValidity.Request(group_name="arm")
        request.robot_state.is_diff = True
        request.robot_state.joint_state = joint_state(q, jaw)
        return self.wait(self.validity.call_async(request), 4.0, "MoveIt state validity")

    def _validate_states_batch(self, samples, jaw, *, batch_size=8):
        """Validate a sequence of joint states, pipelining async MoveIt RPCs when live."""
        # Fall back to direct _state_validity calls when mocked in unit tests.
        if (
            getattr(self, "validity", None) is None
            or "_state_validity" in getattr(self, "__dict__", {})
        ):
            for sample in samples:
                state = self._state_validity(sample, jaw)
                if not state.valid:
                    return state
            return None
        for idx in range(0, len(samples), batch_size):
            chunk = samples[idx:idx + batch_size]
            futures = []
            for sample in chunk:
                request = GetStateValidity.Request(group_name="arm")
                request.robot_state.is_diff = True
                request.robot_state.joint_state = joint_state(sample, jaw)
                futures.append(self.validity.call_async(request))
            for future in futures:
                state = self.wait(future, 4.0, "MoveIt state validity")
                if not state.valid:
                    return state
        return None

    def _check_start(self, q, jaw):
        result = self._state_validity(q, jaw)
        if not result.valid:
            if np.max(np.abs(np.asarray(q)[2:5] - HOME[2:5])) <= HOME_RECOVERY_WINDOW and self._recovery_contacts(result):
                return
            contacts = sorted({" / ".join(sorted((c.contact_body_1, c.contact_body_2))) for c in result.contacts})
            raise RuntimeError("MoveIt 起始姿态碰撞：" + "; ".join(contacts) if contacts else "MoveIt 起始姿态无效")

    def _allowed_collisions(self):
        return self.wait(self.scene.call_async(GetPlanningScene.Request(
            components=PlanningSceneComponents(components=PlanningSceneComponents.ALLOWED_COLLISION_MATRIX),
        )), 4.0, "MoveIt allowed collisions").scene.allowed_collision_matrix

    @staticmethod
    def _samples(start, goal, *, step=HOME_SAMPLE_STEP):
        count = int(np.ceil(np.max(np.abs(goal - start)) / float(step)))
        return np.linspace(start, goal, count + 1)

    @staticmethod
    def bounded_start(sim, actual):
        limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
        bounded = np.clip(actual, limits[:, 0], limits[:, 1])
        error = np.abs(actual - bounded)
        excess = error - START_TOLERANCE
        if actual[J3_INDEX] > limits[J3_INDEX, 1]:
            excess[J3_INDEX] = error[J3_INDEX] - J3_UPPER_FEEDBACK_TOLERANCE
        joint = int(np.argmax(excess))
        if excess[joint] > 0:
            raise RuntimeError(
                f"真机 {ARM_JOINTS[joint]} 反馈 {actual[joint]:+.4f} rad 超出模型限位 "
                f"[{limits[joint, 0]:+.4f}, {limits[joint, 1]:+.4f}] rad，请检查关节零位标定"
            )
        return bounded

    @staticmethod
    def _recovery_contacts(result):
        depths = {}
        for contact in result.contacts:
            pair = tuple(sorted((contact.contact_body_1, contact.contact_body_2)))
            if (pair not in HOME_RECOVERY_DEPTHS
                    or contact.body_type_1 != ContactInformation.ROBOT_LINK
                    or contact.body_type_2 != ContactInformation.ROBOT_LINK
                    or not 0 <= contact.depth <= HOME_RECOVERY_DEPTHS[pair]):
                return {}
            depths[pair] = max(depths.get(pair, 0.0), contact.depth)
        return depths

    @staticmethod
    def _contact_details(result):
        return ", ".join(sorted({
            f"{c.contact_body_1}/{c.contact_body_2} {c.depth * 1000:.1f} mm"
            for c in result.contacts
        }))

    def _recovery_path(self, actual, start, jaw, initial):
        initial_depths = self._recovery_contacts(initial)
        if not initial_depths or np.max(np.abs(actual - HOME)) > HOME_RECOVERY_WINDOW:
            raise RuntimeError(f"回正起点超出自碰撞容差范围：{self._contact_details(initial) or '姿态无效'}")
        remaining = True
        for q in (*self._samples(actual, start)[1:], *self._samples(start, HOME)[1:]):
            result = self._state_validity(q, jaw)
            if result.valid:
                remaining = False
                continue
            contacts = self._recovery_contacts(result)
            if not contacts or any(depth > HOME_RECOVERY_DEPTHS[pair] for pair, depth in contacts.items()):
                raise RuntimeError(f"回正路径碰撞超过容差或出现新接触：{self._contact_details(result) or '姿态无效'}")
            remaining = True
        if remaining:
            raise RuntimeError("回正目标仍有自碰撞")
        home_speed = HOME_SPEED * float(np.clip(self.speed_scale, MIN_SPEED_SCALE, 2.0))
        duration = max(1.2, np.max(np.abs(actual - HOME)) / home_speed)
        if not np.array_equal(actual, start):
            # Hold the bounded target before moving the other joints.
            return np.array([start, start, HOME]), [0.0, 0.5, 0.5 + duration]
        return np.array([start, HOME]), [0.0, duration]

    def _unpinch_folded_start(self, sim, actual, start, jaw, initial):
        """Clear a shallow folded-home self-contact (e.g. link2/link5 0.7 mm when joint1/joint2/joint6
        are away from zero) by gently opening joint3/joint4 in place while keeping joint1/joint2/joint6 fixed."""
        initial_depths = self._recovery_contacts(initial)
        if not initial_depths or np.max(np.abs(actual[2:5] - HOME[2:5])) > HOME_RECOVERY_WINDOW:
            raise RuntimeError(f"回正起点超出自碰撞容差范围：{self._contact_details(initial) or '姿态无效'}")
        limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
        candidates = (
            np.array([start[0], start[1], min(start[2], -0.05), min(start[3], -0.05), 0.0, start[5]]),
            np.array([start[0], start[1], min(start[2], -0.10), min(start[3], -0.10), 0.0, start[5]]),
            np.array([start[0], start[1], min(start[2], -0.18), min(start[3], -0.15), 0.0, 0.0]),
            np.array([start[0], start[1], min(start[2], -0.30), min(start[3], -0.25), 0.0, 0.0]),
        )
        last_reason = self._contact_details(initial) or "姿态无效"
        for cand in candidates:
            q_clear = np.clip(cand, limits[:, 0], limits[:, 1])
            ok = True
            for q in (*self._samples(actual, start)[1:], *self._samples(start, q_clear)[1:]):
                result = self._state_validity(q, jaw)
                if result.valid:
                    continue
                contacts = self._recovery_contacts(result)
                if not contacts or any(depth > HOME_RECOVERY_DEPTHS[pair] for pair, depth in contacts.items()):
                    last_reason = self._contact_details(result) or "姿态无效"
                    ok = False
                    break
            if ok and self._state_validity(q_clear, jaw).valid:
                return q_clear
        raise RuntimeError(f"回正起点展开解困失败：{last_reason}")

    def plan_home(self, sim, actual, jaw, *, table_only=False, cup_on_tray=False, cup_xy=None):
        start = self.bounded_start(sim, actual)
        original = self._allowed_collisions()
        support = self._support(sim)
        if table_only:
            world = [obj for obj in support if obj.id == "assistive_table"]
        elif cup_xy is not None:
            base_z = TRAY_FLOOR if cup_on_tray else 0.0
            world = [*support, _cup("base_link", (*cup_xy, base_z + CUP_HEIGHT / 2))]
        elif cup_on_tray:
            world = [*support, _cup("base_link", (*sim.tray, TRAY_FLOOR + CUP_HEIGHT / 2))]
        else:
            pick_base_z = TRAY_FLOOR if getattr(sim, "pick_on_tray", False) else 0.0
            world = [*support, _cup("base_link", (*sim.pick, pick_base_z + CUP_HEIGHT / 2))]
        mounted = self._allow_contacts(deepcopy(original), [("base_link", "assistive_table")])
        try:
            self._commit(world, acm=mounted)
            self._check_start(HOME, jaw)
            initial = self._state_validity(actual, jaw)
            unpinch_prefix = None
            plan_start = start
            if not initial.valid:
                if np.max(np.abs(actual - HOME)) <= HOME_RECOVERY_WINDOW:
                    path, times = self._recovery_path(actual, start, jaw, initial)
                    if table_only or cup_on_tray:
                        times = [2 * stamp for stamp in times]
                    min_home_time = max(1.0, 2.0 / float(np.clip(self.speed_scale, MIN_SPEED_SCALE, MAX_SPEED_SCALE)))
                    step = self._timed_step("Home", path, times, jaw, min_home_time)
                    data = mujoco.MjData(sim.model)
                    data.qpos[sim.finger_qpos] = (jaw, -jaw)
                    sweep = [actual, *step.phase.path]
                    for first, last in zip(sweep, sweep[1:]):
                        if collision := sim.sweep_collision(
                            self._samples(first, last), data, environment_only=True,
                        ):
                            raise RuntimeError(f"MuJoCo 回正路径碰撞：{collision}")
                    return step
                q_clear = self._unpinch_folded_start(sim, actual, start, jaw, initial)
                unpinch_prefix = (start, q_clear)
                plan_start = q_clear
            else:
                if not np.array_equal(actual, start):
                    for q in self._samples(actual, start)[1:]:
                        self._check_start(q, jaw)
            if unpinch_prefix is None and np.max(np.abs(plan_start - HOME)) < 1e-4:
                step = self._timed_step("Home", (start, HOME), [0.0, 0.3], jaw, 0.3, hold_tail=0.04)
            else:
                scale = float(np.clip(self.speed_scale, MIN_SPEED_SCALE, MAX_SPEED_SCALE))
                min_home_time = max(1.0, (2.2 if (table_only or cup_on_tray) else 1.6) / scale)
                max_vel = float(np.clip((0.40 if (table_only or cup_on_tray) else 0.50) * scale, 0.20, 1.10))
                data = mujoco.MjData(sim.model)
                data.qpos[sim.finger_qpos] = (jaw, -jaw)
                if unpinch_prefix is not None:
                    for first, last in ((actual, start), unpinch_prefix):
                        if collision := sim.sweep_collision(
                            self._samples(first, last), data, environment_only=True,
                        ):
                            raise RuntimeError(f"MuJoCo 回正展开路径碰撞：{collision}")
                pre_home = np.array([0.0, -0.35, -0.35, -0.15, 0.0, 0.0])
                last_error = None
                step = None
                for attempt in range(3):
                    try:
                        if attempt < 2:
                            planned, _offsets = self._segment(plan_start, HOME, jaw, "Home")
                            main_path = [plan_start, *planned[1:], HOME]
                        else:
                            if not self._state_validity(pre_home, jaw).valid:
                                break
                            leg1, _ = self._segment(plan_start, pre_home, jaw, "HomePre")
                            leg2, _ = self._segment(pre_home, HOME, jaw, "Home")
                            main_path = [plan_start, *leg1[1:], *leg2[1:], HOME]
                    except RuntimeError as exc:
                        last_error = str(exc)
                        continue
                    collision = None
                    # MoveIt exact triangle meshes already validated robot self-collision along main_path;
                    # check MuJoCo strictly for table/cup/environment collisions to avoid convex-hull false positives.
                    for first, last in zip(main_path, main_path[1:]):
                        if collision := sim.sweep_collision(
                            self._samples(first, last), data, environment_only=True,
                        ):
                            break
                    if collision is not None:
                        last_error = f"MuJoCo 回正路径碰撞：{collision}"
                        continue
                    raw_path = [start, *main_path] if unpinch_prefix is not None else main_path
                    smooth_pts, smooth_times = self._retime_continuous(
                        raw_path, min_home_time, max_joint_speed=max_vel
                    )
                    cand = self._timed_step("Home", smooth_pts, smooth_times, jaw, min_home_time, hold_tail=0.04)
                    sweep = [actual, *cand.phase.path]
                    for first, last in zip(sweep, sweep[1:]):
                        if collision := sim.sweep_collision(
                            self._samples(first, last), data, environment_only=True,
                        ):
                            break
                    if collision is None:
                        step = cand
                        break
                    last_error = f"MuJoCo 回正路径碰撞：{collision}"
                if step is None:
                    # Final slow direct homing fallback if OMPL struggled, still strictly verified
                    # against table/environment collisions in MuJoCo.
                    raw_fallback = [start, HOME] if unpinch_prefix is None else [start, plan_start, HOME]
                    smooth_pts, smooth_times = self._retime_continuous(
                        raw_fallback, min_home_time * 1.4, max_joint_speed=min(0.30, max_vel),
                    )
                    cand = self._timed_step("Home", smooth_pts, smooth_times, jaw, min_home_time * 1.4, hold_tail=0.04)
                    sweep = [actual, *cand.phase.path]
                    env_col = None
                    for first, last in zip(sweep, sweep[1:]):
                        if env_col := sim.sweep_collision(
                            self._samples(first, last), data, environment_only=True,
                        ):
                            break
                    if env_col is None:
                        return cand
                    raise RuntimeError(last_error or f"MuJoCo 回正路径碰撞：{env_col}")
                return step
            data = mujoco.MjData(sim.model)
            data.qpos[sim.finger_qpos] = (jaw, -jaw)
            sweep = [actual, *step.phase.path]
            for first, last in zip(sweep, sweep[1:]):
                # Recovery samples already use MoveIt's triangle meshes for all self-contacts.
                if collision := sim.sweep_collision(
                    self._samples(first, last), data, environment_only=not initial.valid,
                ):
                    raise RuntimeError(f"MuJoCo 回正路径碰撞：{collision}")
            return step
        finally:
            self._commit([_remove(obj.id) for obj in world], acm=original, cleanup=True)

    def _segment(self, start, goal, jaw, stage):
        msg = GetMotionPlan.Request()
        request = msg.motion_plan_request
        request.group_name = "arm"
        request.pipeline_id = "ompl"
        request.planner_id = "RRTConnect"
        request.allowed_planning_time = 3.0
        request.num_planning_attempts = 2
        scale = float(np.clip(ARM_SCALE * self.speed_scale, 0.04, 0.35))
        request.max_velocity_scaling_factor = scale
        request.max_acceleration_scaling_factor = scale
        request.start_state.is_diff = True
        request.start_state.joint_state = joint_state(start, jaw)
        request.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=name, position=float(value),
                            tolerance_above=0.0003, tolerance_below=0.0003, weight=1.0)
            for name, value in zip(ARM_JOINTS, goal)
        ])]
        result = self.wait(self.motion.call_async(msg), 8.0, f"MoveIt {stage}").motion_plan_response
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f"MoveIt {stage} failed ({result.error_code.val}) {result.error_code.message}")
        trajectory = result.trajectory.joint_trajectory
        if set(trajectory.joint_names) != set(ARM_JOINTS) or len(trajectory.joint_names) != len(ARM_JOINTS):
            raise RuntimeError(f"MoveIt {stage} returned unexpected joints")
        order = [trajectory.joint_names.index(name) for name in ARM_JOINTS]
        path = np.asarray([list(point.positions) for point in trajectory.points])
        times = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in trajectory.points])
        if (path.shape != (len(times), len(ARM_JOINTS)) or not len(times)
                or not np.all(np.isfinite(path)) or times[0] != 0.0 or np.any(np.diff(times) <= 0.0)):
            raise RuntimeError(f"MoveIt {stage} returned an invalid timed trajectory")
        path = path[:, order]
        if np.max(np.abs(path[0] - start)) > START_TOLERANCE or np.max(np.abs(path[-1] - goal)) > START_TOLERANCE:
            raise RuntimeError(f"MoveIt {stage} changed a trajectory endpoint")
        return path, times

    @staticmethod
    def _retime_continuous(points, minimum_time, max_joint_speed=0.75, ramp_fraction=0.15):
        """Re-parameterize a concatenated collision-free joint polyline into one C1 continuous motion.

        Eliminates the repeated accelerate->stop->accelerate jerks at intermediate MoveIt
        sub-waypoints while staying strictly on the verified joint-space polyline.
        """
        raw = np.asarray(points, dtype=np.float64)
        if len(raw) < 2:
            return raw, np.array([0.0], dtype=np.float64)
        kept = [raw[0]]
        for q in raw[1:]:
            if np.max(np.abs(q - kept[-1])) >= 1e-6:
                kept.append(q)
        pts = np.asarray(kept, dtype=np.float64)
        if len(pts) < 2:
            return pts, np.array([0.0], dtype=np.float64)

        diffs = np.diff(pts, axis=0)
        seg_arc = np.linalg.norm(diffs, axis=1)
        cum_s = np.concatenate(([0.0], np.cumsum(seg_arc)))
        total_arc = float(cum_s[-1])
        if total_arc < 1e-6:
            return pts[[0, -1]], np.array([0.0, max(0.2, float(minimum_time))], dtype=np.float64)

        # Total joint travel bound keeps per-joint peak velocity smooth and hardware-safe.
        total_max_joint = float(np.sum(np.max(np.abs(diffs), axis=1)))
        r = float(np.clip(ramp_fraction, 0.05, 0.35))
        peak_factor = 1.0 / (1.0 - r)
        safe_time = (total_max_joint * peak_factor) / max(0.15, float(max_joint_speed))
        duration = max(float(minimum_time), safe_time)

        steps = max(12, int(math.ceil(duration / 0.04)))
        times = np.linspace(0.0, duration, steps + 1)
        tau = times / duration
        area = 1.0 - r
        u = np.empty_like(tau)
        low = tau < r
        high = tau > (1.0 - r)
        mid = ~(low | high)
        u[low] = (0.5 * tau[low] - (r / (2.0 * math.pi)) * np.sin(math.pi * tau[low] / r)) / area
        u[mid] = (tau[mid] - 0.5 * r) / area
        xi = 1.0 - tau[high]
        u[high] = 1.0 - (0.5 * xi - (r / (2.0 * math.pi)) * np.sin(math.pi * xi / r)) / area
        u = np.clip(u, 0.0, 1.0)
        u[0], u[-1] = 0.0, 1.0

        s_samples = u * total_arc
        resampled = np.column_stack([np.interp(s_samples, cum_s, pts[:, j]) for j in range(pts.shape[1])])
        resampled[0] = pts[0]
        resampled[-1] = pts[-1]
        return resampled, times

    def _motion_step(self, name, start, targets, jaw, minimum_time, *, near_face=False):
        points = [np.asarray(start)]
        for goal in targets:
            if np.max(np.abs(points[-1] - goal)) < 0.0001:
                continue
            path, _offsets = self._segment(points[-1], goal, jaw, name)
            points.extend(path[1:])
        scale = float(np.clip(self.speed_scale, MIN_SPEED_SCALE, MAX_SPEED_SCALE))
        if near_face:
            # Hard near-face safety speed cap: never sped up even when global speed > 100%.
            slow_scale = min(1.0, scale)
            scaled_min = max(2.2, float(minimum_time) / slow_scale)
            max_vel = min(NEAR_FACE_MAX_JOINT_SPEED, 0.55 * slow_scale)
        else:
            scaled_min = max(0.6, float(minimum_time) / scale)
            max_vel = float(np.clip(0.55 * scale, 0.25, 1.35))
        smooth_pts, smooth_times = self._retime_continuous(points, scaled_min, max_joint_speed=max_vel)
        return self._timed_step(name, smooth_pts, smooth_times, jaw, scaled_min, hold_tail=0.04)

    @staticmethod
    def _timed_step(name, points, times, jaw, minimum_time, hold_tail=0.30):
        points = list(points)
        times = list(times)
        if times[-1] > 0:
            scale = max(1.0, minimum_time / times[-1])
            times = [stamp * scale for stamp in times]
        if hold_tail > 0.0:
            points.append(points[-1])
            times.append(max(minimum_time, times[-1]) + float(hold_tail))
        trajectory = JointTrajectory(joint_names=list(ARM_JOINTS), points=[
            JointTrajectoryPoint(positions=q.tolist(), time_from_start=_duration(stamp))
            for q, stamp in zip(points, times)
        ])
        return TransferStep(Phase(name, times[-1], np.asarray(points), jaw, jaw, np.asarray(times)), trajectory)

    def _grasp_targets(self, sim, start):
        # With the wrist rolled positively, a rotation back to the nominal grasp can
        # pass through link4/link6. Try a different yaw while keeping the jaw level.
        variants = [(), (55.0, -50.0, start), (65.0, -50.0, start), (75.0, -50.0, start)]
        nominal = None
        for variant in variants:
            try:
                targets = sim._grasp_waypoints(*variant)
                pick, place, pick_high, place_high, orientation, high_q, data, limits = targets
                if not variant:
                    nominal = targets
                if not sim.transit_is_clear(start, high_q, data):
                    continue
                q = high_q
                for xyz in (pick, pick_high, place_high, place):
                    q = sim._solve(xyz, orientation, q, data, limits)
                return targets
            except ValueError:
                continue
        if nominal is None:
            raise RuntimeError("No reachable grasp orientation for this cup and tray")
        return nominal

    def plan(self, sim, start, actual_opening, *, actual_start=None):
        original = self._allowed_collisions()
        # The fixed base is bolted to the table and that interface is intentional.
        mounted = self._allow_contacts(deepcopy(original), [("base_link", "assistive_table")])
        touch = self._allow_contacts(deepcopy(mounted), [(CUP_ID, link) for link in TOUCH_LINKS])
        support = self._support(sim)
        detached = AttachedCollisionObject(link_name=ATTACH_LINK, object=_remove(CUP_ID))

        def at(name, first, last, jaw, minimum_time, subdivisions, seed):
            targets = []
            for xyz in np.linspace(first, last, subdivisions + 1)[1:]:
                seed = sim._solve(xyz, orientation, seed, data, limits)
                targets.append(seed)
            return self._motion_step(name, steps[-1].phase.path[-1], targets, jaw, minimum_time)

        def hold(name, seconds, q, jaw_start, jaw_end):
            return TransferStep(Phase(name, seconds, np.asarray(q).reshape(1, -1), jaw_start, jaw_end))

        carrying = False
        try:
            self._commit([*support, _cup("base_link", (*sim.pick, CUP_HEIGHT / 2))], acm=mounted)
            if actual_start is not None and not np.array_equal(actual_start, start):
                self._check_start(actual_start, actual_opening)
                self._check_start(actual_start, OPEN)
            self._check_start(start, actual_opening)
            self._check_start(start, OPEN)
            pick, place, pick_high, place_high, orientation, high_q, data, limits = self._grasp_targets(sim, start)
            steps = [hold("Open", 1.5, start, actual_opening, OPEN)]
            steps.append(self._motion_step("Transit", start, [high_q], OPEN, 3.0))
            self._commit(acm=touch)
            steps.append(at("Approach", pick_high, pick, OPEN, 2.4, 4, high_q))
            q = steps[-1].phase.path[-1]
            steps.append(hold("Grasp", 1.5, q, OPEN, CLOSED))
            # The cup's world-up pose at grasp, expressed in the end_link frame.
            cup_center = np.array((*sim.pick, CUP_HEIGHT / 2))
            tcp_offset = np.array((-0.016, 0.0, 0.0))
            attached_cup = _cup(ATTACH_LINK, tcp_offset + orientation.T @ (cup_center - pick),
                                Rotation.from_matrix(orientation.T).as_quat())
            self._commit(attached=[AttachedCollisionObject(
                link_name=ATTACH_LINK, object=attached_cup, touch_links=list(TOUCH_LINKS),
            )], acm=mounted)
            carrying = True
            steps.append(at("Lift", pick, pick_high, CLOSED, 2.4, 4, q))
            steps.append(at("Transfer", pick_high, place_high, CLOSED, 3.0, 6,
                            steps[-1].phase.path[-1]))
            steps.append(at("Lower", place_high, place, CLOSED, 2.5, 4,
                            steps[-1].phase.path[-1]))
            q = steps[-1].phase.path[-1]
            steps.append(hold("Release", 1.5, q, CLOSED, OPEN))
            # Plan retreat with the released cup seated on the tray.
            self._commit([_cup("base_link", (*sim.tray, TRAY_FLOOR + CUP_HEIGHT / 2))],
                         [detached], touch)
            carrying = False
            steps.append(at("Retreat", place, place_high, OPEN, 2.1, 4, q))
            steps.append(hold("Settle", 1.0, steps[-1].phase.path[-1], OPEN, OPEN))
            return steps
        finally:
            self._commit([_remove(obj.id) for obj in support] + [_remove(CUP_ID)],
                         [detached] if carrying else [], original,
                         cleanup=True)

    def plan_pregrasp(self, sim, start, actual_opening, *, actual_start=None, view_offset_xy=(-0.055, 0.0),
                      obs_height_m=0.175, radial_pitch_deg=25.0, include_open=True):
        """Plan optional Open + Transit to radial observation pose behind sim.pick."""
        original = self._allowed_collisions()
        mounted = self._allow_contacts(deepcopy(original), [("base_link", "assistive_table")])
        support = self._support(sim)
        pick_base_z = TRAY_FLOOR if getattr(sim, "pick_on_tray", False) else 0.0
        try:
            self._commit([*support, _cup("base_link", (*sim.pick, pick_base_z + CUP_HEIGHT / 2))], acm=mounted)
            if actual_start is not None and not np.array_equal(actual_start, start):
                self._check_start(actual_start, actual_opening)
                self._check_start(actual_start, OPEN)
            self._check_start(start, actual_opening)
            self._check_start(start, OPEN)
            yaw_rad = math.atan2(float(sim.pick[1]), float(sim.pick[0]))
            orientation = Rotation.from_euler("ZY", [math.degrees(yaw_rad), float(radial_pitch_deg)],
                                              degrees=True).as_matrix()
            c, s = math.cos(yaw_rad), math.sin(yaw_rad)
            rot2d = np.array([[c, -s], [s, c]], dtype=np.float64)
            world_offset_xy = tuple((rot2d @ np.asarray(view_offset_xy, dtype=np.float64)).tolist())
            limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
            data = mujoco.MjData(sim.model)
            data.qpos[sim.finger_qpos] = (OPEN, -OPEN)
            seed = np.array([yaw_rad, -0.85, -1.0, 0.35, 0.0, 0.0])
            view_xyz = np.array((
                float(sim.pick[0] + world_offset_xy[0]),
                float(sim.pick[1] + world_offset_xy[1]),
                float(obs_height_m),
            ))
            target_q = sim._solve(view_xyz, orientation, seed, data, limits)
            steps = []
            if include_open:
                steps.append(TransferStep(Phase("Open", 1.5, np.asarray(start).reshape(1, -1), actual_opening, OPEN)))
            steps.append(self._motion_step("Transit", start, [target_q], OPEN, 3.0))
            return steps, orientation, yaw_rad, world_offset_xy
        finally:
            self._commit([_remove(obj.id) for obj in support] + [_remove(CUP_ID)], [], original, cleanup=True)

    def plan_ibvs_shift(self, sim, actual, target_pick_xy, orientation, jaw=OPEN, *,
                        view_offset_xy=(0.0, 0.0), obs_height_m=0.175):
        """Plan one small horizontal alignment move at radial observation height."""
        start = self.bounded_start(sim, actual)
        limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
        ik_data = mujoco.MjData(sim.model)
        ik_data.qpos[sim.finger_qpos] = (jaw, -jaw)
        target_xyz = np.array((
            float(target_pick_xy[0] + view_offset_xy[0]),
            float(target_pick_xy[1] + view_offset_xy[1]),
            float(obs_height_m),
        ))
        goal_q = sim._solve(target_xyz, orientation, start, ik_data, limits)
        original = self._allowed_collisions()
        mounted = self._allow_contacts(deepcopy(original), [("base_link", "assistive_table")])
        support = self._support(sim)
        try:
            self._commit([*support, _cup("base_link", (*target_pick_xy, CUP_HEIGHT / 2))], acm=mounted)
            self._check_start(start, jaw)
            joint_delta = float(np.max(np.abs(goal_q - start)))
            min_dur = float(np.clip(joint_delta / 0.08, 0.42, 1.2))
            step = self._motion_step("IBVS Align", start, [goal_q], jaw, min_dur)
            sweep_data = mujoco.MjData(sim.model)
            sweep_data.qpos[sim.finger_qpos] = (jaw, -jaw)
            sweep = [actual, *step.phase.path]
            for first, last in zip(sweep, sweep[1:]):
                if collision := sim.sweep_collision(
                    self._samples(first, last), sweep_data, environment_only=True,
                ):
                    raise RuntimeError(f"MuJoCo 腕部微调路径碰撞：{collision}")
            return step
        finally:
            self._commit([_remove(obj.id) for obj in support] + [_remove(CUP_ID)], [], original, cleanup=True)

    def plan_from_pregrasp(self, sim, start, orientation, *, view_offset_xy=(0.0, 0.0),
                           obs_height_m=0.175, grasp_z_offset_m=0.0, place_z_offset_m=None,
                           grasp_radial_offset_m=0.0, place_center_xy=None,
                           radial_pitch_deg=DEFAULT_RADIAL_PITCH_DEG, from_home=False,
                           actual_opening=OPEN, actual_start=None,
                           auto_radial_compensation=True, auto_radial_offset=None,
                           place_on_tray=None, preview_pour=False, pour_tilt_deg=95.0,
                           pour_radial_offset_m=0.0):
        """Plan grasp and placement at radial_pitch_deg (<=35 deg side push-in, >35 deg angled top-down)."""
        pitch_deg = float(radial_pitch_deg)
        if not MIN_GRASP_PITCH_DEG <= pitch_deg <= MAX_GRASP_PITCH_DEG:
            raise ValueError(f"抓取角度 {pitch_deg:.1f}° 超出允许范围 [{MIN_GRASP_PITCH_DEG:.0f}°, {MAX_GRASP_PITCH_DEG:.0f}°]")
        side_push = pitch_deg <= SIDE_PUSH_MAX_PITCH_DEG
        original = self._allowed_collisions()
        mounted = self._allow_contacts(deepcopy(original), [("base_link", "assistive_table")])
        touch = self._allow_contacts(deepcopy(mounted), [(CUP_ID, link) for link in TOUCH_LINKS])
        support = self._support(sim)
        detached = AttachedCollisionObject(link_name=ATTACH_LINK, object=_remove(CUP_ID))
        limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
        data = mujoco.MjData(sim.model)
        data.qpos[sim.finger_qpos] = (OPEN, -OPEN)

        raw_place_z = float(grasp_z_offset_m) if place_z_offset_m is None else float(place_z_offset_m)
        pick_on_tray = bool(getattr(sim, "pick_on_tray", False))
        on_tray_place = bool(getattr(sim, "place_on_tray", True)) if place_on_tray is None else bool(place_on_tray)
        pick_base_z = TRAY_FLOOR if pick_on_tray else 0.0
        place_base_z = TRAY_FLOOR if on_tray_place else 0.0

        # Apply effective_radial_offset symmetrically at both grasp and place so the held cup's centerline
        # lands dead-center on the target, while 25 deg side-push adds 0 mm auto push to stay clear of the crossbar.
        # When 45 deg steep IBVS has already centered the real 45 deg fingertips on the cup, auto_radial_offset=False
        # suppresses the +22 mm fallback push while keeping sag_compensate active for Z heights.
        radial_auto = auto_radial_compensation if auto_radial_offset is None else bool(auto_radial_offset)
        eff_radial = effective_radial_offset(
            grasp_radial_offset_m, pitch_deg, auto_compensate=radial_auto,
        )
        eff_place_radial = effective_place_radial_offset(
            grasp_radial_offset_m, pitch_deg, auto_compensate=radial_auto,
            place_compensate=auto_radial_compensation and not preview_pour,
        )
        pick_tcp_xy = _shift_radial(sim.pick, eff_radial)
        default_place = getattr(sim, "target", sim.tray)
        tray_center_xy = tuple(float(v) for v in (default_place if place_center_xy is None else place_center_xy))
        place_tcp_xy = _shift_radial(tray_center_xy, eff_place_radial)

        r_cup = math.hypot(float(sim.pick[0]), float(sim.pick[1]))
        r_tray = math.hypot(place_tcp_xy[0], place_tcp_xy[1])
        eff_grasp_z_off = effective_z_offset(
            grasp_z_offset_m, r_cup, pitch_deg, eff_radial, sag_compensate=auto_radial_compensation,
        )
        eff_place_z_off = effective_z_offset(
            raw_place_z, r_tray, pitch_deg, eff_place_radial, sag_compensate=auto_radial_compensation,
        )
        grasp_z = GRASP_HEIGHT + pick_base_z + eff_grasp_z_off
        place_z = GRASP_HEIGHT + place_base_z + 0.008 + eff_place_z_off
        if not auto_radial_compensation:
            # Rigid-body simulation has no gravity sag: if grasped higher on the cup wall, keep
            # the lower goal high enough that the attached cup bottom clears the table/tray floor.
            place_z = max(place_z, place_base_z + (grasp_z - pick_base_z) + 0.006)
        pick_high_z, place_high_z = _high_heights(grasp_z, place_z)

        grasp_yaw, grasp_ori = _radial_orientation(pick_tcp_xy, pitch_deg)
        place_yaw, place_ori = _radial_orientation(place_tcp_xy, pitch_deg)

        if side_push and r_cup < MIN_SIDE_PUSH_CUP_RADIUS_M:
            raise RuntimeError(
                f"杯子距底座仅 {r_cup * 100:.1f} cm，{pitch_deg:.0f}° 水平侧推退让空间不足，请增大抓取角度或切换为自动"
            )
        r_pre = max(0.215, r_cup - SIDE_PUSH_BACKOFF_M)
        pre_push = np.array((r_pre * math.cos(grasp_yaw), r_pre * math.sin(grasp_yaw), grasp_z))
        pre_high = np.array((r_pre * math.cos(grasp_yaw), r_pre * math.sin(grasp_yaw), pick_high_z))
        pick = np.array((*pick_tcp_xy, grasp_z))
        place = np.array((*place_tcp_xy, place_z))
        pick_high = np.array((*pick_tcp_xy, pick_high_z))
        place_high = np.array((*place_tcp_xy, place_high_z))

        def at(name, first, last, ori, jaw, minimum_time, subdivisions, seed):
            targets = []
            for xyz in np.linspace(first, last, subdivisions + 1)[1:]:
                seed = sim._solve(xyz, ori, seed, data, limits)
                targets.append(seed)
            prev = steps[-1].phase.path[-1] if steps else start
            return self._motion_step(name, prev, targets, jaw, minimum_time)

        def hold(name, seconds, q, jaw_start, jaw_end):
            return TransferStep(Phase(name, seconds, np.asarray(q).reshape(1, -1), jaw_start, jaw_end))

        carrying = False
        try:
            self._commit([*support, _cup("base_link", (*sim.pick, pick_base_z + CUP_HEIGHT / 2))],
                         acm=mounted if from_home else touch)
            if from_home:
                if actual_start is not None and not np.array_equal(actual_start, start):
                    self._check_start(actual_start, actual_opening)
                    self._check_start(actual_start, OPEN)
                self._check_start(start, actual_opening)
            self._check_start(start, OPEN)
            steps = []
            if from_home:
                open_sec = 0.2 if abs(actual_opening - OPEN) < 0.002 else 1.2
                steps.append(hold("Open", open_sec, start, actual_opening, OPEN))
            pre_seed = np.array([grasp_yaw, -0.85, -1.0, 0.35, 0.0, 0.0])
            if side_push:
                if from_home:
                    pre_high_q = sim._solve(pre_high, grasp_ori, pre_seed, data, limits)
                    steps.append(self._motion_step("Transit", start, [pre_high_q], OPEN, 3.0))
                    self._commit(acm=touch)
                    pre_q = sim._solve(pre_push, grasp_ori, pre_high_q, data, limits)
                    steps.append(self._motion_step("PrePushLower", pre_high_q, [pre_q], OPEN, 2.0))
                else:
                    # 1. Lower safely in empty air behind the cup (never drops onto the cup rim!)
                    pre_q = sim._solve(pre_push, grasp_ori, pre_seed, data, limits)
                    steps.append(self._motion_step("PrePushLower", start, [pre_q], OPEN, 2.0))
                # 2. Pure horizontal radial push-in onto the cup body
                steps.append(at("HorizontalPushIn", pre_push, pick, grasp_ori, OPEN, 2.2, 4, pre_q))
            else:
                # Steep pitch (>35 deg): move above cup then descend straight down.
                pick_high_q = sim._solve(pick_high, grasp_ori, pre_seed, data, limits)
                steps.append(self._motion_step("Transit", start, [pick_high_q], OPEN, 3.0 if from_home else 2.2))
                if from_home:
                    self._commit(acm=touch)
                steps.append(at("Approach", pick_high, pick, grasp_ori, OPEN, 2.4, 4, pick_high_q))
            q = steps[-1].phase.path[-1]
            steps.append(hold("Grasp", 1.5, q, OPEN, CLOSED))
            # On real hardware (auto_radial_compensation=True), eff_grasp_z_off compensates physical
            # arm sag so the real fingertips still grip near GRASP_HEIGHT; offset the MoveIt attached
            # cup accordingly so MoveIt doesn't falsely think the cup hangs below the table when moving
            # from a far radius (higher sag) to a close radius (lower sag).
            attached_cup_z = (
                pick_base_z + CUP_HEIGHT / 2 + (eff_grasp_z_off if auto_radial_compensation else 0.0)
            )
            cup_center = np.array((*sim.pick, attached_cup_z))
            tcp_offset = np.array((-0.016, 0.0, 0.0))
            attached_cup = _cup(ATTACH_LINK, tcp_offset + grasp_ori.T @ (cup_center - pick),
                                Rotation.from_matrix(grasp_ori.T).as_quat())
            self._commit(attached=[AttachedCollisionObject(
                link_name=ATTACH_LINK, object=attached_cup, touch_links=list(TOUCH_LINKS),
            )], acm=mounted)
            carrying = True
            steps.append(at("Lift", pick, pick_high, grasp_ori, CLOSED, 2.2, 4, q))
            if preview_pour:
                # Plan the excursion with the source still attached. The normal
                # release/return planner resumes at exactly the last lift sample.
                if sim.receiver_xy is None or on_tray_place or pick_on_tray:
                    raise ValueError("Dry pour requires two tabletop cups")
                r_recv = math.hypot(float(sim.receiver_xy[0]), float(sim.receiver_xy[1]))
                eff_pour_z_off = effective_z_offset(
                    grasp_z_offset_m, r_recv, pitch_deg, eff_radial, sag_compensate=auto_radial_compensation,
                )
                steps.extend(self._pour_preview_steps(
                    sim, steps[-1].phase.path[-1], pick_high, pitch_deg, eff_radial,
                    eff_pour_z_off, tilt_deg=pour_tilt_deg, pour_radial_offset_m=pour_radial_offset_m,
                ))
            place_seed = np.array([place_yaw, -0.85, -1.0, 0.35, 0.0, 0.0])
            place_high_q = sim._solve(place_high, place_ori, place_seed, data, limits)
            steps.append(self._motion_step(
                "Transfer", steps[-1].phase.path[-1], [place_high_q], CLOSED, 1.2 if preview_pour else 3.0,
            ))
            steps.append(at("Lower", place_high, place, place_ori, CLOSED, 2.4, 4, place_high_q))
            q = steps[-1].phase.path[-1]
            steps.append(hold("Release", 1.5, q, CLOSED, OPEN))
            self._commit([_cup("base_link", (*tray_center_xy, place_base_z + CUP_HEIGHT / 2))],
                         [detached], touch)
            carrying = False
            steps.append(at("Retreat", place, place_high, place_ori, OPEN, 2.0, 4, q))
            steps.append(hold("Settle", 1.0, steps[-1].phase.path[-1], OPEN, OPEN))
            return steps
        finally:
            self._commit([_remove(obj.id) for obj in support] + [_remove(CUP_ID)],
                         [detached] if carrying else [], original,
                         cleanup=True)

    def _pour_preview_steps(self, sim, start, pick_high, pitch, radial_offset, z_offset, *,
                            tilt_deg=95.0, pour_radial_offset_m=0.0, hold_sec=1.5):
        """Plan the collision-checked low-height side-approach pouring excursion."""
        from .pouring import low_pour_geometry, low_tilt_poses

        tilt_deg = float(tilt_deg)
        if not math.isfinite(tilt_deg) or not 45.0 <= tilt_deg <= 105.0:
            raise ValueError(f"倾倒角度 {tilt_deg:.1f}° 超出允许范围 [45°, 105°]")
        pour_radial = float(pour_radial_offset_m)
        if not math.isfinite(pour_radial) or not -0.06 <= pour_radial <= 0.06:
            raise ValueError(f"倒水径向修正 {pour_radial * 1000:.1f} mm 超出允许范围 [-60, +60] mm")
        ya, _ = _radial_orientation(sim.pick, pitch)
        yb, upright = _radial_orientation(sim.receiver_xy, pitch)
        dyaw = math.remainder(yb - ya, math.tau)
        data = mujoco.MjData(sim.model)
        limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
        raw_scale = float(getattr(self, "speed_scale", 1.0))
        slow_scale = min(1.0, float(np.clip(raw_scale, MIN_SPEED_SCALE, MAX_SPEED_SCALE)))
        max_vel = min(0.18, 0.18 * slow_scale)

        pref_side = 1 if sim.pick[0] * sim.receiver_xy[1] >= sim.pick[1] * sim.receiver_xy[0] else -1
        last_exc = None
        for side in (pref_side, -pref_side):
            try:
                pivot_start, pivot_end, axis, lip = low_pour_geometry(
                    sim.pick, sim.receiver_xy, radial_offset, pour_radial_offset=pour_radial, side=side,
                )
                # Apply receiver-radius height sag correction so the physical pouring lip stays ~5.5 cm above rim.
                pivot_start[2] += z_offset
                pivot_end[2] += z_offset
                stage_tcp = pivot_start - lip
                high = np.r_[pick_high[:2], max(float(pick_high[2]), float(stage_tcp[2]))]
                q = start

                def solve(pos, orientation):
                    nonlocal q
                    goal = sim._solve(pos, orientation, q, data, limits)
                    if np.max(np.abs(goal - q)) > 0.12:
                        raise ValueError("Discontinuous pour IK")
                    q = goal
                    return q

                rise = [start]
                rise.extend(solve(pos, _radial_orientation(sim.pick, pitch)[1])
                            for pos in np.linspace(pick_high, high, 12)[1:])
                carry = [q]
                for t in np.linspace(0., 1., 35)[1:]:
                    orientation = Rotation.from_euler("ZY", [ya + dyaw*t, math.radians(pitch)]).as_matrix()
                    carry.append(solve(high + t * (stage_tcp - high), orientation))
                tilt = [q]
                for pos, orientation in list(
                    low_tilt_poses(pivot_start, pivot_end, axis, lip, upright, degrees=tilt_deg)
                )[1:]:
                    tilt.append(solve(pos, orientation))

                forward = []
                raw_segments = []
                for name, path, base_duration in (("Clearance", rise, 2.), ("Carry", carry, 4.), ("Tilt", tilt, 6.)):
                    duration = base_duration / slow_scale
                    points, times = self._retime_continuous(path, duration, max_joint_speed=max_vel)
                    check_samples = []
                    for first, last in zip(points, points[1:]):
                        check_samples.extend(self._samples(first, last, step=POUR_SAMPLE_STEP)[1:])
                    bad_state = self._validate_states_batch(check_samples, CLOSED)
                    if bad_state is not None:
                        raise RuntimeError(f"Dry pour {name}: {self._contact_details(bad_state)}")
                    raw_segments.append((points, times, duration))
                    tail = float(hold_sec) if name == "Tilt" else 0.04
                    forward.append(self._timed_step(name, points, times, CLOSED, duration, hold_tail=tail))
                reverse = []
                for name, (points, times, duration) in zip(("Upright", "Return", "Descend"), reversed(raw_segments)):
                    rev_times = times[-1] - times[::-1]
                    reverse.append(self._timed_step(name, points[::-1], rev_times, CLOSED, duration, hold_tail=0.04))
                return forward + reverse
            except (ValueError, RuntimeError) as exc:
                last_exc = exc
                continue
        raise last_exc

    def plan_serve_to_mouth(
        self,
        sim,
        start,
        mouth_xyz,
        *,
        safety_dist_m=DEFAULT_MOUTH_SAFETY_DIST_M,
        grasp_z_offset_m=0.0,
        grasp_radial_offset_m=0.0,
        radial_pitch_deg=DEFAULT_RADIAL_PITCH_DEG,
        actual_opening=OPEN,
        actual_start=None,
        auto_radial_compensation=True,
        serve_z_offset_m=0.0,
    ):
        """Plan picking the cup and delivering it upright to the mouth with near-face speed/distance limits."""
        pitch_deg = float(radial_pitch_deg)
        if not MIN_GRASP_PITCH_DEG <= pitch_deg <= MAX_GRASP_PITCH_DEG:
            raise ValueError(f"抓取角度 {pitch_deg:.1f}° 超出允许范围 [{MIN_GRASP_PITCH_DEG:.0f}°, {MAX_GRASP_PITCH_DEG:.0f}°]")
        safety_dist = float(safety_dist_m)
        if not MIN_MOUTH_SAFETY_DIST_M <= safety_dist <= MAX_MOUTH_SAFETY_DIST_M:
            raise ValueError(
                f"近脸安全距离须在 {MIN_MOUTH_SAFETY_DIST_M * 100:.0f}~{MAX_MOUTH_SAFETY_DIST_M * 100:.0f} cm 之间"
            )
        mx, my, mz = map(float, mouth_xyz)
        cup_serve_x = mx - safety_dist
        cup_serve_y = my
        if math.hypot(cup_serve_x, cup_serve_y) < 0.16:
            raise RuntimeError("嘴部目标距机械臂底座过近，请将假人头部向远离底座方向调整")

        side_push = pitch_deg <= SIDE_PUSH_MAX_PITCH_DEG
        original = self._allowed_collisions()
        mounted = self._allow_contacts(deepcopy(original), [("base_link", "assistive_table")])
        touch = self._allow_contacts(deepcopy(mounted), [(CUP_ID, link) for link in TOUCH_LINKS])
        support = self._support(sim)
        head_objs = _head_obstacles(mouth_xyz)
        detached = AttachedCollisionObject(link_name=ATTACH_LINK, object=_remove(CUP_ID))
        limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
        data = mujoco.MjData(sim.model)
        data.qpos[sim.finger_qpos] = (OPEN, -OPEN)

        pick_on_tray = bool(getattr(sim, "pick_on_tray", False))
        pick_base_z = TRAY_FLOOR if pick_on_tray else 0.0
        eff_radial = effective_radial_offset(
            grasp_radial_offset_m, pitch_deg, auto_compensate=auto_radial_compensation,
        )
        pick_tcp_xy = _shift_radial(sim.pick, eff_radial)
        r_cup = math.hypot(float(sim.pick[0]), float(sim.pick[1]))
        eff_grasp_z_off = effective_z_offset(
            grasp_z_offset_m, r_cup, pitch_deg, eff_radial, sag_compensate=auto_radial_compensation,
        )
        grasp_z = GRASP_HEIGHT + pick_base_z + eff_grasp_z_off
        pick_high_z = max(0.190, grasp_z + 0.065)

        serve_tcp_xy = _shift_radial((cup_serve_x, cup_serve_y), eff_radial)
        # Use the same cup-to-TCP geometry as the attached collision object. On
        # hardware, table sag compensation does not change where the cup is held.
        attached_cup_z = pick_base_z + CUP_HEIGHT / 2 + (eff_grasp_z_off if auto_radial_compensation else 0.0)
        rim_above_tcp = attached_cup_z + CUP_HEIGHT / 2 - grasp_z
        serve_z_off = validate_serve_z_offset(serve_z_offset_m)
        rim_target_z = mz - 0.015 + serve_z_off
        serve_tcp_z = rim_target_z - rim_above_tcp
        if not 0.14 <= serve_tcp_z <= 0.64:
            raise RuntimeError(f"送杯目标高度 {serve_tcp_z * 100:.1f} cm 超出 14~64 cm，无法对齐杯口")
        pre_cup_x = max(0.18, cup_serve_x - NEAR_FACE_PRE_BACKOFF_M)
        pre_tcp_xy = _shift_radial((pre_cup_x, cup_serve_y), eff_radial)

        grasp_yaw, grasp_ori = _radial_orientation(pick_tcp_xy, pitch_deg)
        serve_yaw, serve_ori = _radial_orientation(serve_tcp_xy, pitch_deg)

        if side_push and r_cup < MIN_SIDE_PUSH_CUP_RADIUS_M:
            raise RuntimeError(
                f"杯子距底座仅 {r_cup * 100:.1f} cm，{pitch_deg:.0f}° 水平侧推退让空间不足，请增大抓取角度或切换为自动"
            )
        r_pre = max(0.215, r_cup - SIDE_PUSH_BACKOFF_M)
        pre_push = np.array((r_pre * math.cos(grasp_yaw), r_pre * math.sin(grasp_yaw), grasp_z))
        pre_high = np.array((r_pre * math.cos(grasp_yaw), r_pre * math.sin(grasp_yaw), pick_high_z))
        pick = np.array((*pick_tcp_xy, grasp_z))
        pick_high = np.array((*pick_tcp_xy, pick_high_z))
        pre_mouth = np.array((*pre_tcp_xy, serve_tcp_z))
        serve_mouth = np.array((*serve_tcp_xy, serve_tcp_z))

        def at(name, first, last, ori, jaw, minimum_time, subdivisions, seed, *, near_face=False):
            targets = []
            for xyz in np.linspace(first, last, subdivisions + 1)[1:]:
                seed = sim._solve(xyz, ori, seed, data, limits)
                targets.append(seed)
            prev = steps[-1].phase.path[-1] if steps else start
            return self._motion_step(name, prev, targets, jaw, minimum_time, near_face=near_face)

        def hold(name, seconds, q, jaw_start, jaw_end):
            return TransferStep(Phase(name, seconds, np.asarray(q).reshape(1, -1), jaw_start, jaw_end))

        carrying = False
        try:
            self._commit([*support, *head_objs, _cup("base_link", (*sim.pick, pick_base_z + CUP_HEIGHT / 2))],
                         acm=mounted)
            if actual_start is not None and not np.array_equal(actual_start, start):
                self._check_start(actual_start, actual_opening)
                self._check_start(actual_start, OPEN)
            self._check_start(start, actual_opening)
            self._check_start(start, OPEN)
            open_sec = 0.2 if abs(actual_opening - OPEN) < 0.002 else 1.2
            steps = [hold("Open", open_sec, start, actual_opening, OPEN)]
            pre_seed = np.array([grasp_yaw, -0.85, -1.0, 0.35, 0.0, 0.0])
            if side_push:
                pre_high_q = sim._solve(pre_high, grasp_ori, pre_seed, data, limits)
                steps.append(self._motion_step("Transit", start, [pre_high_q], OPEN, 3.0))
                self._commit(acm=touch)
                pre_q = sim._solve(pre_push, grasp_ori, pre_high_q, data, limits)
                steps.append(self._motion_step("PrePushLower", pre_high_q, [pre_q], OPEN, 2.0))
                steps.append(at("HorizontalPushIn", pre_push, pick, grasp_ori, OPEN, 2.2, 4, pre_q))
            else:
                pick_high_q = sim._solve(pick_high, grasp_ori, pre_seed, data, limits)
                steps.append(self._motion_step("Transit", start, [pick_high_q], OPEN, 3.0))
                self._commit(acm=touch)
                steps.append(at("Approach", pick_high, pick, grasp_ori, OPEN, 2.4, 4, pick_high_q))
            q = steps[-1].phase.path[-1]
            steps.append(hold("Grasp", 1.5, q, OPEN, CLOSED))

            cup_center = np.array((*sim.pick, attached_cup_z))
            tcp_offset = np.array((-0.016, 0.0, 0.0))
            attached_local_pos = tcp_offset + grasp_ori.T @ (cup_center - pick)
            attached_local_quat = Rotation.from_matrix(grasp_ori.T).as_quat()
            attached_cup = _cup(ATTACH_LINK, attached_local_pos, attached_local_quat)
            self._commit(attached=[AttachedCollisionObject(
                link_name=ATTACH_LINK, object=attached_cup, touch_links=list(TOUCH_LINKS),
            )], acm=mounted)
            carrying = True

            steps.append(at("Lift", pick, pick_high, grasp_ori, CLOSED, 2.2, 4, q))

            serve_seeds = (
                np.array([serve_yaw, -0.60, -0.75, 0.30, 0.0, 0.0]),
                np.array([serve_yaw, -0.35, -0.35, 0.30, 0.0, 0.0]),
                np.array([serve_yaw, -0.85, -0.40, 0.20, 0.0, 0.0]),
                np.array([serve_yaw, -0.20, -0.15, 0.10, 0.0, 0.0]),
            )
            pre_mouth_q = None
            last_ik_exc = None
            for serve_seed in serve_seeds:
                try:
                    cand_pre = sim._solve(pre_mouth, serve_ori, serve_seed, data, limits)
                    _ = sim._solve(serve_mouth, serve_ori, cand_pre, data, limits)
                    pre_mouth_q = cand_pre
                    break
                except ValueError as exc:
                    last_ik_exc = exc
            if pre_mouth_q is None:
                raise RuntimeError(
                    f"嘴部位置 ({mx * 100:.1f}, {my * 100:.1f}, {mz * 100:.1f}) cm 超出机械臂物理可达范围，请将头部稍移近或调整高度"
                ) from last_ik_exc
            steps.append(self._motion_step("TransferToMouth", steps[-1].phase.path[-1], [pre_mouth_q], CLOSED, 2.8))
            steps.append(at(
                "NearFaceApproach", pre_mouth, serve_mouth, serve_ori, CLOSED, 2.6, 4, pre_mouth_q, near_face=True,
            ))
            steps.append(hold("HoldAtMouth", 0.6, steps[-1].phase.path[-1], CLOSED, CLOSED))

            context = {
                "mode": "mouth",
                "mouth_xyz": (mx, my, mz),
                "held_xyz": (float(cup_serve_x), float(cup_serve_y), float(serve_tcp_z)),
                "safety_dist_m": safety_dist,
                "pre_mouth": pre_mouth.tolist(),
                "serve_mouth": serve_mouth.tolist(),
                "rim_target_z": rim_target_z,
                "serve_z_offset_m": serve_z_off,
                "serve_ori": serve_ori.tolist(),
                "pitch_deg": pitch_deg,
                "return_xy": (float(sim.pick[0]), float(sim.pick[1])),
                "return_on_tray": pick_on_tray,
                "tray_xy": (float(sim.tray[0]), float(sim.tray[1])),
                "grasp_z": float(grasp_z),
                "pick_base_z": float(pick_base_z),
                "attached_local_pos": attached_local_pos.tolist(),
                "attached_local_quat": attached_local_quat.tolist(),
                "auto_radial_compensation": bool(auto_radial_compensation),
            }
            return steps, context
        finally:
            self._commit(
                [_remove(obj.id) for obj in (*support, *head_objs)] + [_remove(CUP_ID)],
                [detached] if carrying else [],
                original,
                cleanup=True,
            )

    def plan_retract_from_mouth(
        self,
        sim,
        start,
        context,
        *,
        place_z_offset_m=0.0,
        grasp_radial_offset_m=0.0,
    ):
        """Slowly retract straight away from face, then return the held cup upright to the table/tray."""
        if context.get("mode") == "air_hold" or "mouth_xyz" not in context:
            return self.plan_place_held_cup(
                sim, start, context,
                place_z_offset_m=place_z_offset_m,
                grasp_radial_offset_m=grasp_radial_offset_m,
            )
        pitch_deg = float(context["pitch_deg"])
        mouth_xyz = tuple(context["mouth_xyz"])
        pre_mouth = np.asarray(context["pre_mouth"], dtype=float)
        serve_mouth = np.asarray(context["serve_mouth"], dtype=float)
        serve_ori = np.asarray(context["serve_ori"], dtype=float)
        return_xy = tuple(float(v) for v in context["return_xy"])
        return_on_tray = bool(context["return_on_tray"])
        auto_radial_comp = bool(context["auto_radial_compensation"])
        grasp_z = float(context["grasp_z"])
        pick_base_z = float(context["pick_base_z"])

        original = self._allowed_collisions()
        mounted = self._allow_contacts(deepcopy(original), [("base_link", "assistive_table")])
        touch = self._allow_contacts(deepcopy(mounted), [(CUP_ID, link) for link in TOUCH_LINKS])
        support = self._support(sim)
        head_objs = _head_obstacles(mouth_xyz)
        detached = AttachedCollisionObject(link_name=ATTACH_LINK, object=_remove(CUP_ID))
        limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
        data = mujoco.MjData(sim.model)
        data.qpos[sim.finger_qpos] = (CLOSED, -CLOSED)

        eff_radial = effective_radial_offset(
            grasp_radial_offset_m, pitch_deg, auto_compensate=auto_radial_comp,
        )
        eff_place_radial = effective_place_radial_offset(
            grasp_radial_offset_m, pitch_deg, auto_compensate=auto_radial_comp,
        )
        place_base_z = TRAY_FLOOR if return_on_tray else 0.0

        def _build_return_target(radial_off):
            xy = _shift_radial(return_xy, radial_off)
            r_cur = math.hypot(xy[0], xy[1])
            z_off = effective_z_offset(
                place_z_offset_m, r_cur, pitch_deg, radial_off, sag_compensate=auto_radial_comp,
            )
            pz = GRASP_HEIGHT + place_base_z + 0.008 + z_off
            if not auto_radial_comp:
                pz = max(pz, place_base_z + (grasp_z - pick_base_z) + 0.006)
            _, phz = _high_heights(grasp_z, pz)
            pyaw, pori = _radial_orientation(xy, pitch_deg)
            return pyaw, pori, np.array((*xy, pz)), np.array((*xy, phz))

        place_yaw, place_ori, place, place_high = _build_return_target(eff_place_radial)
        if abs(eff_place_radial - eff_radial) > 1e-6:
            # Never let the +10 mm hardware placement shift make retract-from-mouth unreachable
            # when the cup originally sat near the outer reach boundary.
            try:
                probe_seed = np.array([place_yaw, -0.85, -1.0, 0.35, 0.0, 0.0])
                q_ph = sim._solve(place_high, place_ori, probe_seed, data, limits)
                sim._solve(place, place_ori, q_ph, data, limits)
            except ValueError:
                place_yaw, place_ori, place, place_high = _build_return_target(eff_radial)

        def at(name, first, last, ori, jaw, minimum_time, subdivisions, seed, *, near_face=False):
            targets = []
            for xyz in np.linspace(first, last, subdivisions + 1)[1:]:
                seed = sim._solve(xyz, ori, seed, data, limits)
                targets.append(seed)
            prev = steps[-1].phase.path[-1] if steps else start
            return self._motion_step(name, prev, targets, jaw, minimum_time, near_face=near_face)

        def hold(name, seconds, q, jaw_start, jaw_end):
            return TransferStep(Phase(name, seconds, np.asarray(q).reshape(1, -1), jaw_start, jaw_end))

        carrying = False
        try:
            attached_cup = _cup(
                ATTACH_LINK,
                np.asarray(context["attached_local_pos"], dtype=float),
                np.asarray(context["attached_local_quat"], dtype=float),
            )
            self._commit(
                [*support, *head_objs],
                [AttachedCollisionObject(link_name=ATTACH_LINK, object=attached_cup, touch_links=list(TOUCH_LINKS))],
                acm=mounted,
            )
            carrying = True
            self._check_start(start, CLOSED)
            steps = []
            steps.append(at(
                "NearFaceRetract", serve_mouth, pre_mouth, serve_ori, CLOSED, 2.4, 4, start, near_face=True,
            ))
            place_seed = np.array([place_yaw, -0.85, -1.0, 0.35, 0.0, 0.0])
            place_high_q = sim._solve(place_high, place_ori, place_seed, data, limits)
            steps.append(self._motion_step("ReturnTransfer", steps[-1].phase.path[-1], [place_high_q], CLOSED, 2.8))
            steps.append(at("Lower", place_high, place, place_ori, CLOSED, 2.4, 4, place_high_q))
            q = steps[-1].phase.path[-1]
            steps.append(hold("Release", 1.5, q, CLOSED, OPEN))
            self._commit([_cup("base_link", (*return_xy, place_base_z + CUP_HEIGHT / 2))], [detached], touch)
            carrying = False
            steps.append(at("Retreat", place, place_high, place_ori, OPEN, 2.0, 4, q))
            steps.append(hold("Settle", 1.0, steps[-1].phase.path[-1], OPEN, OPEN))
            return steps
        finally:
            self._commit(
                [_remove(obj.id) for obj in (*support, *head_objs)] + [_remove(CUP_ID)],
                [detached] if carrying else [],
                original,
                cleanup=True,
            )

    def plan_pick_and_hold(
        self,
        sim,
        start,
        target_xyz,
        *,
        grasp_z_offset_m=0.0,
        grasp_radial_offset_m=0.0,
        radial_pitch_deg=DEFAULT_RADIAL_PITCH_DEG,
        actual_opening=OPEN,
        actual_start=None,
        auto_radial_compensation=True,
    ):
        """Atomic primitive: grasp cup upright and hold it steadily at a safe 3D point in mid-air."""
        pitch_deg = float(radial_pitch_deg)
        if not MIN_GRASP_PITCH_DEG <= pitch_deg <= MAX_GRASP_PITCH_DEG:
            raise ValueError(f"抓取角度 {pitch_deg:.1f}° 超出允许范围 [{MIN_GRASP_PITCH_DEG:.0f}°, {MAX_GRASP_PITCH_DEG:.0f}°]")
        tx, ty, tz = map(float, target_xyz)
        if math.hypot(tx, ty) < 0.12:
            raise RuntimeError("空中悬停目标距机械臂底座过近（至少 12 cm）")
        if tz < 0.08:
            raise RuntimeError(f"空中悬停高度过低 ({tz * 100:.1f} cm < 8 cm)")

        side_push = pitch_deg <= SIDE_PUSH_MAX_PITCH_DEG
        original = self._allowed_collisions()
        mounted = self._allow_contacts(deepcopy(original), [("base_link", "assistive_table")])
        touch = self._allow_contacts(deepcopy(mounted), [(CUP_ID, link) for link in TOUCH_LINKS])
        support = self._support(sim)
        detached = AttachedCollisionObject(link_name=ATTACH_LINK, object=_remove(CUP_ID))
        limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
        data = mujoco.MjData(sim.model)
        data.qpos[sim.finger_qpos] = (OPEN, -OPEN)

        pick_on_tray = bool(getattr(sim, "pick_on_tray", False))
        pick_base_z = TRAY_FLOOR if pick_on_tray else 0.0
        eff_radial = effective_radial_offset(
            grasp_radial_offset_m, pitch_deg, auto_compensate=auto_radial_compensation,
        )
        pick_tcp_xy = _shift_radial(sim.pick, eff_radial)
        r_cup = math.hypot(float(sim.pick[0]), float(sim.pick[1]))
        eff_grasp_z_off = effective_z_offset(
            grasp_z_offset_m, r_cup, pitch_deg, eff_radial, sag_compensate=auto_radial_compensation,
        )
        grasp_z = GRASP_HEIGHT + pick_base_z + eff_grasp_z_off
        pick_high_z = max(0.190, grasp_z + 0.065)
        attached_cup_z = pick_base_z + CUP_HEIGHT / 2 + (eff_grasp_z_off if auto_radial_compensation else 0.0)

        hold_tcp_xy = _shift_radial((tx, ty), eff_radial)
        hold_tcp_z = max(0.08, tz)
        grasp_yaw, grasp_ori = _radial_orientation(pick_tcp_xy, pitch_deg)
        hold_yaw, hold_ori = _radial_orientation(hold_tcp_xy, pitch_deg)

        if side_push and r_cup < MIN_SIDE_PUSH_CUP_RADIUS_M:
            raise RuntimeError(
                f"杯子距底座仅 {r_cup * 100:.1f} cm，{pitch_deg:.0f}° 水平侧推退让空间不足，请切换为自动抓取角"
            )
        r_pre = max(0.215, r_cup - SIDE_PUSH_BACKOFF_M)
        pre_push = np.array((r_pre * math.cos(grasp_yaw), r_pre * math.sin(grasp_yaw), grasp_z))
        pre_high = np.array((r_pre * math.cos(grasp_yaw), r_pre * math.sin(grasp_yaw), pick_high_z))
        pick = np.array((*pick_tcp_xy, grasp_z))
        pick_high = np.array((*pick_tcp_xy, pick_high_z))
        hold_pt = np.array((*hold_tcp_xy, hold_tcp_z))

        def at(name, first, last, ori, jaw, minimum_time, subdivisions, seed):
            targets = []
            for xyz in np.linspace(first, last, subdivisions + 1)[1:]:
                seed = sim._solve(xyz, ori, seed, data, limits)
                targets.append(seed)
            prev = steps[-1].phase.path[-1] if steps else start
            return self._motion_step(name, prev, targets, jaw, minimum_time)

        def hold(name, seconds, q, jaw_start, jaw_end):
            return TransferStep(Phase(name, seconds, np.asarray(q).reshape(1, -1), jaw_start, jaw_end))

        carrying = False
        try:
            self._commit([*support, _cup("base_link", (*sim.pick, pick_base_z + CUP_HEIGHT / 2))], acm=mounted)
            if actual_start is not None and not np.array_equal(actual_start, start):
                self._check_start(actual_start, actual_opening)
                self._check_start(actual_start, OPEN)
            self._check_start(start, actual_opening)
            self._check_start(start, OPEN)
            open_sec = 0.2 if abs(actual_opening - OPEN) < 0.002 else 1.2
            steps = [hold("Open", open_sec, start, actual_opening, OPEN)]
            pre_seed = np.array([grasp_yaw, -0.85, -1.0, 0.35, 0.0, 0.0])
            if side_push:
                pre_high_q = sim._solve(pre_high, grasp_ori, pre_seed, data, limits)
                steps.append(self._motion_step("Transit", start, [pre_high_q], OPEN, 3.0))
                self._commit(acm=touch)
                pre_q = sim._solve(pre_push, grasp_ori, pre_high_q, data, limits)
                steps.append(self._motion_step("PrePushLower", pre_high_q, [pre_q], OPEN, 2.0))
                steps.append(at("HorizontalPushIn", pre_push, pick, grasp_ori, OPEN, 2.2, 4, pre_q))
            else:
                pick_high_q = sim._solve(pick_high, grasp_ori, pre_seed, data, limits)
                steps.append(self._motion_step("Transit", start, [pick_high_q], OPEN, 3.0))
                self._commit(acm=touch)
                steps.append(at("Approach", pick_high, pick, grasp_ori, OPEN, 2.4, 4, pick_high_q))
            q = steps[-1].phase.path[-1]
            steps.append(hold("Grasp", 1.5, q, OPEN, CLOSED))

            cup_center = np.array((*sim.pick, attached_cup_z))
            tcp_offset = np.array((-0.016, 0.0, 0.0))
            attached_local_pos = tcp_offset + grasp_ori.T @ (cup_center - pick)
            attached_local_quat = Rotation.from_matrix(grasp_ori.T).as_quat()
            attached_cup = _cup(ATTACH_LINK, attached_local_pos, attached_local_quat)
            self._commit(attached=[AttachedCollisionObject(
                link_name=ATTACH_LINK, object=attached_cup, touch_links=list(TOUCH_LINKS),
            )], acm=mounted)
            carrying = True

            steps.append(at("Lift", pick, pick_high, grasp_ori, CLOSED, 2.2, 4, q))
            hold_seeds = (
                steps[-1].phase.path[-1],
                np.array([hold_yaw, -0.60, -0.75, 0.30, 0.0, 0.0]),
                np.array([hold_yaw, -0.35, -0.35, 0.30, 0.0, 0.0]),
                np.array([hold_yaw, -0.85, -0.40, 0.20, 0.0, 0.0]),
            )
            hold_q = None
            last_exc = None
            for seed in hold_seeds:
                try:
                    hold_q = sim._solve(hold_pt, hold_ori, seed, data, limits)
                    break
                except ValueError as exc:
                    last_exc = exc
            if hold_q is None:
                raise RuntimeError(
                    f"空中目标 ({tx * 100:.1f}, {ty * 100:.1f}, {tz * 100:.1f}) cm 超出机械臂物理可达范围"
                ) from last_exc
            if np.linalg.norm(hold_pt - pick_high) > 0.008:
                steps.append(self._motion_step("MoveToAirHold", steps[-1].phase.path[-1], [hold_q], CLOSED, 2.4))
            steps.append(hold("HoldInAir", 0.5, steps[-1].phase.path[-1], CLOSED, CLOSED))

            context = {
                "mode": "air_hold",
                "held_xyz": (tx, ty, hold_tcp_z),
                "serve_mouth": hold_pt.tolist(),
                "pre_mouth": hold_pt.tolist(),
                "serve_ori": hold_ori.tolist(),
                "pitch_deg": pitch_deg,
                "return_xy": (float(sim.pick[0]), float(sim.pick[1])),
                "return_on_tray": pick_on_tray,
                "tray_xy": (float(sim.tray[0]), float(sim.tray[1])),
                "grasp_z": float(grasp_z),
                "pick_base_z": float(pick_base_z),
                "attached_local_pos": attached_local_pos.tolist(),
                "attached_local_quat": attached_local_quat.tolist(),
                "auto_radial_compensation": bool(auto_radial_compensation),
            }
            return steps, context
        finally:
            self._commit(
                [_remove(obj.id) for obj in support] + [_remove(CUP_ID)],
                [detached] if carrying else [],
                original,
                cleanup=True,
            )

    def plan_move_held_cup(
        self,
        sim,
        start,
        context,
        target_xyz,
        *,
        grasp_radial_offset_m=0.0,
    ):
        """Atomic primitive: move an already-held cup smoothly to a new safe 3D point in mid-air."""
        pitch_deg = float(context["pitch_deg"])
        auto_radial_comp = bool(context["auto_radial_compensation"])
        tx, ty, tz = map(float, target_xyz)
        if math.hypot(tx, ty) < 0.12:
            raise RuntimeError("空中目标距机械臂底座过近（至少 12 cm）")
        if tz < 0.08:
            raise RuntimeError(f"空中目标高度过低 ({tz * 100:.1f} cm < 8 cm)")

        original = self._allowed_collisions()
        mounted = self._allow_contacts(deepcopy(original), [("base_link", "assistive_table")])
        support = self._support(sim)
        detached = AttachedCollisionObject(link_name=ATTACH_LINK, object=_remove(CUP_ID))
        limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
        data = mujoco.MjData(sim.model)
        data.qpos[sim.finger_qpos] = (CLOSED, -CLOSED)

        eff_radial = effective_radial_offset(
            grasp_radial_offset_m, pitch_deg, auto_compensate=auto_radial_comp,
        )
        hold_tcp_xy = _shift_radial((tx, ty), eff_radial)
        hold_pt = np.array((*hold_tcp_xy, tz))
        hold_yaw, hold_ori = _radial_orientation(hold_tcp_xy, pitch_deg)

        carrying = False
        try:
            attached_cup = _cup(
                ATTACH_LINK,
                np.asarray(context["attached_local_pos"], dtype=float),
                np.asarray(context["attached_local_quat"], dtype=float),
            )
            self._commit(
                [*support],
                [AttachedCollisionObject(link_name=ATTACH_LINK, object=attached_cup, touch_links=list(TOUCH_LINKS))],
                acm=mounted,
            )
            carrying = True
            self._check_start(start, CLOSED)
            hold_seeds = (
                start,
                np.array([hold_yaw, -0.60, -0.75, 0.30, 0.0, 0.0]),
                np.array([hold_yaw, -0.35, -0.35, 0.30, 0.0, 0.0]),
                np.array([hold_yaw, -0.85, -0.40, 0.20, 0.0, 0.0]),
            )
            hold_q = None
            last_exc = None
            for seed in hold_seeds:
                try:
                    hold_q = sim._solve(hold_pt, hold_ori, seed, data, limits)
                    break
                except ValueError as exc:
                    last_exc = exc
            if hold_q is None:
                raise RuntimeError(
                    f"空中目标 ({tx * 100:.1f}, {ty * 100:.1f}, {tz * 100:.1f}) cm 超出机械臂物理可达范围"
                ) from last_exc
            steps = [
                self._motion_step("MoveHeldCup", start, [hold_q], CLOSED, 2.2),
                TransferStep(Phase("HoldInAir", 0.4, np.asarray(hold_q).reshape(1, -1), CLOSED, CLOSED)),
            ]
            new_ctx = dict(context)
            new_ctx["mode"] = "air_hold"
            new_ctx["held_xyz"] = (tx, ty, tz)
            new_ctx["serve_mouth"] = hold_pt.tolist()
            new_ctx["pre_mouth"] = hold_pt.tolist()
            new_ctx["serve_ori"] = hold_ori.tolist()
            return steps, new_ctx
        finally:
            self._commit(
                [_remove(obj.id) for obj in support] + [_remove(CUP_ID)],
                [detached] if carrying else [],
                original,
                cleanup=True,
            )

    def plan_move_arm_relative(
        self,
        sim,
        start,
        jaw,
        *,
        delta_xyz=(0.0, 0.0, 0.0),
        target_xyz=None,
        height_m=None,
    ):
        """Atomic primitive: move the arm TCP directly from its live FK pose without cup detection or gripper change."""
        limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
        data = mujoco.MjData(sim.model)
        jaw_val = float(np.clip(jaw, 0.0, 0.05))
        data.qpos[sim.arm_qpos] = start
        data.qpos[sim.finger_qpos] = (jaw_val, -jaw_val)
        mujoco.mj_kinematics(sim.model, data)
        tcp = data.site("grasp_center")
        cur_xyz = tcp.xpos.copy()
        cur_ori = tcp.xmat.reshape(3, 3).copy()

        if target_xyz is not None:
            tx, ty, tz = map(float, target_xyz)
        else:
            dx, dy, dz = map(float, delta_xyz)
            tx = float(cur_xyz[0]) + dx
            ty = float(cur_xyz[1]) + dy
            tz = float(height_m) if height_m is not None else (float(cur_xyz[2]) + dz)

        if not all(math.isfinite(v) for v in (tx, ty, tz)):
            raise ValueError("机械臂目标坐标必须为有限数值")
        if math.hypot(tx, ty) < 0.12:
            raise RuntimeError("机械臂目标距底座过近（至少 12 cm）")
        if tz < 0.08:
            raise RuntimeError(f"机械臂目标高度过低 ({tz * 100:.1f} cm < 8 cm)，会撞到桌面")

        target_pt = np.array((tx, ty, tz), dtype=float)
        cur_pitch = float(np.clip(math.degrees(math.asin(float(np.clip(-cur_ori[2, 0], -1.0, 1.0)))), -20.0, 65.0))
        rad_yaw, rad_ori = _radial_orientation((tx, ty), cur_pitch)

        original = self._allowed_collisions()
        mounted = self._allow_contacts(deepcopy(original), [("base_link", "assistive_table")])
        support = [obj for obj in self._support(sim) if obj.id == "assistive_table"]
        try:
            self._commit(support, acm=mounted)
            self._check_start(start, jaw_val)
            goal_q = None
            last_exc = None
            candidates = (
                (cur_ori, start),
                (rad_ori, start),
                (rad_ori, np.array([rad_yaw, -0.60, -0.75, 0.30, 0.0, 0.0])),
                (rad_ori, np.array([rad_yaw, -0.35, -0.35, 0.30, 0.0, 0.0])),
            )
            for ori, seed in candidates:
                try:
                    goal_q = sim._solve(target_pt, ori, seed, data, limits)
                    break
                except ValueError as exc:
                    last_exc = exc
            if goal_q is None:
                raise RuntimeError(
                    f"机械臂目标 ({tx * 100:.1f}, {ty * 100:.1f}, {tz * 100:.1f}) cm 超出物理可达范围"
                ) from last_exc
            steps = [self._motion_step("MoveArm", start, [goal_q], jaw_val, 2.2)]
            return steps, (round(tx, 4), round(ty, 4), round(tz, 4))
        finally:
            self._commit([_remove(obj.id) for obj in support], [], original, cleanup=True)

    def plan_place_held_cup(
        self,
        sim,
        start,
        context,
        *,
        target_xy=None,
        place_on_tray=None,
        place_z_offset_m=0.0,
        grasp_radial_offset_m=0.0,
    ):
        """Atomic primitive: lower an already-held cup onto any safe tabletop XY (or original spot) and release."""
        if context.get("mode") != "air_hold" and "mouth_xyz" in context and target_xy is None:
            return self.plan_retract_from_mouth(
                sim, start, context,
                place_z_offset_m=place_z_offset_m,
                grasp_radial_offset_m=grasp_radial_offset_m,
            )
        pitch_deg = float(context["pitch_deg"])
        dest_xy = tuple(float(v) for v in (target_xy if target_xy is not None else context["return_xy"]))
        dest_on_tray = bool(context["return_on_tray"] if place_on_tray is None else place_on_tray)
        auto_radial_comp = bool(context["auto_radial_compensation"])
        grasp_z = float(context["grasp_z"])
        pick_base_z = float(context["pick_base_z"])

        original = self._allowed_collisions()
        mounted = self._allow_contacts(deepcopy(original), [("base_link", "assistive_table")])
        touch = self._allow_contacts(deepcopy(mounted), [(CUP_ID, link) for link in TOUCH_LINKS])
        support = self._support(sim)
        head_objs = _head_obstacles(tuple(context["mouth_xyz"])) if "mouth_xyz" in context else []
        detached = AttachedCollisionObject(link_name=ATTACH_LINK, object=_remove(CUP_ID))
        limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
        data = mujoco.MjData(sim.model)
        data.qpos[sim.finger_qpos] = (CLOSED, -CLOSED)

        eff_radial = effective_radial_offset(
            grasp_radial_offset_m, pitch_deg, auto_compensate=auto_radial_comp,
        )
        eff_place_radial = effective_place_radial_offset(
            grasp_radial_offset_m, pitch_deg, auto_compensate=auto_radial_comp,
        )
        place_base_z = TRAY_FLOOR if dest_on_tray else 0.0

        def _build_place_target(radial_off):
            xy = _shift_radial(dest_xy, radial_off)
            r_cur = math.hypot(xy[0], xy[1])
            z_off = effective_z_offset(
                place_z_offset_m, r_cur, pitch_deg, radial_off, sag_compensate=auto_radial_comp,
            )
            pz = GRASP_HEIGHT + place_base_z + 0.008 + z_off
            if not auto_radial_comp:
                pz = max(pz, place_base_z + (grasp_z - pick_base_z) + 0.006)
            _, phz = _high_heights(grasp_z, pz)
            pyaw, pori = _radial_orientation(xy, pitch_deg)
            return pyaw, pori, np.array((*xy, pz)), np.array((*xy, phz))

        place_yaw, place_ori, place, place_high = _build_place_target(eff_place_radial)
        if abs(eff_place_radial - eff_radial) > 1e-6:
            try:
                probe_seed = np.array([place_yaw, -0.85, -1.0, 0.35, 0.0, 0.0])
                q_ph = sim._solve(place_high, place_ori, probe_seed, data, limits)
                sim._solve(place, place_ori, q_ph, data, limits)
            except ValueError:
                place_yaw, place_ori, place, place_high = _build_place_target(eff_radial)

        def at(name, first, last, ori, jaw, minimum_time, subdivisions, seed, *, near_face=False):
            targets = []
            for xyz in np.linspace(first, last, subdivisions + 1)[1:]:
                seed = sim._solve(xyz, ori, seed, data, limits)
                targets.append(seed)
            prev = steps[-1].phase.path[-1] if steps else start
            return self._motion_step(name, prev, targets, jaw, minimum_time, near_face=near_face)

        def hold(name, seconds, q, jaw_start, jaw_end):
            return TransferStep(Phase(name, seconds, np.asarray(q).reshape(1, -1), jaw_start, jaw_end))

        carrying = False
        try:
            attached_cup = _cup(
                ATTACH_LINK,
                np.asarray(context["attached_local_pos"], dtype=float),
                np.asarray(context["attached_local_quat"], dtype=float),
            )
            self._commit(
                [*support, *head_objs],
                [AttachedCollisionObject(link_name=ATTACH_LINK, object=attached_cup, touch_links=list(TOUCH_LINKS))],
                acm=mounted,
            )
            carrying = True
            self._check_start(start, CLOSED)
            steps = []
            if context.get("mode") != "air_hold" and "mouth_xyz" in context:
                serve_mouth = np.asarray(context["serve_mouth"], dtype=float)
                pre_mouth = np.asarray(context["pre_mouth"], dtype=float)
                serve_ori = np.asarray(context["serve_ori"], dtype=float)
                steps.append(at(
                    "NearFaceRetract", serve_mouth, pre_mouth, serve_ori, CLOSED, 2.4, 4, start, near_face=True,
                ))
            place_seed = np.array([place_yaw, -0.85, -1.0, 0.35, 0.0, 0.0])
            place_high_q = sim._solve(place_high, place_ori, place_seed, data, limits)
            prev_q = steps[-1].phase.path[-1] if steps else start
            steps.append(self._motion_step("PlaceTransfer", prev_q, [place_high_q], CLOSED, 2.6))
            steps.append(at("Lower", place_high, place, place_ori, CLOSED, 2.4, 4, place_high_q))
            q = steps[-1].phase.path[-1]
            steps.append(hold("Release", 1.5, q, CLOSED, OPEN))
            self._commit([_cup("base_link", (*dest_xy, place_base_z + CUP_HEIGHT / 2))], [detached], touch)
            carrying = False
            steps.append(at("Retreat", place, place_high, place_ori, OPEN, 2.0, 4, q))
            steps.append(hold("Settle", 1.0, steps[-1].phase.path[-1], OPEN, OPEN))
            return steps
        finally:
            self._commit(
                [_remove(obj.id) for obj in (*support, *head_objs)] + [_remove(CUP_ID)],
                [detached] if carrying else [],
                original,
                cleanup=True,
            )

    def plan_head_observe(
        self,
        sim,
        actual,
        actual_opening,
        *,
        observe_xyz=(0.18, 0.0, 0.38),
        observe_pitch_deg=-12.0,
        observe_yaw_deg=0.0,
        table_only=True,
    ):
        """Plan smooth collision-checked motion from current joints to the high front-facing head observation pose."""
        start = self.bounded_start(sim, actual)
        original = self._allowed_collisions()
        mounted = self._allow_contacts(deepcopy(original), [("base_link", "assistive_table")])
        support = self._support(sim)
        if table_only:
            world = [obj for obj in support if obj.id == "assistive_table"]
        else:
            pick_base_z = TRAY_FLOOR if getattr(sim, "pick_on_tray", False) else 0.0
            world = [*support, _cup("base_link", (*sim.pick, pick_base_z + CUP_HEIGHT / 2))]
        try:
            self._commit(world, acm=mounted)
            if not np.array_equal(actual, start):
                self._check_start(actual, actual_opening)
            self._check_start(start, actual_opening)
            orientation = Rotation.from_euler(
                "ZY", [float(observe_yaw_deg), float(observe_pitch_deg)], degrees=True
            ).as_matrix()
            limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
            data = mujoco.MjData(sim.model)
            data.qpos[sim.finger_qpos] = (actual_opening, -actual_opening)
            seed = np.array([math.radians(float(observe_yaw_deg)), -0.15, -0.60, 0.30, 0.0, 0.0])
            target_q = sim._solve(np.asarray(observe_xyz, dtype=float), orientation, seed, data, limits)
            if np.max(np.abs(start - target_q)) < 0.025:
                return [], target_q

            # Prefer a direct, collision-checked planar joint interpolation over randomized OMPL detours
            # so lifting the wrist RealSense D435i payload stays smooth and predictable.
            direct = self._samples(start, target_q)
            direct_ok = all(self._state_validity(q, actual_opening).valid for q in direct[1:])
            if direct_ok:
                points = [np.asarray(q, dtype=float) for q in direct]
            else:
                path, _ = self._segment(start, target_q, actual_opening, "HeadObserve")
                points = [np.asarray(start, dtype=float), *[np.asarray(q, dtype=float) for q in path[1:]]]

            scale = float(np.clip(self.speed_scale, MIN_SPEED_SCALE, MAX_SPEED_SCALE))
            min_time = max(2.2, 3.5 / scale)
            max_vel = float(np.clip(0.40 * scale, 0.22, 0.55))
            smooth_pts, smooth_times = self._retime_continuous(points, min_time, max_joint_speed=max_vel)
            step = self._timed_step("HeadObserve", smooth_pts, smooth_times, actual_opening, min_time, hold_tail=0.25)
            return [step], target_q
        finally:
            self._commit([_remove(obj.id) for obj in world], [], original, cleanup=True)
