"""Plan one B601 cup transfer against the shared MoveIt robot model."""

from copy import deepcopy
from dataclasses import dataclass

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

from .physics import ARM_JOINTS, CLOSED, CUP_HEIGHT, CUP_RIM_RADIUS, FINGERS, OPEN, TRAY_FLOOR, Phase

CUP_ID = "assistive_cup"
TOUCH_LINKS = ("finger_left_link", "finger_right_link")
ATTACH_LINK = "end_link"
ARM_SCALE = 0.10
START_TOLERANCE = 0.002
J3_INDEX = ARM_JOINTS.index("joint3")
J3_UPPER_FEEDBACK_TOLERANCE = 0.035  # rad above the DM model's folded stop
# The DM SRDF's arm/home state has six zero positions.
HOME = np.zeros(len(ARM_JOINTS))
HOME_RECOVERY_WINDOW = 0.25  # rad
HOME_RECOVERY_DEPTHS = {("link2", "link4"): 0.003, ("link2", "link5"): 0.005}
HOME_DEPTH_VARIATION = 0.0005  # m, variation between triangle contacts
HOME_SAMPLE_STEP = 0.005  # rad
HOME_SPEED = 0.10  # rad/s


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


@dataclass(frozen=True)
class TransferStep:
    phase: Phase
    trajectory: JointTrajectory | None = None


class MoveItTransfer:
    def __init__(self, node, group, wait):
        self.wait = wait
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
        response = self.wait(self.apply.call_async(ApplyPlanningScene.Request(scene=scene)),
                             4.0, "MoveIt planning scene", ignore_stop=cleanup)
        if not response.success:
            raise RuntimeError("MoveIt rejected the tabletop planning scene")

    @staticmethod
    def _support(sim):
        return [
            _collision_object("assistive_" + geom.name, "base_link", SolidPrimitive.BOX,
                              2.0 * geom.size, sim.data.geom(i).xpos)
            for i in range(sim.model.ngeom)
            if (geom := sim.model.geom(i)).name == "table" or geom.name.startswith("tray_")
        ]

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

    def _check_start(self, q, jaw):
        result = self._state_validity(q, jaw)
        if not result.valid:
            contacts = sorted({" / ".join(sorted((c.contact_body_1, c.contact_body_2))) for c in result.contacts})
            raise RuntimeError("MoveIt 起始姿态碰撞：" + "; ".join(contacts) if contacts else "MoveIt 起始姿态无效")

    def _allowed_collisions(self):
        return self.wait(self.scene.call_async(GetPlanningScene.Request(
            components=PlanningSceneComponents(components=PlanningSceneComponents.ALLOWED_COLLISION_MATRIX),
        )), 4.0, "MoveIt allowed collisions").scene.allowed_collision_matrix

    @staticmethod
    def _samples(start, goal):
        count = int(np.ceil(np.max(np.abs(goal - start)) / HOME_SAMPLE_STEP))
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
        pairs = set(initial_depths)
        if not pairs or np.max(np.abs(actual - HOME)) > HOME_RECOVERY_WINDOW:
            raise RuntimeError(f"回正起点超出自碰撞容差范围：{self._contact_details(initial) or '姿态无效'}")
        for q in (*self._samples(actual, start)[1:], *self._samples(start, HOME)[1:]):
            result = self._state_validity(q, jaw)
            if result.valid:
                pairs.clear()
                continue
            contacts = self._recovery_contacts(result)
            if (not contacts or not contacts.keys() <= pairs or any(
                    depth > initial_depths[pair] + HOME_DEPTH_VARIATION
                    for pair, depth in contacts.items()
            )):
                raise RuntimeError(f"回正路径碰撞超过容差或出现新接触：{self._contact_details(result) or '姿态无效'}")
            pairs = set(contacts)
        if pairs:
            raise RuntimeError("回正目标仍有自碰撞")
        duration = max(2.0, np.max(np.abs(actual - HOME)) / HOME_SPEED)
        if not np.array_equal(actual, start):
            # Hold the bounded target before moving the other joints.
            return np.array([start, start, HOME]), [0.0, 0.5, 0.5 + duration]
        return np.array([start, HOME]), [0.0, duration]

    def plan_home(self, sim, actual, jaw, *, table_only=False):
        start = self.bounded_start(sim, actual)
        original = self._allowed_collisions()
        support = self._support(sim)
        if table_only:
            world = [obj for obj in support if obj.id == "assistive_table"]
        else:
            world = [*support, _cup("base_link", (*sim.pick, CUP_HEIGHT / 2))]
        mounted = self._allow_contacts(deepcopy(original), [("base_link", "assistive_table")])
        try:
            self._commit(world, acm=mounted)
            self._check_start(HOME, jaw)
            initial = self._state_validity(actual, jaw)
            if not initial.valid:
                path, times = self._recovery_path(actual, start, jaw, initial)
            else:
                if not np.array_equal(actual, start):
                    for q in self._samples(actual, start)[1:]:
                        self._check_start(q, jaw)
                if np.array_equal(start, HOME):
                    path, times = (start, HOME), [0.0, 2.0]
                else:
                    planned, offsets = self._segment(start, HOME, jaw, "Home")
                    path, times = [start, *planned[1:], HOME], [*offsets, offsets[-1] + 0.1]
            if table_only:
                times = [2 * stamp for stamp in times]
            step = self._timed_step("Home", path, times, jaw, 2.0)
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
        request.max_velocity_scaling_factor = ARM_SCALE
        request.max_acceleration_scaling_factor = ARM_SCALE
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

    def _motion_step(self, name, start, targets, jaw, minimum_time):
        points = [np.asarray(start)]
        times = [0.0]
        for goal in targets:
            if np.max(np.abs(points[-1] - goal)) < 0.0001:
                continue
            path, offsets = self._segment(points[-1], goal, jaw, name)
            points.extend(path[1:])
            times.extend(times[-1] + offsets[1:])
        return self._timed_step(name, points, times, jaw, minimum_time)

    @staticmethod
    def _timed_step(name, points, times, jaw, minimum_time):
        points = list(points)
        if times[-1] > 0:
            scale = max(1.0, minimum_time / times[-1])
            times = [stamp * scale for stamp in times]
        points.append(points[-1])
        times.append(max(minimum_time, times[-1]) + 0.30)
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
