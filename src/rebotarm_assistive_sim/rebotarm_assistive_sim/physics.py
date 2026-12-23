"""Cup pickup and placement using the DM URDF and MuJoCo contact dynamics."""

from dataclasses import dataclass
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
FINGERS = ("finger_left", "finger_right")
ARM_BODIES = ("base_link", *(f"link{i}" for i in range(1, 7)), "end_link",
              *(f"{joint}_link" for joint in FINGERS))
ARM_EFFORT = np.array([27, 27, 27, 7, 7, 7])
ARM_KP = np.array([210, 260, 190, 110, 90, 75])
ARM_KD = np.array([11, 14, 10, 6, 4, 3])
TABLE_SIDE = 0.60
BASE_EDGE_OFFSET = 0.09
TABLE_XY = (TABLE_SIDE / 2 - BASE_EDGE_OFFSET, 0.0)
TABLE_HALF = (TABLE_SIDE / 2, TABLE_SIDE / 2)
TABLE_THICKNESS = 0.046
TABLE_COLOR = (0.85, 0.87, 0.90, 1.0)
OVERHEAD_CAMERA = "table_overhead"
CAMERA_HEIGHT = 0.90
CAMERA_VERTICAL_FOV = 45.0
CUP_BOTTOM_RADIUS = 0.025
CUP_RIM_RADIUS = 0.0375
CUP_HEIGHT = 0.104
CUP_BASE_THICKNESS = 0.004
CUP_WALL_THICKNESS = 0.0025
CUP_MASS = 0.058
TRAY_HALF = (0.071, 0.064)
TRAY_FLOOR = 0.008
# Place the grasp center high enough for the gripper housing to clear the rim.
GRASP_HEIGHT = 0.070
OPEN = 0.0475
CLOSED = 0.015
DT = 0.002
# Convex MuJoCo contacts observed where MoveIt's DM meshes have clearance.
HOME_SIM_CONTACT_DEPTH = 0.035
WRIST_SIM_CONTACT_DEPTH = 0.015


def _xml_numbers(values):
    return " ".join(str(float(value)) for value in values)


def _box(parent, name, position, half_size, **attributes):
    return ET.SubElement(
        parent, "geom", name=name, type="box", pos=_xml_numbers(position),
        size=_xml_numbers(half_size), **attributes,
    )


def _add_cup(root, world, pick, support, base_z=0.0, *, name="cup"):
    cup = ET.SubElement(world, "body", name=name, pos=_xml_numbers((*pick, base_z + 0.0008)))
    ET.SubElement(cup, "freejoint", name=f"{name}_free")
    base_mass = 0.018
    half_base = CUP_BASE_THICKNESS / 2
    ET.SubElement(
        cup, "geom", name=f"{name}_base", type="cylinder", pos=_xml_numbers((0, 0, half_base)),
        size=_xml_numbers((CUP_BOTTOM_RADIUS, half_base)), mass=str(base_mass), **support,
    )
    # Each wall panel is convex. Together the rotating panels leave the cup hollow.
    sides = 16
    half_angle = math.pi / sides
    vertices = []
    lower_radius = CUP_BOTTOM_RADIUS + (CUP_RIM_RADIUS - CUP_BOTTOM_RADIUS) * CUP_BASE_THICKNESS / CUP_HEIGHT
    for height, radius in ((CUP_BASE_THICKNESS, lower_radius), (CUP_HEIGHT, CUP_RIM_RADIUS)):
        inner = radius - CUP_WALL_THICKNESS
        for r, angle in ((radius, -half_angle), (radius, half_angle),
                         (inner, half_angle), (inner, -half_angle)):
            vertices.extend((r * math.cos(angle), r * math.sin(angle), height))
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
    for first in range(4):
        second = (first + 1) % 4
        faces.extend(((first, second, second + 4), (first, second + 4, first + 4)))
    if root.find("asset/mesh[@name='cup_panel']") is None:
        ET.SubElement(
            root.find("asset"), "mesh", name="cup_panel", vertex=_xml_numbers(vertices),
            face=" ".join(str(index) for triangle in faces for index in triangle),
        )
    wall_mass = (CUP_MASS - base_mass) / sides
    for index in range(sides):
        ET.SubElement(
            cup, "geom", name=f"{name}_wall_{index:02d}", type="mesh", mesh="cup_panel",
            euler=_xml_numbers((0, 0, index * math.tau / sides)), mass=str(wall_mass), **support,
        )


def _add_scene(root, pick, tray, cup_base_z=0.0, *, receiver_xy=None):
    world = root.find("worldbody")
    support = {"friction": "0.75 0.012 0.001", "condim": "4"}
    half_thickness = TABLE_THICKNESS / 2
    _box(world, "table", (*TABLE_XY, -half_thickness), (*TABLE_HALF, half_thickness),
         rgba=_xml_numbers(TABLE_COLOR), **support)
    # In MuJoCo a camera looks along its local -Z axis. The identity
    # orientation gives a vertical view with the table centered.
    ET.SubElement(
        world, "camera", name=OVERHEAD_CAMERA, mode="fixed",
        pos=_xml_numbers((*TABLE_XY, CAMERA_HEIGHT)), quat="1 0 0 0",
        fovy=str(CAMERA_VERTICAL_FOV),
    )
    if receiver_xy is not None:
        _add_cup(root, world, pick, support)
        _add_cup(root, world, receiver_xy, support, name="receiver")
        return
    tray_body = ET.SubElement(world, "body", name="tray", pos=_xml_numbers((*tray, 0)))
    _box(tray_body, "tray_floor", (0, 0, TRAY_FLOOR / 2), (*TRAY_HALF, TRAY_FLOOR / 2), **support)
    for sign, side in ((1, "positive"), (-1, "negative")):
        _box(
            tray_body, f"tray_edge_x_{side}", (sign * TRAY_HALF[0], 0, 0.012),
            (0.003, TRAY_HALF[1] + 0.003, 0.011), **support,
        )
        _box(
            tray_body, f"tray_edge_y_{side}", (0, sign * TRAY_HALF[1], 0.012),
            (TRAY_HALF[0], 0.003, 0.011), **support,
        )

    _add_cup(root, world, pick, support, base_z=cup_base_z)


def _dm_model(urdf_path, pick, tray, cup_base_z=0.0, *, receiver_xy=None):
    urdf = ET.parse(urdf_path).getroot()
    description_root = urdf_path.parents[3]

    # Separate the fingertip contact surfaces. A convex hull of the whole
    # rack and finger would fill part of the real open jaw.
    for side in ("left", "right"):
        link = urdf.find(f"link[@name='finger_{side}_link']")
        link.remove(link.find("collision"))
        for part in ("front", "mid", "rear"):
            collision = ET.SubElement(link, "collision", name=f"{side}_pad_{part}")
            geometry = ET.SubElement(collision, "geometry")
            ET.SubElement(
                geometry, "mesh",
                filename=f"package://rebotarm_bringup/description/DM/meshes/mujoco_collision/{side}_finger_{part}.stl",
            )
    for link in urdf.findall("link"):
        for visual in list(link.findall("visual")):
            link.remove(visual)
    for mesh in urdf.findall(".//mesh"):
        relative = mesh.get("filename").removeprefix("package://rebotarm_bringup/")
        mesh.set("filename", str(description_root / relative))
    ET.SubElement(
        ET.SubElement(urdf, "mujoco"), "compiler",
        strippath="false", fusestatic="false", balanceinertia="true",
    )
    imported = mujoco.MjModel.from_xml_string(ET.tostring(urdf, encoding="unicode"))
    with TemporaryDirectory() as directory:
        converted = Path(directory) / "dm.xml"
        mujoco.mj_saveLastXML(str(converted), imported)
        root = ET.parse(converted).getroot()

    root.find("compiler").set("angle", "radian")
    ET.SubElement(
        root, "option", timestep=str(DT), integrator="implicitfast",
        gravity="0 0 -9.81", cone="elliptic", iterations="70", noslip_iterations="5",
    )
    for joint in root.findall(".//joint"):
        if joint.get("name") in ARM_JOINTS:
            joint.set("armature", "0.008")
            joint.set("damping", "0.2")
        elif joint.get("name") in FINGERS:
            joint.set("armature", "0.005")
            joint.set("damping", "1.2")
    for side in ("left", "right"):
        body = root.find(f".//body[@name='finger_{side}_link']")
        for geom in body.findall("geom"):
            geom.set("friction", "0.95 0.012 0.001")
            geom.set("condim", "4")
    contact = ET.SubElement(root, "contact")
    # Same adjacent pair exclusions as the DM MoveIt model.
    for first, second in (
        ("base_link", "link1"), ("link1", "link2"), ("link2", "link3"),
        ("link3", "link4"), ("link4", "link5"), ("link5", "link6"),
        ("link6", "end_link"), ("end_link", "finger_left_link"),
        ("end_link", "finger_right_link"), ("finger_left_link", "finger_right_link"),
    ):
        ET.SubElement(contact, "exclude", body1=first, body2=second)
    end = root.find(".//body[@name='end_link']")
    ET.SubElement(end, "site", name="grasp_center", pos="-0.016 0 0", size="0.003")
    if receiver_xy is None:
        _add_scene(root, pick, tray, cup_base_z=cup_base_z)
    else:
        _add_scene(root, pick, tray, receiver_xy=receiver_xy)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


@dataclass(frozen=True)
class Phase:
    name: str
    seconds: float
    path: np.ndarray
    jaw_start: float
    jaw_end: float
    times: np.ndarray | None = None


def point_inside_tray(xy, tray, *, margin=0.004):
    """Return True if a cup centered at xy sits cleanly inside the tray walls."""
    limit = np.array(TRAY_HALF) - CUP_BOTTOM_RADIUS - margin
    return bool(np.all(np.abs(np.asarray(xy, dtype=float) - np.asarray(tray, dtype=float)) <= limit))


class CupTransfer:
    def __init__(self, urdf_path: Path, pick, tray, *, local_plan=True, moveit_home=False, table_only=False,
                 target=None, place_on_tray=None, allow_pick_on_tray=False, hold_at_end=False, receiver_xy=None):
        self.pick = np.array(pick, dtype=float)
        self.tray = np.array(tray, dtype=float)
        self.target = self.tray.copy() if target is None else np.array(target, dtype=float)
        self.pick_on_tray = bool(
            receiver_xy is None and allow_pick_on_tray and point_inside_tray(self.pick, self.tray, margin=0.002)
        )
        if place_on_tray is None:
            self.place_on_tray = bool(target is None or point_inside_tray(self.target, self.tray, margin=0.004))
        else:
            self.place_on_tray = bool(place_on_tray)
        self.table_only = bool(table_only)
        self.hold_at_end = bool(hold_at_end)
        self.holding_at_mouth = False
        self.receiver_xy = None if receiver_xy is None else np.array(receiver_xy, dtype=float)
        self._check_layout()
        self.model = _dm_model(urdf_path, self.pick, self.tray, receiver_xy=self.receiver_xy,
                               cup_base_z=TRAY_FLOOR if self.pick_on_tray else 0.0)
        if table_only:
            # Keep cup & tray supported by the table (bit 1) so the cup never falls through the floor
            # during simulated homing, while arm links (bit 0) only check collisions against the table.
            table_id = self.model.geom("table").id
            self.model.geom_contype[table_id] = 3
            self.model.geom_conaffinity[table_id] = 3
            props = [i for i in range(self.model.ngeom) if self.model.geom(i).name.startswith(("cup_", "tray_", "receiver_"))]
            self.model.geom_contype[props] = 2
            self.model.geom_conaffinity[props] = 2
        self.data = mujoco.MjData(self.model)
        self.arm_qpos, self.arm_dofs = self._joint_addresses(ARM_JOINTS)
        self.finger_qpos, self.finger_dofs = self._joint_addresses(FINGERS)
        self.cup_id = self.model.body("cup").id
        self.cup_dof = self.model.joint("cup_free").dofadr[0]
        self.finger_ids = {self.model.body(f"{name}_link").id for name in FINGERS}
        self.arm_body_ids = {self.model.body(name).id for name in ARM_BODIES}
        self.moveit_home = moveit_home
        self.home_contact_bodies = frozenset(self.model.body(name).id for name in ("link2", "link4"))
        self.home_overshoot_pairs = (
            frozenset(self.model.body(name).id for name in ("link2", "link5")),
            frozenset(self.model.body(name).id for name in ("link1", "link5")),
            frozenset(self.model.body(name).id for name in ("link1", "link4")),
            frozenset(self.model.body(name).id for name in ("link1", "link3")),
        )
        self.wrist_contact_bodies = frozenset(self.model.body(name).id for name in ("link4", "link6"))
        self.tray_floor_id = self.model.geom("tray_floor").id if receiver_xy is None else -1
        self.phases = self._plan() if local_plan else (Phase("Ready", 1.0, np.zeros((1, 6)), OPEN, OPEN),)
        self.reset()

    def _check_layout(self):
        if self.receiver_xy is not None:
            for xy in (self.pick, self.receiver_xy):
                if (xy.shape != (2,) or not np.isfinite(xy).all()
                        or np.any(np.abs(xy - TABLE_XY) + CUP_RIM_RADIUS > TABLE_HALF)):
                    raise ValueError("Cup outside the table")
            if np.linalg.norm(self.pick - self.receiver_xy) < CUP_RIM_RADIUS * 2 + 0.004:
                raise ValueError("Cup rims too close together")
            return
        # Use physical base support-footprint margins (cup bottom 2.5 cm; tray base minus rim flare)
        # so objects visibly inside the 60 cm tabletop are not rejected during IBVS refinement.
        cup_margin = (CUP_BOTTOM_RADIUS, CUP_BOTTOM_RADIUS)
        tray_margin = (max(0.03, TRAY_HALF[0] - 0.020), max(0.03, TRAY_HALF[1] - 0.020))
        points = [
            ("杯子", self.pick, cup_margin),
            ("托盘", self.tray, tray_margin),
        ]
        if not np.allclose(self.target, self.tray):
            points.append(("目标点", self.target, cup_margin))
        for label, point, margin in points:
            if point.shape != (2,) or not np.all(np.isfinite(point)):
                raise ValueError(f"{label}坐标无效（包含非有限值）")
            if np.any(np.abs(point - TABLE_XY) + margin > TABLE_HALF):
                raise ValueError(
                    f"{label}位置 ({point[0] * 100:.1f}, {point[1] * 100:.1f}) cm 超出桌面允许范围，请往桌面内侧稍移 (must fit inside the table)"
                )
        overlap_thresh = np.array(TRAY_HALF) + CUP_RIM_RADIUS + 0.014
        if not self.pick_on_tray and np.all(np.abs(self.pick - self.tray) < overlap_thresh):
            raise ValueError("杯子与托盘边缘过于接近或重叠 (cup and tray overlap)")
        if not self.place_on_tray and np.all(np.abs(self.target - self.tray) < overlap_thresh):
            raise ValueError("目标放置点与托盘边缘重叠 (target overlaps tray)")

    def _joint_addresses(self, names):
        return (
            [int(self.model.joint(name).qposadr[0]) for name in names],
            [int(self.model.joint(name).dofadr[0]) for name in names],
        )

    def _solve(self, position, orientation, seed, ik_data, limits):
        def residual(q):
            ik_data.qpos[self.arm_qpos] = q
            mujoco.mj_kinematics(self.model, ik_data)
            tcp = ik_data.site("grasp_center")
            rotation = Rotation.from_matrix(orientation.T @ tcp.xmat.reshape(3, 3))
            return np.concatenate((tcp.xpos - position, 0.10 * rotation.as_rotvec()))

        result = least_squares(residual, seed, bounds=(limits[:, 0], limits[:, 1]), max_nfev=85,
                               ftol=1e-8, xtol=1e-8, gtol=1e-8)
        error = residual(result.x)
        if np.linalg.norm(error[:3]) > 0.0015 or np.linalg.norm(error[3:]) > 0.0015:
            raise ValueError(f"DM cannot reach the requested grasp pose {position.round(3).tolist()}")
        return result.x

    def _grasp_waypoints(self, pitch=45.0, yaw=math.degrees(0.90), wrist_seed=None):
        ik_data = mujoco.MjData(self.model)
        ik_data.qpos[self.finger_qpos] = (OPEN, -OPEN)
        limits = np.array([self.model.joint(name).range for name in ARM_JOINTS])
        pick = np.array((*self.pick, GRASP_HEIGHT))
        place = np.array((*self.tray, GRASP_HEIGHT + TRAY_FLOOR + 0.008))
        pick_high = np.array((*self.pick, 0.195))
        place_high = np.array((*self.tray, 0.195))
        # Keep the jaw closing axis horizontal and angle the wrist above the table.
        orientation = Rotation.from_euler("xyz", (0, pitch, yaw), degrees=True).as_matrix()
        seed = np.array((math.atan2(pick[1], pick[0]), -0.75, -0.95, 0, 0, 0))
        if wrist_seed is not None:
            seed = np.clip(wrist_seed, limits[:, 0], limits[:, 1])
        high_q = self._solve(pick_high, orientation, seed, ik_data, limits)
        return (pick, place, pick_high, place_high, orientation, high_q, ik_data, limits)

    def sweep_collision(self, path, data, *, environment_only=False):
        for q in path:
            data.qpos[self.arm_qpos] = q
            mujoco.mj_fwdPosition(self.model, data)
            if collision := self._contacts(data, environment_only=environment_only)[2]:
                return collision
        return None

    def transit_is_clear(self, start, goal, data):
        count = max(2, int(np.ceil(np.max(np.abs(goal - start)) / 0.02)) + 1)
        return self.sweep_collision(np.linspace(start, goal, count), data) is None

    def demo_start(self):
        _, _, _, _, _, start, _, _ = self._grasp_waypoints()
        # The folded zero pose intersects convex self-collision geometry in MuJoCo.
        start[0] -= math.copysign(0.10, start[0])
        return start

    def _plan(self):
        pick, place, pick_high, place_high, orientation, high_q, ik_data, limits = self._grasp_waypoints()
        def path(start, end, start_q):
            targets = [start_q]
            for xyz in np.linspace(start, end, 21)[1:]:
                targets.append(self._solve(xyz, orientation, targets[-1], ik_data, limits))
            return np.asarray(targets)

        approach = path(pick_high, pick, high_q)
        lift = path(pick, pick_high, approach[-1])
        transfer = path(pick_high, place_high, lift[-1])
        lower = path(place_high, place, transfer[-1])
        retreat = path(place, place_high, lower[-1])
        for q in np.concatenate((approach, transfer, lower)):
            ik_data.qpos[self.arm_qpos] = q
            mujoco.mj_fwdPosition(self.model, ik_data)
            _, _, collision = self._contacts(ik_data)
            if collision:
                raise ValueError(f"planned sweep has a collision: {collision}")
        return (
            Phase("Ready", 2.5, approach[:1], OPEN, OPEN),
            Phase("Approach", 2.4, approach, OPEN, OPEN),
            Phase("Grasp", 1.3, approach[-1:], OPEN, CLOSED),
            Phase("Lift", 2.4, lift, CLOSED, CLOSED),
            Phase("Transfer", 3.0, transfer, CLOSED, CLOSED),
            Phase("Lower", 2.5, lower, CLOSED, CLOSED),
            Phase("Release", 1.0, lower[-1:], CLOSED, OPEN),
            Phase("Retreat", 2.1, retreat, OPEN, OPEN),
            Phase("Settle", 1.0, retreat[-1:], OPEN, OPEN),
        )

    def move_scene_objects(self, pick, tray, *, allow_pick_on_tray=False):
        """Relocate cup and tray on the tabletop in-place without resetting arm joints."""
        new_pick = np.array(pick, dtype=float)
        new_tray = np.array(tray, dtype=float)
        old_pick, old_tray, old_target = self.pick, self.tray, self.target
        old_pick_on_tray, old_place_on_tray = self.pick_on_tray, self.place_on_tray
        self.pick, self.tray, self.target = new_pick, new_tray, new_tray.copy()
        self.pick_on_tray = bool(allow_pick_on_tray and point_inside_tray(new_pick, new_tray, margin=0.002))
        self.place_on_tray = True
        try:
            self._check_layout()
        except ValueError:
            self.pick, self.tray, self.target = old_pick, old_tray, old_target
            self.pick_on_tray, self.place_on_tray = old_pick_on_tray, old_place_on_tray
            raise
        cup_z = (TRAY_FLOOR if self.pick_on_tray else 0.0) + 0.0008
        cup_qpos = int(self.model.joint("cup_free").qposadr[0])
        self.data.qpos[cup_qpos:cup_qpos + 3] = (float(new_pick[0]), float(new_pick[1]), cup_z)
        self.data.qpos[cup_qpos + 3:cup_qpos + 7] = (1.0, 0.0, 0.0, 0.0)
        self.data.qvel[self.cup_dof:self.cup_dof + 6] = 0.0
        self.model.body_pos[self.model.body("tray").id] = (float(new_tray[0]), float(new_tray[1]), 0.0)
        mujoco.mj_forward(self.model, self.data)
        self.result = None
        self.peak_lift = 0.0
        self.ever_grasped = False

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qpos] = self.phases[0].path[0]
        opening = self.phases[0].jaw_start
        self.data.qpos[self.finger_qpos] = (opening, -opening)
        mujoco.mj_forward(self.model, self.data)
        self.phase_index = 0
        self.phase_time = 0.0
        self.result = None
        self.peak_lift = 0.0
        self.ever_grasped = False
        self.holding_at_mouth = False

    def continue_phases(self, phases, *, target=None, place_on_tray=None, hold_at_end=False):
        """Seamlessly continue from the current live MuJoCo state without resetting arm or cup."""
        if target is not None:
            self.target = np.array(target, dtype=float)
        if place_on_tray is not None:
            self.place_on_tray = bool(place_on_tray)
        self.phases = tuple(phases)
        self.phase_index = 0
        self.phase_time = 0.0
        self.result = None
        self.hold_at_end = bool(hold_at_end)
        self.holding_at_mouth = False

    def preview_continuation(self, phases, *, target=None, place_on_tray=None, hold_at_end=False):
        """Dry-run continuation phases from the current live state without mutating self.data."""
        saved_qpos = self.data.qpos.copy()
        saved_qvel = self.data.qvel.copy()
        saved_phases = self.phases
        saved_idx = self.phase_index
        saved_t = self.phase_time
        saved_res = self.result
        saved_hold = self.hold_at_end
        saved_holding = self.holding_at_mouth
        saved_target = self.target.copy()
        saved_on_tray = self.place_on_tray
        saved_peak = self.peak_lift
        saved_grasped = self.ever_grasped
        try:
            self.continue_phases(phases, target=target, place_on_tray=place_on_tray, hold_at_end=hold_at_end)
            max_ticks = math.ceil(sum(p.seconds for p in self.phases) / DT) + 2 * len(self.phases)
            for _ in range(max_ticks):
                self.step()
                if self.result:
                    break
                if hold_at_end and self.holding_at_mouth:
                    return "Success: cup held upright in air"
            return self.result
        finally:
            self.data.qpos[:] = saved_qpos
            self.data.qvel[:] = saved_qvel
            mujoco.mj_forward(self.model, self.data)
            self.phases = saved_phases
            self.phase_index = saved_idx
            self.phase_time = saved_t
            self.result = saved_res
            self.hold_at_end = saved_hold
            self.holding_at_mouth = saved_holding
            self.target = saved_target
            self.place_on_tray = saved_on_tray
            self.peak_lift = saved_peak
            self.ever_grasped = saved_grasped

    @property
    def phase(self):
        return self.phases[self.phase_index].name

    def _contacts(self, data, *, environment_only=False):
        fingers = set()
        on_tray = False
        collision = None
        for contact in data.contact[: data.ncon]:
            if contact.dist > 0:
                continue
            first, second = contact.geom1, contact.geom2
            bodies = {int(self.model.geom_bodyid[first]), int(self.model.geom_bodyid[second])}
            if self.receiver_xy is not None and self.cup_id in bodies and self.model.body("receiver").id in bodies:
                collision = "cup / receiver"
            if self.cup_id in bodies:
                fingers.update(self.finger_ids & bodies)
                on_tray |= self.tray_floor_id in (first, second)
                if bodies & self.finger_ids:
                    continue
            if bodies & self.arm_body_ids and collision is None:
                if environment_only and bodies <= self.arm_body_ids:
                    continue
                if self.moveit_home and (
                    (bodies == self.home_contact_bodies and contact.dist >= -HOME_SIM_CONTACT_DEPTH
                     and abs(float(data.qpos[self.arm_qpos[2]])) <= 0.12
                     and float(data.qpos[self.arm_qpos[3]]) <= 0.10)
                    or (bodies in self.home_overshoot_pairs and contact.dist >= -0.010
                        and abs(float(data.qpos[self.arm_qpos[2]])) <= 0.08
                        and abs(float(data.qpos[self.arm_qpos[3]])) <= 0.08)
                    or (bodies == self.wrist_contact_bodies and contact.dist >= -WRIST_SIM_CONTACT_DEPTH)
                ):
                    continue
                names = [self.model.geom(i).name or self.model.body(self.model.geom_bodyid[i]).name
                         for i in (first, second)]
                collision = " / ".join(names)
        return fingers, on_tray, collision

    def step(self):
        if self.result is not None:
            return
        phase = self.phases[self.phase_index]
        u = min(1.0, self.phase_time / phase.seconds)
        blend = u**3 * (10 + u * (-15 + 6 * u))
        path_progress = blend * (len(phase.path) - 1)
        interval = min(int(path_progress), len(phase.path) - 1)
        next_interval = min(interval + 1, len(phase.path) - 1)
        if phase.times is None:
            q_target = phase.path[interval] + (path_progress - interval) * (
                phase.path[next_interval] - phase.path[interval]
            )
        else:
            # Match the physical trajectory controller's piecewise linear interpolation.
            q_target = np.array([np.interp(self.phase_time, phase.times, axis) for axis in phase.path.T])
        jaw = phase.jaw_start + blend * (phase.jaw_end - phase.jaw_start)
        d = self.data
        arm_torque = (
            d.qfrc_bias[self.arm_dofs]
            + ARM_KP * (q_target - d.qpos[self.arm_qpos])
            - ARM_KD * d.qvel[self.arm_dofs]
        )
        d.qfrc_applied[self.arm_dofs] = np.clip(arm_torque, -ARM_EFFORT, ARM_EFFORT)
        finger_force = (
            d.qfrc_bias[self.finger_dofs] + 520 * (np.array([jaw, -jaw]) - d.qpos[self.finger_qpos])
            - 5.0 * d.qvel[self.finger_dofs]
        )
        d.qfrc_applied[self.finger_dofs] = np.clip(finger_force, -8.0, 8.0)
        mujoco.mj_step(self.model, d)
        mujoco.mj_forward(self.model, d)
        cup_pose = d.body("cup")
        self.peak_lift = max(self.peak_lift, float(cup_pose.xpos[2]))
        fingers, on_tray, collision = self._contacts(d)
        if collision:
            self.result = f"Failed: unexpected contact ({collision}) during {phase.name}"
            return
        if len(fingers) == 2 and cup_pose.xpos[2] > 0.05:
            self.ever_grasped = True
        self.phase_time += DT
        if self.phase_time + 1e-9 < phase.seconds:
            return
        if phase.name == "Grasp" and len(fingers) != 2:
            self.result = "Failed: cup contact was not detected at both fingertips"
        elif phase.name == "Lift" and (not self.ever_grasped or cup_pose.xpos[2] < 0.08):
            self.result = "Failed: cup did not lift with the gripper"
        elif self.phase_index == len(self.phases) - 1:
            if self.table_only or phase.name == "MoveArm":
                self.result = "Success: arm moved to target" if phase.name == "MoveArm" else "Success: arm returned to home"
                return
            upright = cup_pose.xmat.reshape(3, 3)[2, 2] > 0.98
            if self.hold_at_end:
                if not upright or len(fingers) != 2 or cup_pose.xpos[2] < 0.08:
                    self.result = "Failed: cup was not held upright at mouth"
                else:
                    self.holding_at_mouth = True
                    # Keep phase_time clamped at phase.seconds so PD control continues holding steadily.
                    self.phase_time = phase.seconds
                return
            still = np.linalg.norm(d.qvel[self.cup_dof:self.cup_dof + 3]) < 0.005
            settled_rotation = np.linalg.norm(d.qvel[self.cup_dof + 3:self.cup_dof + 6]) < 0.10
            if self.place_on_tray:
                centered = np.all(np.abs(cup_pose.xpos[:2] - self.tray) < np.array(TRAY_HALF) - CUP_BOTTOM_RADIUS)
                if upright and centered and still and settled_rotation and on_tray and not fingers:
                    self.result = "Success: cup upright and settled on the tray"
                else:
                    self.result = "Failed: cup did not settle upright inside the tray"
            else:
                on_target = np.linalg.norm(cup_pose.xpos[:2] - self.target) < 0.030
                on_table = cup_pose.xpos[2] < 0.012
                if upright and on_target and on_table and still and settled_rotation and not fingers:
                    self.result = "Success: cup upright and settled at target"
                else:
                    self.result = "Failed: cup did not settle upright at target"
        else:
            self.phase_index += 1
            self.phase_time = 0.0
