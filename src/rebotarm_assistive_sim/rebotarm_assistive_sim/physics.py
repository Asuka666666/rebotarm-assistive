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
TABLE_XY = (0.35, 0.0)
TABLE_HALF = (0.23, 0.28)
CUP_RADIUS = 0.027
CUP_HEIGHT = 0.076
CUP_MASS = 0.058
TRAY_HALF = (0.071, 0.064)
TRAY_FLOOR = 0.008
GRASP_HEIGHT = 0.047
OPEN = 0.043
CLOSED = 0.015
DT = 0.002


def _xml_numbers(values):
    return " ".join(str(float(value)) for value in values)


def _box(parent, name, position, half_size, **attributes):
    return ET.SubElement(
        parent, "geom", name=name, type="box", pos=_xml_numbers(position),
        size=_xml_numbers(half_size), **attributes,
    )


def _add_scene(root, pick, tray):
    world = root.find("worldbody")
    support = {"friction": "0.75 0.012 0.001", "condim": "4"}
    _box(world, "table", (*TABLE_XY, -0.023), (*TABLE_HALF, 0.023), **support)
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

    cup = ET.SubElement(world, "body", name="cup", pos=_xml_numbers((*pick, 0.0008)))
    ET.SubElement(cup, "freejoint", name="cup_free")
    ET.SubElement(
        cup, "geom", name="cup_base", type="cylinder", pos="0 0 0.002",
        size=_xml_numbers((CUP_RADIUS - 0.0005, 0.002)), mass="0.018", **support,
    )
    sides = 16
    thickness = 0.00125
    radius = CUP_RADIUS - thickness
    wall_mass = (CUP_MASS - 0.018) / sides
    for index in range(sides):
        angle = index * (2 * math.pi / sides)
        _box(
            cup, f"cup_wall_{index:02d}",
            (radius * math.cos(angle), radius * math.sin(angle), (CUP_HEIGHT + 0.004) / 2),
            (thickness, CUP_RADIUS * math.tan(math.pi / sides), (CUP_HEIGHT - 0.004) / 2),
            euler=_xml_numbers((0, 0, angle)), mass=str(wall_mass), **support,
        )


def _dm_model(urdf_path, pick, tray):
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
    _add_scene(root, pick, tray)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


@dataclass(frozen=True)
class Phase:
    name: str
    seconds: float
    path: np.ndarray
    jaw_start: float
    jaw_end: float


class CupTransfer:
    def __init__(self, urdf_path: Path, pick, tray):
        self.pick = np.array(pick, dtype=float)
        self.tray = np.array(tray, dtype=float)
        self._check_layout()
        self.model = _dm_model(urdf_path, self.pick, self.tray)
        self.data = mujoco.MjData(self.model)
        self.arm_qpos, self.arm_dofs = self._joint_addresses(ARM_JOINTS)
        self.finger_qpos, self.finger_dofs = self._joint_addresses(FINGERS)
        self.cup_id = self.model.body("cup").id
        self.cup_dof = self.model.joint("cup_free").dofadr[0]
        self.finger_ids = {self.model.body(f"{name}_link").id for name in FINGERS}
        self.arm_body_ids = {self.model.body(name).id for name in ARM_BODIES}
        self.tray_floor_id = self.model.geom("tray_floor").id
        self.phases = self._plan()
        self.reset()

    def _check_layout(self):
        for point, margin in ((self.pick, (CUP_RADIUS, CUP_RADIUS)), (self.tray, TRAY_HALF)):
            if point.shape != (2,) or not np.all(np.isfinite(point)):
                raise ValueError("cup and tray positions must each contain two finite coordinates")
            if np.any(np.abs(point - TABLE_XY) + margin + 0.006 > TABLE_HALF):
                raise ValueError("cup and tray must fit inside the table")
        if np.all(np.abs(self.pick - self.tray) < np.array(TRAY_HALF) + CUP_RADIUS + 0.014):
            raise ValueError("cup and tray starting areas overlap")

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

    def _plan(self):
        ik_data = mujoco.MjData(self.model)
        ik_data.qpos[self.finger_qpos] = (OPEN, -OPEN)
        limits = np.array([self.model.joint(name).range for name in ARM_JOINTS])
        pick = np.array((*self.pick, GRASP_HEIGHT))
        place = np.array((*self.tray, GRASP_HEIGHT + TRAY_FLOOR + 0.008))
        pick_high = np.array((*self.pick, 0.195))
        place_high = np.array((*self.tray, 0.195))
        # Keep the jaw closing axis horizontal and angle the wrist above the table.
        orientation = Rotation.from_euler("xyz", (0, math.pi / 4, 0.90)).as_matrix()
        seed = np.array((math.atan2(pick[1], pick[0]), -0.75, -0.95, 0, 0, 0))
        high_q = self._solve(pick_high, orientation, seed, ik_data, limits)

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

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qpos] = self.phases[0].path[0]
        self.data.qpos[self.finger_qpos] = (OPEN, -OPEN)
        mujoco.mj_forward(self.model, self.data)
        self.phase_index = 0
        self.phase_time = 0.0
        self.result = None
        self.peak_lift = 0.0
        self.ever_grasped = False

    @property
    def phase(self):
        return self.phases[self.phase_index].name

    def _contacts(self, data):
        fingers = set()
        on_tray = False
        collision = None
        for contact in data.contact[: data.ncon]:
            if contact.dist > 0:
                continue
            first, second = contact.geom1, contact.geom2
            bodies = {int(self.model.geom_bodyid[first]), int(self.model.geom_bodyid[second])}
            if self.cup_id in bodies:
                fingers.update(self.finger_ids & bodies)
                on_tray |= self.tray_floor_id in (first, second)
                if bodies & self.finger_ids:
                    continue
            if bodies & self.arm_body_ids and collision is None:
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
        q_target = phase.path[interval] + (path_progress - interval) * (
            phase.path[next_interval] - phase.path[interval]
        )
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
            upright = cup_pose.xmat.reshape(3, 3)[2, 2] > 0.98
            centered = np.all(np.abs(cup_pose.xpos[:2] - self.tray) < np.array(TRAY_HALF) - CUP_RADIUS)
            still = np.linalg.norm(d.qvel[self.cup_dof:self.cup_dof + 3]) < 0.005
            settled_rotation = np.linalg.norm(d.qvel[self.cup_dof + 3:self.cup_dof + 6]) < 0.10
            if upright and centered and still and settled_rotation and on_tray and not fingers:
                self.result = "Success: cup upright and settled on the tray"
            else:
                self.result = "Failed: cup did not settle upright inside the tray"
        else:
            self.phase_index += 1
            self.phase_time = 0.0
