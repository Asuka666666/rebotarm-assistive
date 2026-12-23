"""Local RViz-only preview. No follower controller or hardware command topics."""
import math
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
BRINGUP = HERE.parent / 'src/rebotarm_bringup'
URDF = BRINGUP / 'description/DM/urdf/ReBot_Arm_DM.urdf'
INPUT_TOPIC = '/leader_preview/absolute_input'
RELATIVE_TOPIC = '/leader_preview/relative_input'
INPUT_NAMES = [f'joint{i}' for i in range(1, 7)] + ['handle_raw']
NAMES = [f'joint{i}' for i in range(1, 7)] + ['finger_left']
# Directions verified in RViz. Fixed references, never re-zero at startup.
DIRECTIONS = (-1, -1, 1, 1, 1, -1, 1)
# Preserve the reference measured before reversing the bidirectional axes.
REFERENCE_DEG = (2.6, 0., 0., 1.8, 0.8, -5.4, -0.4)
REST = (0., 0., 0., 0., 0., 0., 0.025)


def absolute_positions(raw, bounds):
    if len(raw) != 7 or not all(math.isfinite(v) for v in raw):
        raise ValueError("Invalid leader sample")
    return positions([v - zero for v, zero in zip(raw, REFERENCE_DEG)], bounds)


def limits():
    root = ET.parse(URDF)
    bounds = []
    for name in NAMES:
        item = root.find(f"joint[@name='{name}']/limit")
        bounds.append((float(item.get('lower')), float(item.get('upper'))))
    return bounds


def positions(delta, bounds):
    # Provisional 90-degree handle travel maps to 50 mm per finger.
    scale = [math.pi / 180] * 6 + [0.05 / 90]
    # J2/J3 unfold from zero towards negative URDF angles. Preserve the
    # sign outside the folded deadband, so the limit cannot mirror motion.
    delta = list(delta)
    for i in (1, 2):
        if abs(delta[i]) <= 0.25:
            delta[i] = 0.
    return [max(lo, min(hi, rest + sign * d * unit))
            for d, sign, unit, rest, (lo, hi) in zip(delta, DIRECTIONS, scale, REST, bounds)]


def publish():
    import rclpy
    import serial
    from serial.tools.list_ports import comports
    from sensor_msgs.msg import JointState
    from read_fashionstar_leader import PORT, IDS, query

    matches = [p.device for p in comports() if (p.vid, p.pid) == (0x1a86, 0x7523)]
    if matches != [str(PORT.resolve(strict=True))]:
        sys.exit('Expected a single CH340 adapter')
    bounds = limits()
    with serial.Serial(str(PORT), 1000000, timeout=.025, write_timeout=.1, exclusive=True) as bus:
        for attempt in range(12):
            try:
                bus.reset_input_buffer()
                for i in IDS:
                    query(bus, i, ping=True)
                break
            except ValueError:
                if attempt == 11:
                    raise
                time.sleep(.15)
        rclpy.init()
        try:
            node = rclpy.create_node('fashionstar_preview')
            pub = node.create_publisher(JointState, '/leader_preview/joint_states', 1)
            controls = node.create_publisher(JointState, INPUT_TOPIC, 1)
            relative = node.create_publisher(JointState, RELATIVE_TOPIC, 1)
            failures = 0
            while rclpy.ok():
                start = time.monotonic()
                try:
                    raw = [query(bus, i) for i in IDS]
                except ValueError as exc:
                    failures += 1
                    if failures in (1, 3) or failures % 30 == 0:
                        node.get_logger().warning(f'主臂读取失败，暂停发布并重试 ({failures}): {exc}')
                    time.sleep(.1 if failures >= 3 else .01)
                    bus.reset_input_buffer()
                    continue
                if failures:
                    node.get_logger().info('主臂数据恢复')
                failures = 0
                msg = JointState(name=NAMES, position=absolute_positions(raw, bounds))
                msg.header.stamp = node.get_clock().now().to_msg()
                # Keep the unscaled handle reading separate from RViz finger travel.
                controls.publish(JointState(header=msg.header, name=INPUT_NAMES,
                                            position=list(msg.position[:6]) + [math.radians(raw[6])]))
                # Apply verified signs, but never clip the leader before differencing.
                relative.publish(JointState(header=msg.header, name=INPUT_NAMES,
                    position=[math.radians(a*d) for a,d in zip(raw, DIRECTIONS)]))
                pub.publish(msg)
                time.sleep(max(0, start + 1/40 - time.monotonic()))
        finally:
            rclpy.try_shutdown()


def launch_preview():
    from launch import LaunchDescription, LaunchService
    from launch.actions import ExecuteProcess, Shutdown
    from launch_ros.actions import Node
    from launch_ros.parameter_descriptions import ParameterValue
    sys.path.insert(0, str(BRINGUP / 'launch'))
    from rviz_urdf_compat import make_rviz_compatible
    description = ParameterValue(make_rviz_compatible(URDF.read_text()), value_type=str)
    service = LaunchService()
    service.include_launch_description(LaunchDescription([
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             remappings=[('joint_states', '/leader_preview/joint_states')],
             parameters=[{'robot_description': description, 'publish_frequency': 30.0}],
             on_exit=Shutdown()),
        ExecuteProcess(cmd=[sys.executable, str(HERE / 'leader_preview.py'), '--reader'],
                       output='screen', on_exit=Shutdown()),
        Node(package='rviz2', executable='rviz2', arguments=['-d', str(HERE / 'leader_preview.rviz')],
             output='screen', on_exit=Shutdown()),
    ]))
    return service.run()


if __name__ == '__main__':
    if sys.argv[1:] == ['--reader']:
        try:
            publish()
        except KeyboardInterrupt:
            pass
    else:
        sys.exit(launch_preview())
