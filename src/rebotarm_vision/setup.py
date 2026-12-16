from glob import glob

from setuptools import setup

package_name = "rebotarm_vision"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="monkeyking",
    maintainer_email="user@example.com",
    description="Task 3: hand gesture recognition via MediaPipe Hands",
    license="MIT",
    entry_points={
        "console_scripts": [
            "palm_follow_node = rebotarm_vision.palm_follow_node:main",
            "tabletop_detector_node = rebotarm_vision.tabletop_detector_node:main",
            "tabletop_calibrate = rebotarm_vision.tabletop_calibrate:main",
            "generate_aruco_markers = rebotarm_vision.aruco_sheet:main",
            "wrist_detector_node = rebotarm_vision.wrist_detector_node:main",
            "wrist_ibvs_calibrate = rebotarm_vision.wrist_ibvs_calibrate:main",
            "vision_gesture_node = rebotarm_vision.vision_gesture_node:main",
            "assistive_vision_node = rebotarm_vision.assistive_vision_node:main",
        ],
    },
)
