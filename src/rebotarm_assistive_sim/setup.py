from setuptools import setup

package = "rebotarm_assistive_sim"

setup(
    name=package,
    version="0.1.0",
    packages=[package],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package}"]),
        (f"share/{package}", ["package.xml", "README.md"]),
        (f"share/{package}/launch", ["launch/cup_transfer.launch.py", "launch/cup_pour.launch.py"]),
        (f"share/{package}/rviz", ["rviz/cup_transfer.rviz", "rviz/cup_pour.rviz"]),
    ],
    install_requires=["setuptools"],
    maintainer="reBotArm Maintainers",
    maintainer_email="support@example.com",
    description="B601 DM cup transfer with MuJoCo dynamics and RViz visualization.",
    license="Apache-2.0",
    entry_points={"console_scripts": [f"cup_transfer = {package}.node:main", f"cup_pour = {package}.pour_node:main"]},
)
