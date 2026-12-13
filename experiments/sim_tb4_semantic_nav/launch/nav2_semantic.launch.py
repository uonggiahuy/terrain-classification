"""Nav2 stack for one semantic map (``map:=<abs yaml>``).

Planner, controller, smoother and behaviours are the stock TurtleBot 4 settings for every
model. Only these are changed: laser layers are removed (the world has no obstacles, so
the semantic map is the only cost source), unknown space is not traversable, and the
velocity output goes to the diff-drive controller. AMCL is replaced by the ground-truth
``map -> odom`` transform from ``run_navigation.py`` so localization error cannot mask
differences between terrain models.
"""

import tempfile
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = Path(__file__).resolve().parents[1]


def _setup(context):
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    stock = Path(get_package_share_directory("turtlebot4_navigation")) / "config" / "nav2.yaml"
    params = yaml.safe_load(stock.read_text())
    for name, laser in (("local_costmap", "voxel_layer"), ("global_costmap", "obstacle_layer")):
        costmap = params[name][name]["ros__parameters"]
        costmap["plugins"] = ["static_layer", "inflation_layer"]
        costmap.pop(laser)
        costmap["robot_radius"] = cfg["navigation"]["robot_radius"]
    params["planner_server"]["ros__parameters"]["GridBased"]["allow_unknown"] = False
    handle = tempfile.NamedTemporaryFile("w", suffix="_nav2.yaml", delete=False)
    with handle:
        yaml.safe_dump(params, handle)

    sim = {"use_sim_time": True}
    nodes = [("nav2_map_server", "map_server", [sim, {"yaml_filename": LaunchConfiguration("map").perform(context)}], []),
             ("nav2_controller", "controller_server", [handle.name], [("cmd_vel", "cmd_vel_nav")]),
             ("nav2_smoother", "smoother_server", [handle.name], []),
             ("nav2_planner", "planner_server", [handle.name], []),
             ("nav2_behaviors", "behavior_server", [handle.name], [("cmd_vel", "cmd_vel_nav")]),
             ("nav2_bt_navigator", "bt_navigator", [handle.name], []),
             ("nav2_velocity_smoother", "velocity_smoother", [handle.name],
              [("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", "/diffdrive_controller/cmd_vel_unstamped")])]
    actions = [Node(package=p, executable=x, name=x, parameters=prm, remappings=r, output="log")
               for p, x, prm, r in nodes]
    actions.append(Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_semantic",
                        parameters=[sim, {"autostart": True, "bond_timeout": 20.0, "node_names": [n[1] for n in nodes]}]))
    return actions


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument("map"), OpaqueFunction(function=_setup)])
