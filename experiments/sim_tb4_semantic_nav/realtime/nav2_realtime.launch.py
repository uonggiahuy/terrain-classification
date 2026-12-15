"""Nav2 for the realtime demo: same stock TurtleBot 4 settings as ``nav2_semantic.launch.py``.

Differences from the offline experiment: no map_server (``engine.py`` publishes ``/map`` and keeps
updating it), the global costmap is refreshed at 2 Hz, and the inflation suits uncertain borders.
``max_speed:=`` limits the forward speed.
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
    speed = float(LaunchConfiguration("max_speed").perform(context))
    stock = Path(get_package_share_directory("turtlebot4_navigation")) / "config" / "nav2.yaml"
    params = yaml.safe_load(stock.read_text())
    for name, laser in (("local_costmap", "voxel_layer"), ("global_costmap", "obstacle_layer")):
        costmap = params[name][name]["ros__parameters"]
        costmap["plugins"] = ["static_layer", "inflation_layer"]
        costmap.pop(laser)
        # Terrain borders are no walls and the live map is uncertain there. A small hard radius keeps the robot
        # from being trapped by one changed cell; the wide, slowly falling cost keeps its path away from borders.
        costmap["robot_radius"] = 0.12
        costmap["inflation_layer"].update(inflation_radius=0.9, cost_scaling_factor=2.0)
    params["global_costmap"]["global_costmap"]["ros__parameters"]["update_frequency"] = 2.0
    params["planner_server"]["ros__parameters"]["GridBased"]["allow_unknown"] = False  # drive on seen ground only
    follow = params["controller_server"]["ros__parameters"]["FollowPath"]
    follow["max_vel_x"] = follow["max_speed_xy"] = speed
    params["velocity_smoother"]["ros__parameters"]["max_velocity"][0] = speed
    with tempfile.NamedTemporaryFile("w", suffix="_nav2.yaml", delete=False) as handle:
        yaml.safe_dump(params, handle)

    drive = [("cmd_vel", "cmd_vel_nav")]
    nodes = [("nav2_controller", "controller_server", drive), ("nav2_smoother", "smoother_server", []),
             ("nav2_planner", "planner_server", []), ("nav2_behaviors", "behavior_server", drive),
             ("nav2_bt_navigator", "bt_navigator", []),
             ("nav2_velocity_smoother", "velocity_smoother",
              drive + [("cmd_vel_smoothed", "/diffdrive_controller/cmd_vel_unstamped")])]
    actions = [Node(package=p, executable=x, name=x, parameters=[handle.name], remappings=r, output="log")
               for p, x, r in nodes]
    actions.append(Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_demo",
                        parameters=[{"use_sim_time": True, "autostart": True, "bond_timeout": 20.0,
                                     "node_names": [n[1] for n in nodes]}]))
    return actions


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument("max_speed", default_value="0.26"),
                              OpaqueFunction(function=_setup)])
