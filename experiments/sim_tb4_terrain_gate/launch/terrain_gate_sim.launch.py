"""Launch Ignition Gazebo with a terrain-gate world and spawn a TurtleBot 4.

Mirrors ``turtlebot4_ignition_bringup/ignition.launch.py`` but (1) loads a world by
absolute path, (2) can run the server headless (``gui:=false``), and (3) bridges the
TB4's own ``/sim_ground_truth_pose`` is used to score trials against ground truth.
TB4's bridges name topics after the ``world`` launch configuration, so it is set to the
world *name* (file stem) here.

    source /opt/ros/humble/setup.bash
    ros2 launch experiments/sim_tb4_terrain_gate/launch/terrain_gate_sim.launch.py \
        world_file:=<abs path to .sdf> gui:=false x:=-4.0 y:=0.0 yaw:=3.1416

The robot spawns docked (dock in front of it), so it faces -x at the start pose and
the gate node undocks it, which turns it around to face +x toward the square.
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction,
                            SetEnvironmentVariable, SetLaunchConfiguration)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    world = Path(LaunchConfiguration("world_file").perform(context)).resolve()
    if not world.is_file():
        raise FileNotFoundError(f"World not found: {world}")
    world_name = world.stem
    gui = LaunchConfiguration("gui").perform(context) == "true"

    tb4_bringup = get_package_share_directory("turtlebot4_ignition_bringup")
    tb4_description = get_package_share_directory("turtlebot4_description")
    create_description = get_package_share_directory("irobot_create_description")
    create_bringup = get_package_share_directory("irobot_create_ignition_bringup")
    tb4_gui_plugins = get_package_share_directory("turtlebot4_ignition_gui_plugins")
    create_plugins = get_package_share_directory("irobot_create_ignition_plugins")
    ros_ign_gazebo = get_package_share_directory("ros_ign_gazebo")

    resource_path = ":".join([
        str(world.parent),
        os.path.join(tb4_bringup, "worlds"),
        os.path.join(create_bringup, "worlds"),
        str(Path(tb4_description).parent.resolve()),
        str(Path(create_description).parent.resolve()),
    ])
    ign_args = f"{world} -r -v 2"
    if gui:
        ign_args += " --gui-config " + os.path.join(tb4_bringup, "gui", "standard", "gui.config")
    else:
        ign_args += " -s --headless-rendering"

    return [
        SetLaunchConfiguration("world", world_name),
        SetEnvironmentVariable("IGN_GAZEBO_RESOURCE_PATH", resource_path),
        SetEnvironmentVariable("IGN_GUI_PLUGIN_PATH", ":".join([
            os.path.join(tb4_gui_plugins, "lib"), os.path.join(create_plugins, "lib")])),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(ros_ign_gazebo, "launch", "ign_gazebo.launch.py")),
            launch_arguments=[("ign_args", ign_args)]),
        Node(package="ros_gz_bridge", executable="parameter_bridge", name="clock_bridge",
             arguments=["/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock"], output="log"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(tb4_bringup, "launch", "turtlebot4_spawn.launch.py")),
            launch_arguments=[("model", "standard"), ("use_sim_time", "true"),
                              ("x", LaunchConfiguration("x")), ("y", LaunchConfiguration("y")),
                              ("z", "0.0"), ("yaw", LaunchConfiguration("yaw"))]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("world_file", description="Absolute path to a terrain-gate .sdf world"),
        DeclareLaunchArgument("gui", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("x", default_value="-4.0"),
        DeclareLaunchArgument("y", default_value="0.0"),
        DeclareLaunchArgument("yaw", default_value="3.1416"),
        OpaqueFunction(function=_setup),
    ])
