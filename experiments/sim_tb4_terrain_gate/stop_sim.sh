#!/usr/bin/env bash
# Stop every process started by terrain_gate_sim.launch.py (Gazebo server, bridges, TB4/Create3 nodes).
# Never signals its own ancestors (a calling shell may mention the launch file in its command line).
PATTERNS="terrain_gate_sim.launch.py|ign gazebo|ros_gz_bridge/parameter_bridge|ros_ign_gazebo/create|turtlebot4_node|irobot_create_|robot_state_publisher|static_transform_publisher|controller_manager|spawner|terrain_gate_node"

ancestors=" "
pid=$$
while [ "$pid" -gt 1 ] 2>/dev/null; do
  ancestors+="$pid "
  pid=$(ps -o ppid= -p "$pid" | tr -d ' ')
  [ -z "$pid" ] && break
done

targets() { pgrep -f "$PATTERNS" | while read -r p; do [[ "$ancestors" == *" $p "* ]] || echo "$p"; done; }

for sig in TERM KILL; do
  pids=$(targets)
  [ -n "$pids" ] && kill "-$sig" $pids 2>/dev/null
  sleep 2
done
echo "remaining simulation processes: $(targets | wc -l)"
