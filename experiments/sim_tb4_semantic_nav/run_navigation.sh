#!/usr/bin/env bash
# Stage 3: TB4 world + Nav2 trials. Usage: run_navigation.sh [scenario=road] [gui=false] [run_navigation.py args...]
# Reuses the launch file of sim_tb4_terrain_gate. Only processes of its own session are ever signalled.
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; GATE="$HERE/../sim_tb4_terrain_gate"
SCENARIO="${1:-road}"; shift || true
GUI="${1:-false}"; shift || true
GEN="$HERE/generated/$SCENARIO"
[[ -f "$GEN/semantic_nav.sdf" ]] || { echo "unknown scenario or make_world.py not run: $SCENARIO"; exit 1; }
source /opt/ros/humble/setup.bash
export IGN_IP=127.0.0.1 ROS_LOCALHOST_ONLY=1   # loopback only: losing Wi-Fi must not stop the simulator
export ROS_LOG_DIR="$HERE/generated/ros_logs"
read -r X Y YAW < <(/usr/bin/python3 -c "import yaml;s=yaml.safe_load(open('$HERE/config.yaml'))['navigation']['spawn'];print(s['x'],s['y'],s['yaw'])")
setsid nice -n 5 ros2 launch "$GATE/launch/terrain_gate_sim.launch.py" world_file:="$GEN/semantic_nav.sdf" \
  gui:="$GUI" x:="$X" y:="$Y" yaw:="$YAW" > "$GEN/nav_sim.log" 2>&1 < /dev/null &
SIM=$!   # setsid in a background job keeps this pid, so it is also the session id
cleanup() {
  for sig in INT TERM KILL; do pkill -"$sig" -s "$SIM" 2>/dev/null || true; sleep 3; done
  echo "remaining simulation processes: $(pgrep -s "$SIM" | wc -l)"
}
trap cleanup EXIT
/usr/bin/python3 "$HERE/ros/prepare_world.py" "$SCENARIO"
sleep 45   # controllers need time to spawn
# Create 3 motion_control streams zero velocities to the same diff-drive topic while idle and
# stalls Nav2 (measured 0.08 m instead of 1 m), so it is stopped for this experiment.
pkill -s "$SIM" -x motion_control || { echo "motion_control not found; is the simulator up? see $GEN/nav_sim.log"; exit 1; }
/usr/bin/python3 "$HERE/ros/run_navigation.py" "$SCENARIO" "$@"
