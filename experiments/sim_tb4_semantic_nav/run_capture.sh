#!/usr/bin/env bash
# Stage 1: headless camera-rig world -> generated/<scenario>/capture/. Run make_world.py first.
# Usage: run_capture.sh [scenario=road]
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; SCENARIO="${1:-road}"; GEN="$HERE/generated/$SCENARIO"
[[ -f "$GEN/semantic_capture.sdf" ]] || { echo "unknown scenario or make_world.py not run: $SCENARIO"; exit 1; }
source /opt/ros/humble/setup.bash
export IGN_IP=127.0.0.1 ROS_LOCALHOST_ONLY=1   # loopback only: losing Wi-Fi must not stop the simulator
N=$(/usr/bin/python3 -c "import yaml;print(yaml.safe_load(open('$HERE/config.yaml'))['capture']['headings'])")
PIDS=()
trap 'for p in "${PIDS[@]}"; do pkill -s "$p" || true; done; sleep 2; for p in "${PIDS[@]}"; do pkill -KILL -s "$p" || true; done' EXIT
setsid nice -n 10 ign gazebo -s -r --headless-rendering -v 2 "$GEN/semantic_capture.sdf" > "$GEN/capture_sim.log" 2>&1 & PIDS+=($!)
TOPICS=(); for v in overview overview_3d; do TOPICS+=("/$v@sensor_msgs/msg/Image[ignition.msgs.Image"); done; for ((i=0;i<N;i++)); do TOPICS+=("/rig/cam_$i@sensor_msgs/msg/Image[ignition.msgs.Image"); done
setsid /opt/ros/humble/lib/ros_gz_bridge/parameter_bridge "${TOPICS[@]}" > "$GEN/capture_bridge.log" 2>&1 & PIDS+=($!)
/usr/bin/python3 "$HERE/ros/capture.py" "$SCENARIO"
