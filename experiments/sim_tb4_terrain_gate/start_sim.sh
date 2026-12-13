#!/usr/bin/env bash
# Start the terrain-gate simulation detached.
#   start_sim.sh <terrain> <light> [gui=false] [log file]
# Example: start_sim.sh grass L3            -> generated/worlds/terrain_gate_grass_L3.sdf
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TERRAIN="$1"; LIGHT="$2"; GUI="${3:-false}"; LOG="${4:-$HERE/generated/sim.log}"
WORLD="$HERE/generated/worlds/terrain_gate_${TERRAIN}_${LIGHT}.sdf"
[ -f "$WORLD" ] || { echo "missing $WORLD (run make_textures.py + make_worlds.py)"; exit 1; }
mkdir -p "$(dirname "$LOG")"
setsid nohup nice -n 10 bash -c "source /opt/ros/humble/setup.bash && exec ros2 launch '$HERE/launch/terrain_gate_sim.launch.py' world_file:='$WORLD' gui:=$GUI" \
  > "$LOG" 2>&1 < /dev/null &
echo "started $(basename "$WORLD") (log: $LOG)"
