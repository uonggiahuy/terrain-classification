#!/usr/bin/env bash
# Realtime terrain navigation demo. Usage: run_demo.sh [--port 8765] [--no-browser]
# TERRAIN_ML_PYTHON may point to the Python that has PyTorch and scikit-learn.
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if [[ -z "$TERRAIN_ML_PYTHON" ]]; then
  for p in "$HOME"/{miniconda3,anaconda3,miniforge3}/envs/{ml,ML-terrain}/bin/python; do
    [[ -x "$p" ]] && TERRAIN_ML_PYTHON="$p" && break
  done
fi
[[ -x "$TERRAIN_ML_PYTHON" ]] || { echo "Không tìm thấy môi trường ML; hãy đặt TERRAIN_ML_PYTHON"; exit 1; }
[[ -f "$HERE/../generated/road/semantic_nav.sdf" ]] || { echo "Chưa có world; hãy chạy make_world.py trước"; exit 1; }
source /opt/ros/humble/setup.bash
export TERRAIN_ML_PYTHON
# Own ROS domain and Gazebo partition: the demo never talks to another running simulation.
export IGN_IP=127.0.0.1 ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=77 IGN_PARTITION=terrain_demo
export ROS_LOG_DIR="$HERE/../generated/ros_logs" OPENBLAS_NUM_THREADS=4
exec /usr/bin/python3 "$HERE/server.py" "$@"
