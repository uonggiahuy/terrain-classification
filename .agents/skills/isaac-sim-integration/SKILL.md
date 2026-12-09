---
name: isaac-sim-integration
description: Integrate the terrain patch classifier with a simulated robot RGB camera in NVIDIA Isaac Sim after verifying simulator version and isolating environments. Use for simulation setup, camera adapter, and robot demo work.
---

# NVIDIA Isaac Sim Integration

## Strict Pre-Flight & Safety Rules
1. **Verify Before Coding:** Inspect the workstation's actual installed NVIDIA Isaac Sim version, Omniverse Python version, GPU driver, and available robot/scene USD assets before implementing any simulator API calls.
2. **Environment Isolation:** If Isaac Sim's bundled Python or dependencies conflict with `ML-terrain`, keep the Isaac Sim runtime completely separate from the training environment. Bridge via a clean adapter/IPC or isolated inference runner; do NOT pollute `requirements.txt` with unverified simulator packages.
3. **No Automatic Installs/Downloads:** Never auto-install Isaac Sim, never auto-download robot USD assets, and never write speculative Isaac Sim API code based on guessed version signatures.
4. **Strict Scope Boundary:** Only implement robot RGB camera acquisition -> `64x64` patch terrain classification -> visualization & latency/FPS demo. **Do NOT** implement Reinforcement Learning, SLAM, autonomous navigation, or path planning.

## Integration Workflow
Use `src/simulation/` (`camera_interface.py`, `terrain_classifier.py`, `robot_demo.py`, `README.md`) and `configs/simulation.yaml`:
1. **Environment & Version Check:** Record verified `isaac_sim_version`, `python_environment`, `robot.asset_name`, and `camera.prim_path` in `configs/simulation.yaml` (replace `null` placeholders only with verified values).
2. **Camera Adapter (`camera_interface.py`):** Implement `IsaacSimCameraAdapter` returning `CameraFrame(rgb, timestamp_sec, frame_id, camera_id)` in RGB `uint8 (H, W, 3)` format.
3. **Classifier Bridge (`terrain_classifier.py`):** Pass `CameraFrame` into `RealtimeTerrainPredictor` / `BasePatchPredictor` using a trained checkpoint from `checkpoints/<model>/<experiment_id>/`.
4. **Demo & Metrics (`robot_demo.py`):** Run the simulated robot camera demo, render patch-level terrain overlay (clearly labeled as patch classification, not semantic segmentation), and save real measured latency/FPS logs to `results/metrics/simulation/<experiment_id>/`.
