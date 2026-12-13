"""Stage 0: build the Gazebo worlds of every scenario (``ml`` environment).

    python experiments/sim_tb4_semantic_nav/make_world.py

Each region is a model whose relief mesh is both its visual and its collision shape.
Writes to ``generated/`` (git-ignored): shared ``textures/`` and, per scenario, ``meshes/``,
``height.npy``, ``layout.json``, ``semantic_nav.sdf`` (robot) and ``semantic_capture.sdf`` (camera rig).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(HERE.parent / "sim_tb4_terrain_gate")]
import make_worlds as gate  # noqa: E402
import scenario  # noqa: E402
import terrain  # noqa: E402
from textures import build_textures  # noqa: E402

MARKER_FLAG = 0x2  # visibility bit of the A/B markers, masked out of the capture cameras

REGION = """    <model name="{name}">
      <static>true</static>
      <link name="link">
        <collision name="collision"><geometry><mesh><uri>file://{mesh}</uri></mesh></geometry></collision>
        <visual name="visual">
          <geometry><mesh><uri>file://{mesh}</uri></mesh></geometry>
          <material>
            <ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0.05 0.05 0.05 1</specular>
            <pbr><metal>
              <albedo_map>{texture}</albedo_map><roughness>1.0</roughness><metalness>0.0</metalness>
            </metal></pbr>
          </material>
        </visual>
      </link>
    </model>
"""
CAMERA = """        <sensor name="{name}" type="camera">
          <pose>0 0 0 0 0 {yaw:.6f}</pose>
          <topic>{topic}</topic>
          <update_rate>{rate}</update_rate>
          <always_on>1</always_on>
          <camera>
            <horizontal_fov>{hfov}</horizontal_fov>
            <image><width>{width}</width><height>{height}</height><format>R8G8B8</format></image>
            <clip><near>0.1</near><far>100</far></clip>
            <visibility_mask>{mask}</visibility_mask>
          </camera>
        </sensor>
"""


def marker(name: str, pose: dict, z: float, color: str, radius: float) -> str:
    """Visual-only ring, pole and flag; no collision, so it cannot affect navigation."""
    material = f"<material><ambient>{color} 1</ambient><diffuse>{color} 1</diffuse><emissive>{color} 1</emissive></material>"
    shapes = {
        "disc": ("0 0 0.04 0 0 0", f"<cylinder><radius>{radius}</radius><length>0.01</length></cylinder>"),
        "pole": (f"0 {radius} 0.75 0 0 0", "<cylinder><radius>0.03</radius><length>1.5</length></cylinder>"),
        "flag": (f"0.3 {radius} 1.3 0 0 0", "<box><size>0.6 0.03 0.4</size></box>"),
    }
    visuals = "".join(
        f'<visual name="{part}"><pose>{offset}</pose><cast_shadows>false</cast_shadows>'
        f"<visibility_flags>{MARKER_FLAG}</visibility_flags><geometry>{shape}</geometry>{material}</visual>"
        for part, (offset, shape) in shapes.items())
    return (f'    <model name="{name}"><static>true</static><pose>{pose["x"]} {pose["y"]} {z:.3f} 0 0 0</pose>'
            f'<link name="link">{visuals}</link></model>\n')


def capture_rig(cfg: dict) -> str:
    """Camera rig (one camera per heading) and the two documentation cameras."""
    cam, heads, size = cfg["camera"], cfg["capture"]["headings"], cfg["world"]["size"]
    rig = "".join(CAMERA.format(name=f"cam_{i}", topic=f"rig/cam_{i}", yaw=2 * math.pi * i / heads, rate=10,
                                hfov=cam["hfov_rad"], width=cam["width"], height=cam["height"],
                                mask=0xFFFFFFFF ^ MARKER_FLAG) for i in range(heads))
    views = {"overview": f"{size / 2} {size / 2} {1.2 * size} 0 1.5708 1.5708", "overview_3d": f"{-0.15 * size} {-0.15 * size} {0.3 * size} 0 0.4 0.7854"}
    overview = "".join(
        f'    <model name="{name}"><static>true</static><pose>{pose}</pose><link name="link">\n'
        + CAMERA.format(name="cam", topic=name, yaw=0, rate=1, hfov=0.82, width=1000, height=1000, mask=0xFFFFFFFF)
        + "    </link></model>\n" for name, pose in views.items())
    return ('    <plugin name="ignition::gazebo::systems::Sensors" filename="ignition-gazebo-sensors-system">'
            "<render_engine>ogre2</render_engine></plugin>\n"
            f'    <model name="rig"><pose>0.5 0.5 1 0 0 0</pose><link name="link"><gravity>false</gravity>\n{rig}'
            f"    </link></model>\n{overview}")


def build_scenario(cfg: dict, out: Path, names: list[str], tex_dir: Path, frames: dict) -> None:
    """Write the relief, the meshes, both SDF worlds and the ground-truth layout of one scenario."""
    world, relief, nav = cfg["world"], cfg["relief"], cfg["navigation"]
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    cells, region_ids = terrain.label_cells(world, names, relief["step"])
    height = terrain.height_field(cells, names, relief, cfg["seed"])
    if height.min() <= 0:
        raise ValueError("terrain dips below the simulator ground plane; raise relief.base")
    np.save(out / "height.npy", height)

    models = []
    for i, region in enumerate([{"name": f"{world['base']}_base", "label": world["base"]}, *world["regions"]]):
        mesh = out / "meshes" / f"{region['name']}.obj"
        terrain.write_mesh(mesh, height, region_ids == i, relief["step"], world["texture_period"])
        models.append(REGION.format(name=region["name"], mesh=mesh, texture=tex_dir / f"{region['label']}.png"))
    for name, pose, color, radius in (("marker_A", nav["start"], "0.04 0.39 0.9", 0.3),
                                      ("marker_B_goal", nav["goal"], "0.9 0.1 0.1", nav["goal_tolerance"])):
        z = scenario.ground_pose(height, relief["step"], pose["x"], pose["y"])[0]
        models.append(marker(name, pose, z, color, radius))

    light = gate.LIGHTS[world["light"]]
    dx, dy, dz = gate.sun_direction(light["elevation_deg"])
    for name, extra in (("semantic_nav", ""), ("semantic_capture", capture_rig(cfg))):
        header = gate.HEADER.format(world=name, amb=light["ambient"], dif=light["diffuse"], dx=dx, dy=dy, dz=dz)
        (out / f"{name}.sdf").write_text(header + extra + "".join(models) + gate.FOOTER)
    regions = [{"rect": r["rect"], "index": names.index(r["label"])} for r in world["regions"]]
    (out / "layout.json").write_text(json.dumps(
        {"class_names": names, "regions": regions, "texture_frames": frames}, indent=2))
    print(f"{cfg['scenario']}: {len(world['regions']) + 1} terrain meshes, relief {np.ptp(height) * 100:.1f} cm")


def main() -> None:
    scenarios = [scenario.load(name) for name in scenario.NAMES]
    names = sorted(scenarios[0][0]["relief"]["classes"])
    tex_dir = HERE / "generated" / "textures"
    frames = build_textures(scenarios[0][0], names, tex_dir)
    for cfg, out in scenarios:
        build_scenario(cfg, out, names, tex_dir, frames)


if __name__ == "__main__":
    main()
