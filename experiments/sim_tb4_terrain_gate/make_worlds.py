"""Generate Ignition Gazebo (Fortress) SDF worlds for the TB4 terrain-gate experiment.

Layout (see DESIGN.md section 3): a ``ground`` x ``ground`` m floor tiled with outer
``asphalt`` textures and a ``square`` x ``square`` m patch at the origin tiled with
the terrain under test. Ground is drawn as ``tile`` m textured planes over one flat
collision plane, each tile picking a random texture variant (seeded) to limit visible
repetition. One world is written per (terrain, lighting) pair.

Standard library only; run with any Python after ``make_textures.py``:
    python experiments/sim_tb4_terrain_gate/make_worlds.py
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
GENERATED = HERE / "generated"

TERRAINS = ("grass", "gravel", "mulch", "hard_surface", "concrete_val")
OUTER = "asphalt"

# Lighting levels (DESIGN.md 3.3): sun diffuse, ambient, sun elevation in degrees.
LIGHTS = {
    "L1": {"name": "dim", "diffuse": 0.25, "ambient": 0.10, "elevation_deg": 60},
    "L2": {"name": "overcast", "diffuse": 0.55, "ambient": 0.30, "elevation_deg": 60},
    "L3": {"name": "nominal", "diffuse": 0.90, "ambient": 0.40, "elevation_deg": 60},
    "L4": {"name": "bright", "diffuse": 1.50, "ambient": 0.70, "elevation_deg": 80},
    "L5": {"name": "low_sun", "diffuse": 0.90, "ambient": 0.30, "elevation_deg": 20},
}

HEADER = """<?xml version="1.0"?>
<sdf version="1.8">
  <world name="{world}">
    <physics name="3ms" type="ignored">
      <max_step_size>0.003</max_step_size>
      <real_time_factor>1</real_time_factor>
      <real_time_update_rate>333</real_time_update_rate>
    </physics>
    <plugin name="ignition::gazebo::systems::Physics" filename="ignition-gazebo-physics-system"/>
    <plugin name="ignition::gazebo::systems::UserCommands" filename="ignition-gazebo-user-commands-system"/>
    <plugin name="ignition::gazebo::systems::SceneBroadcaster" filename="ignition-gazebo-scene-broadcaster-system"/>
    <plugin name="ignition::gazebo::systems::Contact" filename="ignition-gazebo-contact-system"/>
    <gravity>0 0 -9.8</gravity>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic"/>
    <scene>
      <ambient>{amb} {amb} {amb} 1</ambient>
      <background>0.7 0.7 0.7 1</background>
      <shadows>1</shadows>
    </scene>
    <light name="sun" type="directional">
      <cast_shadows>1</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>{dif} {dif} {dif} 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
      <attenuation><range>1000</range><constant>0.9</constant><linear>0.01</linear><quadratic>0.001</quadratic></attenuation>
      <direction>{dx:.4f} {dy:.4f} {dz:.4f}</direction>
    </light>
    <model name="ground_collision">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>
        </collision>
      </link>
    </model>
"""

TILE = """    <model name="{name}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} {z:.4f} 0 0 {yaw:.4f}</pose>
      <link name="link">
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>{size} {size}</size></plane></geometry>
          <material>
            <ambient>1 1 1 1</ambient>
            <diffuse>1 1 1 1</diffuse>
            <specular>0.05 0.05 0.05 1</specular>
            <pbr><metal>
              <albedo_map>{texture}</albedo_map>
              <roughness>1.0</roughness>
              <metalness>0.0</metalness>
            </metal></pbr>
          </material>
        </visual>
      </link>
    </model>
"""

FOOTER = """  </world>
</sdf>
"""


def sun_direction(elevation_deg: float, azimuth_deg: float = 30.0) -> tuple[float, float, float]:
    """Unit vector the light travels along (pointing down toward the ground)."""
    el, az = math.radians(elevation_deg), math.radians(azimuth_deg)
    return (-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el))


def tile_centers(extent: float, tile: float) -> list[float]:
    n = round(extent / tile)
    if abs(n * tile - extent) > 1e-6:
        raise ValueError(f"extent {extent} is not a multiple of tile {tile}")
    return [-extent / 2 + tile * (i + 0.5) for i in range(n)]


def build_world(terrain: str, light: str, textures: dict, tex_dir: Path,
                ground: float, square: float, tile: float, seed: int) -> str:
    cfg = LIGHTS[light]
    dx, dy, dz = sun_direction(cfg["elevation_deg"])
    world = f"terrain_gate_{terrain}_{light}"
    parts = [HEADER.format(world=world, amb=cfg["ambient"], dif=cfg["diffuse"], dx=dx, dy=dy, dz=dz)]
    rng = random.Random(f"{seed}-{terrain}")  # same tile layout across lighting levels
    half = square / 2
    for ix, x in enumerate(tile_centers(ground, tile)):
        for iy, y in enumerate(tile_centers(ground, tile)):
            inside = abs(x) < half and abs(y) < half
            name = terrain if inside else OUTER
            texture = tex_dir / rng.choice(textures[name]["files"])
            parts.append(TILE.format(
                name=f"tile_{'sq' if inside else 'out'}_{ix}_{iy}", x=x, y=y,
                z=0.002 if inside else 0.001, yaw=rng.choice([0, 1, 2, 3]) * math.pi / 2,
                size=tile, texture=texture.as_posix()))
    parts.append(FOOTER)
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--textures", type=Path, default=GENERATED / "textures")
    parser.add_argument("--out", type=Path, default=GENERATED / "worlds")
    parser.add_argument("--terrains", nargs="+", default=list(TERRAINS))
    parser.add_argument("--lights", nargs="+", default=list(LIGHTS))
    parser.add_argument("--ground", type=float, default=12.0)
    parser.add_argument("--square", type=float, default=3.0)
    parser.add_argument("--tile", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta = json.loads((args.textures / "textures.json").read_text(encoding="utf-8"))
    tex_dir = args.textures.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    for terrain in args.terrains:
        for light in args.lights:
            sdf = build_world(terrain, light, meta["textures"], tex_dir,
                              args.ground, args.square, args.tile, args.seed)
            (args.out / f"terrain_gate_{terrain}_{light}.sdf").write_text(sdf, encoding="utf-8")
    layout = {"ground": args.ground, "square": args.square, "tile": args.tile, "seed": args.seed,
              "outer": OUTER, "terrains": args.terrains, "lights": {k: LIGHTS[k] for k in args.lights}}
    (args.out / "layout.json").write_text(json.dumps(layout, indent=2), encoding="utf-8")
    print(f"{len(args.terrains) * len(args.lights)} worlds -> {args.out}")


if __name__ == "__main__":
    main()
