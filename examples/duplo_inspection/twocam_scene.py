# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Inspection scene from the December 5 layout and December 6 camera recordings.

Derived from ``artifacts/duplo_inspection/sensors/scene_sensors.xml`` (free brick
with LDraw visual mesh and collidable studs, wrist camera, white arm). Added:

* three 180 mm plates with a 22.6 mm flared rim: yellow (start, inspection and
  handoff), orange and green (sorting targets) in a touching triangle in front
* the black backdrop panel on the robot's right, behind the yellow plate as seen
  from the low camera
* ``cam_high`` (tall tripod) and ``cam_low`` (mini tripod) on the robot's left,
  with poses fitted to the recorded plate rims
* the photographed side-mounted camera on the rolling gripper

"Cameras on the right" in the team's notes is the operator's right (seated at the
laptop, facing the arm); in the robot frame that is +Y.

Coordinates are the robot base frame (+X forward, +Y robot left, metres). The
layout was read off overhead photos using the 31.8 mm DUPLO as scale. Plate
positions are approximate to 2 cm. The fixed-camera fit is conditional on
that layout. ``LAYOUT`` supplies the scene and the planner.
"""

from __future__ import annotations

import argparse
import os
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

if __package__:
    from .twocam_camera_rig import configure_cameras
    from .twocam_fixed_calibration import FIXED_CAMERAS
else:
    from twocam_camera_rig import configure_cameras
    from twocam_fixed_calibration import FIXED_CAMERAS

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "artifacts/duplo_inspection/sensors/scene_sensors.xml"
PAN_AXIS = np.array([0.0388, 0.0])  # shoulder-pan axis in the base frame (MJCF)


def _from_pan(dx: float, dy: float) -> np.ndarray:
    return PAN_AXIS + np.array([dx, dy])


LAYOUT = {
    "plates": {  # centre xy, rgba
        "yellow": (_from_pan(0.140, -0.028), "1 0.83 0.05 1"),
        "orange": (_from_pan(0.307, -0.104), "1 0.36 0.06 1"),
        "green": (_from_pan(0.289, 0.075), "0.12 0.66 0.36 1"),
    },
    "plate_radius": 0.090,
    "plate_floor_radius": 0.078,
    # The plate floor is the z=0 reference (as in the team's plate scene and its
    # layout sampler). It collides as the table plane itself: box-on-plane contact
    # is exact in both CPU MuJoCo and mujoco_warp, whereas a thin floor cylinder let
    # bricks sink ~2 mm on the GPU. The ~3 mm real floor thickness is not modelled.
    "plate_floor_thickness": 0.0,
    # Rim top above the plate floor: ~1 mm below an upright DUPLO's stud tops.
    "plate_rim_height": 0.0226,
    "sorted_slots_per_plate": 3,  # static already-sorted bricks on orange and green
    # Bottom edge of the leaning backdrop panel (two table points), its height and lean.
    "backdrop_edge": (_from_pan(0.180, -0.270), _from_pan(0.010, -0.090)),
    "backdrop_height": 0.25,
    "backdrop_lean_deg": 15.0,
    "inspection_height": 0.12,
}
YELLOW_CENTER = LAYOUT["plates"]["yellow"][0]
PLATE_FLOOR_Z = 0.0
LAYOUT["cameras"] = {name: np.r_[YELLOW_CENTER, PLATE_FLOOR_Z] + fit[0] for name, fit in FIXED_CAMERAS.items()}
TABLE_Z = -LAYOUT["plate_floor_thickness"]
INSPECT_POINT = np.r_[YELLOW_CENTER, LAYOUT["inspection_height"]]
D415_COLOR_FOVY_DEG = 42.0
WHITE = "0.93 0.93 0.91 1"
BRICK_HALF_Z = 0.0096


def camera_axes(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    """MuJoCo ``xyaxes`` for a camera looking at ``target`` with world +Z up."""
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    return np.r_[right, np.cross(right, forward)]


def _quat(matrix: np.ndarray) -> np.ndarray:
    """wxyz quaternion of a rotation matrix (columns = body axes in world)."""
    m = matrix
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return np.array([w, x, y, z])


def _fmt(values) -> str:
    return " ".join(f"{v:.6f}" for v in values)


def _add_plate(world: ET.Element, name: str, center: np.ndarray, rgba: str, segments: int = 24) -> None:
    """Visual floor disc plus a flared rim of tilted boxes (convex pieces: no hull fill).

    World geoms, not a body: the plate teacher treats every non-world, non-brick
    body as robot. Support comes from the table plane at the floor height.
    """
    rim_h = LAYOUT["plate_rim_height"]
    origin = np.r_[center, TABLE_Z]
    r_in, r_out = LAYOUT["plate_floor_radius"], LAYOUT["plate_radius"]
    common = {"rgba": rgba, "friction": "1.0 0.02 0.002", "condim": "4"}
    # The yellow floor is the teacher's support surface: PlatePhysics looks it up
    # by the exact name "plate_floor" (rims by "rim" in the name).
    floor_name = "plate_floor" if name == "yellow" else f"plate_{name}_floor"
    ET.SubElement(world, "geom", name=floor_name, type="cylinder", size=f"{r_out - 0.004:.4f} 0.0005",
                  pos=_fmt(origin + [0, 0, -0.0004]), rgba=rgba, contype="0", conaffinity="0")
    flare = np.arctan2(r_out - r_in, rim_h)
    slant = np.hypot(r_out - r_in, rim_h)
    half_tangent = np.pi * (r_in + r_out) / 2 / segments * 1.08
    for k in range(segments):
        theta = 2 * np.pi * k / segments
        radial = np.array([np.cos(theta), np.sin(theta), 0.0])
        tangent = np.array([-np.sin(theta), np.cos(theta), 0.0])
        up = np.cos(flare) * np.array([0, 0, 1.0]) + np.sin(flare) * radial
        normal = np.cross(tangent, up)
        rotation = np.column_stack([normal, tangent, up])
        mid = (r_in + r_out) / 2 * radial + np.array([0, 0, rim_h / 2])
        ET.SubElement(world, "geom", name=f"plate_{name}_rim_{k:02d}", type="box",
                      size=f"0.0015 {half_tangent:.4f} {slant / 2:.4f}", pos=_fmt(origin + mid),
                      quat=_fmt(_quat(rotation)), **common)


def _add_backdrop(world: ET.Element) -> None:
    a, b = (np.r_[p, TABLE_Z] for p in LAYOUT["backdrop_edge"])
    along = (b - a) / np.linalg.norm(b - a)
    toward = np.r_[INSPECT_POINT[:2], 0.0] - (a + b) / 2
    normal = np.cross([0, 0, 1.0], along)
    normal *= np.sign(normal @ toward)  # faces the plates
    lean = np.radians(LAYOUT["backdrop_lean_deg"])
    up = np.cos(lean) * np.array([0, 0, 1.0]) - np.sin(lean) * normal
    thickness_axis = np.cross(up, along)
    rotation = np.column_stack([along, thickness_axis, up])
    height = LAYOUT["backdrop_height"]
    center = (a + b) / 2 + up * height / 2 - normal * 0.004
    ET.SubElement(world, "geom", name="backdrop", type="box",
                  size=f"{np.linalg.norm(b - a) / 2:.4f} 0.004 {height / 2:.4f}",
                  pos=_fmt(center), quat=_fmt(_quat(rotation)), rgba="0.035 0.035 0.04 1")


def write_scene(output: Path, source: Path = SOURCE) -> Path:
    """Write the rig scene next to the existing artifacts (relative assets)."""
    root = ET.parse(source).getroot()
    root.set("model", "so101_duplo_twocam_rig")
    asset, visual, world = root.find("asset"), root.find("visual"), root.find("worldbody")
    if asset is None or visual is None or world is None:
        raise ValueError(f"{source} lacks asset, visual or worldbody")
    # Meshes are referenced relative to the source directory; rebase them.
    for mesh in asset.findall("mesh"):
        absolute = (source.parent / mesh.get("file", "")).resolve()
        mesh.set("file", os.path.relpath(absolute, output.parent.resolve()))
    for material in asset.findall("material"):
        if material.get("rgba", "").startswith("1 0.82 0.12"):
            material.set("rgba", WHITE)
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", "1920")
    glob.set("offheight", "1080")
    for geom in world.findall("geom[@name='table']"):
        geom.set("rgba", "0.88 0.88 0.86 1")  # white desk
        geom.set("pos", f"0 0 {TABLE_Z}")
    for name in ("inspection", "depth_aux"):
        for camera in world.findall(f"camera[@name='{name}']"):
            world.remove(camera)
    brick = world.find("body[@name='duplo_brick']")
    if brick is None:
        raise ValueError("scene has no duplo_brick body")
    brick.set("pos", _fmt([*YELLOW_CENTER, PLATE_FLOOR_Z + BRICK_HALF_Z]))
    for name, (center, rgba) in LAYOUT["plates"].items():
        _add_plate(world, name, center, rgba)
    _add_backdrop(world)
    _add_sorted_slots(world, brick)
    configure_cameras(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(output, encoding="unicode")
    return output


SORTED_PLATES = ("orange", "green")
HIDDEN_Z = -0.30  # unused sorted slots wait under the table (static: no contacts)


def _add_sorted_slots(world: ET.Element, brick: ET.Element) -> None:
    """Static already-sorted bricks (world geoms, so no DOFs and no teacher body).

    Each slot is a solid box plus the DUPLO mesh. All start hidden under the table;
    ``place_sorted_bricks`` shows 0-3 per plate for a clip.
    """
    collision = brick.find("geom[@name='brick_collision']")
    visual = brick.find("geom[@name='duplo_visual']")
    for plate in SORTED_PLATES:
        for k in range(LAYOUT["sorted_slots_per_plate"]):
            for source, suffix in ((collision, ""), (visual, "_visual")):
                geom = ET.SubElement(world, "geom", dict(source.attrib))
                geom.set("name", f"sorted_{plate}_{k}{suffix}")
                geom.set("pos", f"0 0 {HIDDEN_Z}")
                geom.attrib.pop("mass", None)
                if not suffix:
                    geom.set("group", "0")


def place_sorted_bricks(model, rng: np.random.Generator) -> np.ndarray:
    """Show 0-3 random upright sorted bricks per sorting plate (world geoms).

    Returns:
        ``[plates*slots, 7]`` xyz/wxyz poses; hidden slots are NaN.
    """
    import mujoco

    poses = np.full((len(SORTED_PLATES) * LAYOUT["sorted_slots_per_plate"], 7), np.nan)
    reach = LAYOUT["plate_floor_radius"] - 0.026
    for p, plate in enumerate(SORTED_PLATES):
        center = LAYOUT["plates"][plate][0]
        count, placed = int(rng.integers(0, LAYOUT["sorted_slots_per_plate"] + 1)), []
        for _ in range(200):
            if len(placed) == count:
                break
            r, a = reach * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
            xy = center + r * np.array([np.cos(a), np.sin(a)])
            if all(np.linalg.norm(xy - other) > 0.046 for other in placed):
                placed.append(xy)
        for k in range(LAYOUT["sorted_slots_per_plate"]):
            index = p * LAYOUT["sorted_slots_per_plate"] + k
            pos, quat = np.array([0, 0, HIDDEN_Z]), np.array([1.0, 0, 0, 0])
            if k < len(placed):
                yaw = rng.uniform(-np.pi, np.pi)
                pos, quat = np.r_[placed[k], PLATE_FLOOR_Z + BRICK_HALF_Z + 1e-4], np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
                poses[index] = np.r_[pos, quat]
            for suffix in ("", "_visual"):
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"sorted_{plate}_{k}{suffix}")
                model.geom_pos[gid], model.geom_quat[gid] = pos, quat
    return poses


def write_plate_scene(output: Path, source: Path = SOURCE) -> Path:
    """Six free DUPLOs for the team's plate teacher (``PlatePhysics``: nq=48).

    Body names, materials and checker prints follow ``plate_scene.write_scene``
    so ``set_appearance`` and the teacher's lookups work unchanged; poses are an
    initial layout only (the teacher samples a new one at every reset).
    """
    from itertools import product

    import twocam_rig_plate

    team = twocam_rig_plate.patched_plate_scene()
    temporary = output.with_name(f".{output.stem}_single.xml")
    write_scene(temporary, source)
    root = ET.parse(temporary).getroot()
    temporary.unlink()
    world, asset = root.find("worldbody"), root.find("asset")
    brick = world.find("body[@name='duplo_brick']")
    template = deepcopy(brick)
    initial = team.sample_layout(np.r_[YELLOW_CENTER, PLATE_FLOOR_Z + BRICK_HALF_Z, 1, 0, 0, 0], 17)
    for index in range(6):
        material = f"duplo_plastic_{index}"
        ET.SubElement(asset, "material", name=material, rgba=_fmt(team.PALETTE[initial.colors[index]]),
                      specular="0.85", shininess="0.42")
        body = brick if index == 0 else deepcopy(template)
        suffix = "" if index == 0 else f"_{index}"
        if index:
            for element in body.iter():
                if "name" in element.attrib:
                    element.set("name", element.get("name") + suffix)
            world.append(body)
        body.attrib.pop("euler", None)
        body.set("pos", _fmt(initial.poses[index, :3]))
        body.set("quat", _fmt(initial.poses[index, 3:]))
        for geom in body.findall("geom"):
            geom.set("rgba", _fmt(team.PALETTE[initial.colors[index]]))
            geom.set("material", material)
        for row, col in product(range(4), repeat=2):
            if (row + col) % 2:
                continue
            ET.SubElement(body, "geom", name=f"checker_{(row * 4 + col) // 2}{suffix}", type="box",
                          size="0.0021 0.000025 0.0018",
                          pos=_fmt((-0.0063 + col * 0.0042, -0.01596, -0.0054 + row * 0.0036)), mass="0",
                          contype="0", conaffinity="0", group="2",
                          rgba=f"0.025 0.025 0.025 {int(initial.colors[index] == 'white_checker')}")
    root.set("model", "so101_six_duplo_twocam_rig")
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(output, encoding="unicode")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/duplo_inspection/twocam/scene.xml")
    parser.add_argument("--plate-output", type=Path, default=ROOT / "artifacts/duplo_inspection/twocam/plate_scene.xml")
    args = parser.parse_args()
    print(write_scene(args.output))
    print(write_plate_scene(args.plate_output))
