# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Prepare the shared, fixed right-camera scene for a full inspection."""

import argparse
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from trajectory import STATION, build_scene

CAMERA_XYZ = np.array([0.34, -0.24, 0.215])


def write_scene(robot_xml: Path, output: Path) -> Path:
    """Use +X forward, -Y to the robot's right, with metres in the base frame."""
    root = ET.fromstring(build_scene(robot_xml, (0.235, 0.0), 0.0))
    world = root.find("worldbody")
    camera = world.find("camera[@name='inspection']")
    direction = STATION - CAMERA_XYZ
    direction /= np.linalg.norm(direction)
    right = np.cross(direction, [0, 0, 1])
    right /= np.linalg.norm(right)
    camera.set("pos", " ".join(map(str, CAMERA_XYZ)))
    camera.set("xyaxes", " ".join(map(str, np.r_[right, np.cross(right, direction)])))
    # This variant contains exactly one optical camera, fixed in the base frame.
    for body in world.iter("body"):
        for other in body.findall("camera"):
            body.remove(other)

    asset = root.find("asset")
    compiler = root.find("compiler")
    meshdir = Path(compiler.attrib.pop("meshdir"))
    for mesh in asset.findall("mesh"):
        mesh.set("file", os.path.relpath(meshdir / mesh.get("file"), output.parent))
    visual_mesh = Path(__file__).resolve().parent / "assets" / "duplo_3437.obj"
    ET.SubElement(asset, "mesh", name="duplo_3437", file=os.path.relpath(visual_mesh, output.parent))
    brick = world.find("body[@name='duplo_brick']")
    brick.find("geom[@name='brick_collision']").set("group", "3")
    # The simple inertial/contact box and the four studs support external grasps
    # and upside-down table contact. Optical rays see the hollow part mesh.
    for index, stud in enumerate(brick.findall("geom[@type='cylinder']")):
        ix, iy = (-1, 1)[index // 2], (-1, 1)[index % 2]
        stud.attrib.update(
            name=f"stud_collision_{index}",
            group="3",
            contype="1",
            conaffinity="1",
            pos=f"{ix * 0.00795} {iy * 0.00795} 0.0118",
            size="0.00477 0.0022",
            condim="6",
            friction="1.8 0.05 0.003",
            solref="0.006 1",
        )
    ET.SubElement(
        brick,
        "geom",
        name="duplo_visual",
        type="mesh",
        mesh="duplo_3437",
        group="2",
        mass="0",
        contype="0",
        conaffinity="0",
        rgba="0.82 0.12 0.07 1",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(output, encoding="unicode")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_scene(args.robot, args.output)
