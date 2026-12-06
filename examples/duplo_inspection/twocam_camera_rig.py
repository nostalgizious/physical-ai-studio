# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Optical geometry shared by the mjlab student and the full-frame rig previews."""

from __future__ import annotations

import os
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

if __package__:
    from .twocam_deploy_contract import CAMERA_PROFILE, WRIST_RENDER_WH, WRIST_SIZE
    from .twocam_fixed_calibration import FIXED_CAMERAS, NATIVE_SIZE_WH
    from .twocam_wrist_calibration import WRIST_FOVY_DEG, WRIST_PARENT_BODY, WRIST_POS_M, WRIST_XYAXES
else:
    from twocam_deploy_contract import CAMERA_PROFILE, WRIST_RENDER_WH, WRIST_SIZE
    from twocam_fixed_calibration import FIXED_CAMERAS, NATIVE_SIZE_WH
    from twocam_wrist_calibration import WRIST_FOVY_DEG, WRIST_PARENT_BODY, WRIST_POS_M, WRIST_XYAXES


NATIVE_WH = NATIVE_SIZE_WH
DEPTH_CAMERAS = ("cam_high", "cam_low")
DEPTH_RES = {"cam_high": 128, "cam_low": 96}
GRID = 64
CELL_M = 0.003
HEIGHT_MAX_M = 0.16


def _fmt(values) -> str:
    return " ".join(f"{v:.10g}" for v in values)


def _recorded_appearance(root, world):
    """Effective diffuse room lighting and plastic colours fitted on the Studio wrist feed."""
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    headlight = visual.find("headlight")
    if headlight is None:
        headlight = ET.SubElement(visual, "headlight")
    headlight.attrib.update(ambient="0.50 0.50 0.52", diffuse="0.11 0.11 0.11", specular="0.025 0.025 0.025")
    for name, strength in (("key_light", 0.13), ("fill_light", 0.085)):
        light = world.find(f"light[@name='{name}']")
        if light is not None:
            light.set("diffuse", _fmt((strength,) * 3))
            light.set("specular", "0.025 0.025 0.025")
    table = world.find("geom[@name='table']")
    if table is not None:
        table.set("rgba", "0.851 0.859 0.888 1")
    for plate, rgb in (("yellow", "0.944 0.854 0.611"), ("orange", "0.917 0.478 0.452"),
                       ("green", "0.246 0.686 0.565")):
        floor = "plate_floor" if plate == "yellow" else f"plate_{plate}_floor"
        for geom in world.findall("geom"):
            name = geom.get("name", "")
            if name == floor or name.startswith(f"plate_{plate}_rim_"):
                geom.set("rgba", rgb + " 1")


def _mount_visual(parent):
    """Approximate the photographed white side bracket, taped board and black lens.

    All offsets from the lens are along the optical axes. The housing ends
    behind the optical centre so looking through the simulated lens sees the jaws.
    """
    lens = np.asarray(WRIST_POS_M)
    right, up = np.asarray(WRIST_XYAXES).reshape(2, 3)
    back = np.cross(right, up)
    board = lens + 0.016 * back
    white = "0.91 0.90 0.86 1"
    visual = {"group": "2", "mass": "0", "contype": "0", "conaffinity": "0"}
    # Replace the visual on reconfiguration, including when a generated scene
    # is read again for training. Robot collision geometry is independent.
    for geom in list(parent.findall("geom")):
        if geom.get("name", "").startswith("wrist_cam_visual_"):
            parent.remove(geom)

    def box(name, pos, size, axes, rgba):
        ET.SubElement(parent, "geom", name=f"wrist_cam_visual_{name}", type="box",
                      pos=_fmt(pos), size=_fmt(size), xyaxes=_fmt(axes), rgba=rgba, **visual)

    anchor = np.array([0.001, 0.014, -0.026])
    elbow = np.array([0.003, 0.037, -0.024])
    attachment = board - 0.013 * up + 0.005 * back
    for name, start, end in (("arm", anchor, elbow), ("riser", elbow, attachment)):
        direction = end - start
        length = np.linalg.norm(direction)
        z = direction / length
        y = np.cross(z, (1, 0, 0))
        y /= np.linalg.norm(y)
        box(name, (start + end) / 2, (0.008, 0.003, length / 2), (*np.cross(y, z), *y), white)
    box("shelf", board + 0.004 * back, (0.017, 0.014, 0.002), WRIST_XYAXES, white)
    box("board", board, (0.016, 0.013, 0.0015), WRIST_XYAXES, "0.09 0.09 0.09 1")
    box("tape", board + 0.011 * right + 0.002 * back, (0.003, 0.014, 0.004), WRIST_XYAXES,
        "0.65 0.64 0.60 1")
    ET.SubElement(parent, "geom", name="wrist_cam_visual_lens", type="cylinder",
                  size="0.007 0.007", pos=_fmt(lens + 0.0075 * back), xyaxes=_fmt(WRIST_XYAXES),
                  rgba="0.06 0.06 0.06 1", **visual)


def _crop_to_grid(camera, offset, right, up, fovy, resolution):
    """Render a rectangular piece of the registered sensor onto a square depth buffer.

    Bounds are in the native tangent plane (right, down), clipped to the physical
    image. The optical centre, rotation and axial depths stay in the sensor frame.
    """
    half_grid = GRID * CELL_M / 2
    corners = np.array(list(product((-half_grid, half_grid), (-half_grid, half_grid), (-0.01, HEIGHT_MAX_M))))
    relative = corners - offset
    z = -(relative @ np.cross(right, up))
    half_y = np.tan(np.deg2rad(fovy) / 2)
    half_sensor = half_y * np.array([NATIVE_WH[0] / NATIVE_WH[1], 1.0])
    lower, upper = -half_sensor, half_sensor
    if np.all(z > 0):
        projected = np.column_stack((relative @ right, -(relative @ up))) / z[:, None]
        # One native pixel beyond the grid envelope includes its boundary rays.
        pixel = 2 * half_y / NATIVE_WH[1]
        lower = np.maximum(lower, projected.min(axis=0) - pixel)
        upper = np.minimum(upper, projected.max(axis=0) + pixel)
    if np.any(upper <= lower):
        raise ValueError(f"{camera.get('name')} cannot see the heightmap volume")
    # MuJoCo measures principal displacement from sensor centre. With a unit
    # square sensor this follows Warp's compute_ray for every output pixel.
    focal = 1.0 / (upper - lower)
    principal = (upper + lower) * 0.5 * focal
    camera.attrib.pop("fovy")
    camera.set("sensorsize", "1 1")
    camera.set("resolution", f"{resolution} {resolution}")
    camera.set("focal", _fmt(focal))
    camera.set("principal", _fmt(principal))


def configure_cameras(root: ET.Element, *, depth_crops: bool = False) -> None:
    """Install the measured optics in either a fresh or previously generated rig."""
    world = root.find("worldbody")
    if world is None:
        raise ValueError("Rig has no worldbody")
    _recorded_appearance(root, world)
    floor = world.find("geom[@name='plate_floor']")
    if floor is None:
        raise ValueError("Rig has no yellow plate_floor in world coordinates")
    # Rig references use the TOP of the plate floor as world z=0.
    center = np.r_[np.fromstring(floor.attrib["pos"], sep=" ")[:2], 0.0]
    cameras = {node.get("name"): node for node in world.iter("camera")}
    for name in DEPTH_CAMERAS:
        if name not in cameras:
            cameras[name] = ET.SubElement(world, "camera", name=name)
    wrist = cameras["wrist_rgb"]
    parent = world.find(f".//body[@name='{WRIST_PARENT_BODY}']")
    if parent is None:
        raise ValueError(f"Missing wrist camera body {WRIST_PARENT_BODY}")
    old_parent = next(node for node in world.iter() if wrist in node)
    if old_parent is not parent:
        old_parent.remove(wrist)
        parent.append(wrist)
    _mount_visual(parent)

    for name in (*DEPTH_CAMERAS, "wrist_rgb"):
        camera = cameras[name]
        # A derived depth XML can also be used to render native colour views.
        for key in ("quat", "xyaxes", "zaxis", "euler", "axisangle", "mode", "target",
                    "sensorsize", "focal", "focalpixel", "principal", "principalpixel"):
            camera.attrib.pop(key, None)
        if name == "wrist_rgb":
            pos, axes, fovy = WRIST_POS_M, WRIST_XYAXES, WRIST_FOVY_DEG
        else:
            offset, right, up, fovy = FIXED_CAMERAS[name]
            pos, axes = center + offset, (*right, *up)
        camera.set("pos", _fmt(pos))
        camera.set("xyaxes", _fmt(axes))
        camera.set("fovy", f"{fovy:.9g}")
        camera.set("resolution", _fmt(NATIVE_WH))
        if depth_crops and name in DEPTH_CAMERAS:
            _crop_to_grid(camera, np.asarray(offset), np.asarray(right), np.asarray(up), fovy, DEPTH_RES[name])


def _prepare_brick_materials(root: ET.Element) -> None:
    """Keep the small printed patches in the render BVH so each world can choose its inventory."""
    asset = root.find("asset")
    if asset is None or asset.find("material[@name='duplo_plastic_0']") is None:
        return
    if asset.find("material[@name='duplo_checker_ink']") is None:
        ET.SubElement(asset, "material", name="duplo_checker_ink", rgba="0.025 0.025 0.025 1")
    for slot in range(6):
        suffix = f"_{slot}" if slot else ""
        body = root.find(f".//body[@name='duplo_brick{suffix}']")
        if body is None:
            continue
        for patch in body.findall("geom"):
            if patch.get("name", "").startswith("checker_"):
                # Keep opaque geometry in all worlds. Unprinted patches match their brick material.
                material = patch.get("material")
                if material is None:
                    printed = float(patch.attrib["rgba"].split()[-1]) > 0
                    material = "duplo_checker_ink" if printed else f"duplo_plastic_{slot}"
                patch.set("material", material)
                patch.set("rgba", "1 1 1 1")


def _scene_xml(source: Path, *, depth_crops: bool, variable_brick_materials: bool = False) -> bytes:
    root = ET.parse(source).getroot()
    configure_cameras(root, depth_crops=depth_crops)
    if variable_brick_materials:
        _prepare_brick_materials(root)
    # Keep paths lexical for mounted or symlinked artifact directories on Modal.
    base = os.path.abspath(source.parent)
    for node in root.iter():
        file = node.get("file")
        if file and not os.path.isabs(file):
            node.set("file", os.path.normpath(os.path.join(base, file)))
    return ET.tostring(root, encoding="utf-8")


def native_camera_model(source: Path) -> mujoco.MjModel:
    """Full 16:9 colour cameras for inspection or comparison with Studio video."""
    return mujoco.MjModel.from_xml_string(_scene_xml(source, depth_crops=False).decode())


def write_vision_scene(source: Path, output: Path, *, native_fixed_rgb: bool = False) -> Path:
    """Install calibrated student cameras without exposing partial XML to concurrent readers."""
    data = _scene_xml(source, depth_crops=not native_fixed_rgb, variable_brick_materials=native_fixed_rgb)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        tmp.write(data)
    try:
        os.replace(tmp.name, output)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return output
