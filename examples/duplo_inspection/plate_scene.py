# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Six free Duplos in a 150 mm orange inspection plate.

The plate's flat upper surface stays at the old table reference, z=0. Its
assumed thickness is 2 mm, the surrounding tabletop is at z=-2 mm, and its
6 mm wide flared lip rises to 6 mm. The outer diameter is exactly 150 mm.
The solid contact approximation is one body box and four studs per Duplo;
the optical mesh retains the familiar part detail. Sixteen convex lip wedges
avoid the convex-hull fill that a single concave collision mesh would create.

Slot zero remains ``duplo_brick`` at qpos[6:13]/qvel[6:12]. Other bodies are
``duplo_brick_1`` through ``duplo_brick_5``. Appearance is an inventory
permutation, never a target-only render cue. ``cue_xy`` is simulation metadata
and must not enter a deployable student's observation or target association.
"""

# ruff: file-ignore[implicit-namespace-package, magic-value-comparison, too-many-locals, import-outside-top-level, suspicious-xml-etree-import, suspicious-xml-element-tree-usage]

from __future__ import annotations

import argparse
import copy
import json
import time
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import mujoco

PLATE_CENTER = np.array([0.235, 0.0])
PLATE_RADIUS = 0.075
FLAT_RADIUS = 0.069
FLOOR_Z = 0.0
TABLE_Z = -0.002
LIP_HEIGHT = 0.006
BODY_NAMES = ("duplo_brick", *(f"duplo_brick_{index}" for index in range(1, 6)))
INVENTORY = ("red", "red", "red", "yellow", "baby_blue", "white_checker")
PALETTE = {
    "red": (0.82, 0.10, 0.07, 1.0),
    "yellow": (1.0, 0.78, 0.04, 1.0),
    "baby_blue": (0.30, 0.68, 0.92, 1.0),
    "white_checker": (0.94, 0.94, 0.91, 1.0),
}
LOCAL_CORNERS = np.array(list(product((-0.0159, 0.0159), (-0.0159, 0.0159), (-0.0096, 0.014))))
FOOTPRINT_MARGIN = 0.0007
SAFE_RADIUS = FLAT_RADIUS * np.cos(np.pi / 16) - FOOTPRINT_MARGIN
BLOCKER_GAP = 0.008
MAX_LAYOUT_POOL_SIZE = 4096


@dataclass(frozen=True)
class Layout:
    """A reset-only layout; pose zero exactly preserves the supplied target.

    Attributes:
        poses: Six position/quaternion (wxyz) rows in semantic body order.
        colors: Canonical appearance labels, always the exact six-item inventory.
        cue_xy: Noisy simulation-only XY estimate; never an observation feature.
        seed: Seed used for this layout.
        target_slot: Physical inventory index assigned to semantic target zero.
        blocker_count: Number of floor distractors within 8 mm of target footprint.
    """

    poses: np.ndarray
    colors: tuple[str, ...]
    cue_xy: np.ndarray
    seed: int
    target_slot: int
    blocker_count: int


def _rotation(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quat, dtype=float) / np.linalg.norm(quat)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _hull(points: np.ndarray) -> np.ndarray:
    points = sorted(set(map(tuple, points)))

    def cross(o: tuple, a: tuple, b: tuple) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 1e-12:
            lower.pop()
        lower.append(point)
    for point in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 1e-12:
            upper.pop()
        upper.append(point)
    return np.array(lower[:-1] + upper[:-1])


def footprint(pose: np.ndarray) -> np.ndarray:
    """Return a conservative convex XY footprint including all four studs."""
    return _hull((LOCAL_CORNERS @ _rotation(pose[3:]).T + pose[:3])[:, :2])


def footprint_gap(first: np.ndarray, second: np.ndarray) -> float:
    """Return footprint separation in metres, or zero for an overlap."""
    separated = False
    for polygon in (first, second):
        edges = np.roll(polygon, -1, axis=0) - polygon
        axes = np.column_stack((-edges[:, 1], edges[:, 0]))
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        projections = first @ axes.T, second @ axes.T
        if np.any((projections[0].max(0) < projections[1].min(0)) | (projections[1].max(0) < projections[0].min(0))):
            separated = True
            break
    if not separated:
        return 0.0
    best = np.inf
    for points, polygon in ((first, second), (second, first)):
        starts = polygon
        edges = np.roll(polygon, -1, axis=0) - starts
        offsets = points[:, None, :] - starts[None, :, :]
        fractions = np.clip((offsets * edges).sum(-1) / (edges * edges).sum(-1), 0, 1)
        distances = np.linalg.norm(offsets - fractions[..., None] * edges, axis=-1)
        best = min(best, distances.min())
    return float(best)


def _side_pose(angle: float, radius: float, center: np.ndarray, *, upright: bool = False) -> np.ndarray:
    # Side-lying local Z points radially, giving a short radial footprint.
    yaw = angle + np.pi / 2
    roll = 0.0 if upright else np.pi / 2
    cy, sy, cr, sr = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(roll / 2), np.sin(roll / 2)
    quat = np.array([cy * cr, cy * sr, sy * sr, sy * cr])
    rotated = LOCAL_CORNERS @ _rotation(quat).T
    z = -rotated[:, 2].min() + 0.00005
    return np.r_[center + radius * np.array([np.cos(angle), np.sin(angle)]), z, quat]


def _sample_poses(  # ruff: ignore[too-many-statements, complex-structure, too-many-branches] -- coupled geometric constraints
    target: np.ndarray,
    rng: np.random.Generator,
    desired: int,
) -> np.ndarray:
    target_polygon = footprint(target)
    airborne = target[2] > 0.035
    offset = target[:2] - PLATE_CENTER
    target_distance = np.linalg.norm(offset)
    if airborne or target_distance > 0.012:
        desired = 0
    # Equal angular sectors prevent expensive broad rejection in dense packs;
    # continuous angle/radius jitter creates a fresh arrangement every rollout.
    for attempt in range(48):
        relaxed = target_distance > 0.004 or attempt >= 16
        poses = [target.copy()]
        polygons = [target_polygon]
        phase = rng.uniform(-np.pi, np.pi)
        span = 2 * np.pi
        if airborne and 0.001 < target_distance < 0.101:
            radius = 0.0504
            cosine = (radius**2 + target_distance**2 - 0.05**2) / (2 * radius * target_distance)
            if cosine < 1:
                phase = np.arctan2(offset[1], offset[0]) + np.pi
                span = 2 * (np.pi - np.arccos(np.clip(cosine, -1, 1))) - 0.12
        order = rng.permutation(5)
        accepted = True
        for index in range(5):
            close = index < desired and not airborne
            found = False
            for _ in range(48):
                sector = 2 * np.pi * order[index] / 5 if span == 2 * np.pi else span * (order[index] / 4 - 0.5)
                angle = phase + sector + rng.uniform(-0.09, 0.09)
                if relaxed and not airborne:
                    angle = rng.uniform(-np.pi, np.pi)
                upright = not airborne and rng.random() < (0.30 if close else 0.10)
                radius = rng.uniform(0.031, 0.052) if close else rng.uniform(0.047, 0.054)
                if relaxed and not airborne:
                    radius = np.sqrt(rng.uniform(0.0002, 0.054**2))
                if airborne:
                    radius = rng.uniform(0.0501, 0.0507)
                pose = _side_pose(angle, radius, PLATE_CENTER, upright=upright)
                if not airborne and rng.random() < 0.12 and upright:
                    # Upside-down resting on the studs remains a contact-valid pose.
                    pose[3:] = [0, np.cos(angle / 2), np.sin(angle / 2), 0]
                    pose[2] = 0.01405
                polygon = footprint(pose)
                if np.linalg.norm(polygon - PLATE_CENTER, axis=1).max() > SAFE_RADIUS:
                    continue
                if airborne and np.linalg.norm(pose[:2] - target[:2]) < 0.05:
                    continue
                gap = footprint_gap(target_polygon, polygon)
                wrong_density = (close and not FOOTPRINT_MARGIN <= gap < BLOCKER_GAP) or (
                    not close and gap < BLOCKER_GAP + FOOTPRINT_MARGIN
                )
                if not airborne and not relaxed and wrong_density:
                    continue
                if any(footprint_gap(other, polygon) < FOOTPRINT_MARGIN for other in polygons[1:]):
                    continue
                if gap < FOOTPRINT_MARGIN:
                    continue
                poses.append(pose)
                polygons.append(polygon)
                found = True
                break
            if not found:
                accepted = False
                break
        if accepted:
            return np.array(poses)
    msg = f"Could not fit five plate distractors with a separated target footprint {target.tolist()}"
    raise ValueError(msg)


def _layout_target(target_qpos7: np.ndarray) -> np.ndarray:
    target = np.asarray(target_qpos7, dtype=float)
    if target.shape != (7,) or not np.isfinite(target).all() or np.linalg.norm(target[3:]) < 1e-8:
        msg = "target_qpos7 must be one finite xyz/wxyz pose with a nonzero quaternion"
        raise ValueError(msg)
    return target


def _appearance_rng(seed: int, target_slot: int | None) -> tuple[np.random.Generator, tuple[str, ...], int]:
    rng = np.random.default_rng(seed)
    target_slot = int(rng.integers(6)) if target_slot is None else int(target_slot)
    if not 0 <= target_slot < 6:
        msg = "target_slot must index the six-item physical inventory"
        raise ValueError(msg)
    identities = [target_slot, *rng.permutation([index for index in range(6) if index != target_slot])]
    return rng, tuple(INVENTORY[index] for index in identities), target_slot


def sample_layout(
    target_qpos7: np.ndarray,
    seed: int,
    *,
    target_slot: int | None = None,
) -> Layout:
    """Sample six separated floor footprints while preserving target state.

    ``target_slot`` selects one index of INVENTORY to assign to body zero.
    Remaining appearances are shuffled. Seeds cycle through zero to five close
    blockers at the nominal central start; off-centre starts relax that count to
    fit the unchanged reference. All six bodies always remain independently dynamic.
    Airborne resets place all five distractor origins at least 50 mm from the
    held target XY. Such late-reference resets need the teacher's additional
    robot-versus-obstacle contact check; this sampler sees no robot state.
    Invalid target poses, inventory indices or infeasible packing raise ValueError.

    Returns:
        Deterministic layout with the supplied target and a shuffled inventory.

    """
    target = _layout_target(target_qpos7)
    rng, colors, target_slot = _appearance_rng(seed, target_slot)
    poses = _sample_poses(target, rng, seed % 6)
    target_polygon = footprint(poses[0])
    blockers = sum(footprint_gap(target_polygon, footprint(pose)) < BLOCKER_GAP for pose in poses[1:])
    return Layout(poses, colors, target[:2] + rng.normal(0, 0.003, 2), int(seed), target_slot, blockers)


def _pooled_footprint_gaps(target: np.ndarray, polygons: np.ndarray) -> np.ndarray:
    """Compute exact convex polygon gaps for a batch of cached rectangles.

    Returns:
        Separation in metres (zero for overlaps), with the input batch shape.
    """
    shape = polygons.shape[:-2]
    polygons = polygons.reshape(-1, 4, 2)
    target_edges = np.roll(target, -1, axis=0) - target
    edges = np.roll(polygons, -1, axis=1) - polygons
    target_axes = np.column_stack((-target_edges[:, 1], target_edges[:, 0]))
    axes = np.stack((-edges[..., 1], edges[..., 0]), axis=-1)
    target_on_target = target @ target_axes.T
    polygons_on_target = polygons @ target_axes.T
    separated = (
        (polygons_on_target.max(1) < target_on_target.min(0)) | (target_on_target.max(0) < polygons_on_target.min(1))
    ).any(-1)
    target_on_polygons = np.einsum("ij,nkj->nik", target, axes)
    polygons_on_polygons = np.einsum("nij,nkj->nik", polygons, axes)
    separated |= (
        (polygons_on_polygons.max(1) < target_on_polygons.min(1))
        | (target_on_polygons.max(1) < polygons_on_polygons.min(1))
    ).any(-1)
    offsets = target[None, :, None, :] - polygons[:, None, :, :]
    fractions = np.clip((offsets * edges[:, None]).sum(-1) / (edges * edges).sum(-1)[:, None], 0, 1)
    first = np.linalg.norm(offsets - fractions[..., None] * edges[:, None], axis=-1).min(axis=(1, 2))
    offsets = polygons[:, :, None, :] - target[None, None, :, :]
    fractions = np.clip((offsets * target_edges).sum(-1) / (target_edges * target_edges).sum(-1), 0, 1)
    second = np.linalg.norm(offsets - fractions[..., None] * target_edges, axis=-1).min(axis=(1, 2))
    return np.where(separated, np.minimum(first, second), 0).reshape(shape)


class LayoutPool:
    """Reuse bounded, training-only arrangements around the exact target pose.

    The pool fills lazily, requesting a fresh arrangement every 16 calls until
    full, and whenever no cached arrangement fits. Only accepted live layouts
    enter the pool. Cached distractors already satisfy floor, rim and mutual
    clearance constraints; target clearance and central blocker density are
    checked again against each continuous target, without pose quantization.
    Held resets use their own ring arrangements and retain the 50 mm clearance.

    Appearance always comes from the requested seed, so survival-bank snapshots
    can reconstruct it without saving this process-local pool. Geometry is not
    a pure function of that seed during training; evaluation must use the direct
    sampler. An optional acceptance callback checks the real arm for every
    candidate. Rejected reuse falls back to a fresh same-seed layout immediately.
    """

    def __init__(self, capacity: int = MAX_LAYOUT_POOL_SIZE) -> None:
        """Allocate bounded CPU storage without sampling any arrangements.

        Raises:
            ValueError: Capacity is outside the bounded positive range.
        """
        if not 1 <= capacity <= MAX_LAYOUT_POOL_SIZE:
            msg = f"layout pool capacity must be between 1 and {MAX_LAYOUT_POOL_SIZE}"
            raise ValueError(msg)
        self.capacity = capacity
        self.size = self.hits = self.misses = self.requests = 0
        self._poses = np.empty((capacity, 5, 7))
        self._polygons = np.empty((capacity, 5, 4, 2))
        self._airborne = np.empty(capacity, dtype=bool)
        self._blockers = np.empty(capacity, dtype=int)

    def _reuse(self, target: np.ndarray, rng: np.random.Generator, desired: int) -> tuple[np.ndarray, int] | None:
        if not self.size or (self.size < self.capacity and self.requests % 16 == 0):
            return None
        airborne = target[2] > 0.035
        central = not airborne and np.linalg.norm(target[:2] - PLATE_CENTER) <= 0.004
        mask = self._airborne[: self.size] == airborne
        if central:
            mask &= self._blockers[: self.size] == desired
        indices = np.flatnonzero(mask)
        if not len(indices):
            return None
        indices = rng.choice(indices, size=min(len(indices), 32), replace=False)
        gaps = _pooled_footprint_gaps(footprint(target), self._polygons[indices])
        valid = (gaps >= FOOTPRINT_MARGIN).all(-1)
        blockers = (gaps < BLOCKER_GAP).sum(-1)
        if central:
            valid &= (blockers == desired) & ((gaps < BLOCKER_GAP) | (gaps >= BLOCKER_GAP + FOOTPRINT_MARGIN)).all(-1)
        if airborne:
            valid &= (np.linalg.norm(self._poses[indices, :, :2] - target[:2], axis=-1) >= 0.05).all(-1)
        compatible = np.flatnonzero(valid)
        if not len(compatible):
            return None
        chosen = compatible[0]
        return np.vstack((target, self._poses[indices[chosen]])), int(blockers[chosen])

    def sample(
        self,
        target_qpos7: np.ndarray,
        seed: int,
        *,
        target_slot: int | None = None,
        accept: Callable[[Layout], bool] | None = None,
    ) -> Layout:
        """Return a compatible cached or live layout, checked by ``accept``.

        Raises:
            ValueError: Inputs are invalid, packing fails, or the live layout is
                rejected. Callers can retry their existing deterministic seeds.
        """
        target = _layout_target(target_qpos7)
        rng, colors, slot = _appearance_rng(seed, target_slot)
        self.requests += 1
        reused = self._reuse(target, rng, seed % 6)
        if reused is not None:
            poses, blockers = reused
            candidate = Layout(poses, colors, target[:2] + rng.normal(0, 0.003, 2), int(seed), slot, blockers)
            if accept is None or accept(candidate):
                self.hits += 1
                return candidate
        self.misses += 1
        candidate = sample_layout(target, seed, target_slot=target_slot)
        if accept is not None and not accept(candidate):
            msg = "Live layout rejected by the physical reset acceptance check"
            raise ValueError(msg)
        if self.size < self.capacity:
            polygons = np.array([footprint(pose) for pose in candidate.poses[1:]])
            # Side, upright and inverted sampler poses all have four hull corners.
            if polygons.shape == (5, 4, 2):
                self._poses[self.size] = candidate.poses[1:]
                self._polygons[self.size] = polygons
                self._airborne[self.size] = target[2] > 0.035
                self._blockers[self.size] = candidate.blocker_count
                self.size += 1
        return candidate


def set_appearance(model: mujoco.MjModel, colors: Sequence[str]) -> None:
    """Set every moving body's visible color and its single lateral print.

    White bodies carry eight black squares printed on only local -Y. All
    printed patches exist on all bodies, so target or body IDs carry no optical
    mark. Transparent patches have no collision, mass, or segmentation cue in
    RGB/depth camera inputs.

    Raises:
        ValueError: The colors do not match the six-item inventory.
    """
    if Counter(colors) != Counter(INVENTORY):
        msg = f"colors must contain exactly {INVENTORY}"
        raise ValueError(msg)
    for index, color in enumerate(colors):
        model.mat_rgba[model.material(f"duplo_plastic_{index}").id] = PALETTE[color]
        prefix = "" if index == 0 else f"_{index}"
        for name in (
            f"duplo_visual{prefix}",
            f"brick_collision{prefix}",
            *(f"stud_collision_{stud}{prefix}" for stud in range(4)),
        ):
            model.geom_rgba[model.geom(name).id] = PALETTE[color]
        for square in range(8):
            model.geom_rgba[model.geom(f"checker_{square}{prefix}").id] = (
                0.025,
                0.025,
                0.025,
                float(color == "white_checker"),
            )


def _numbers(values: np.ndarray | tuple) -> str:
    return " ".join(f"{value:.9g}" for value in values)


def _add_plate(root: ET.Element) -> None:
    asset, world = root.find("asset"), root.find("worldbody")
    ET.SubElement(asset, "material", name="plate_orange", rgba="1 0.285 0.025 1", specular="1", shininess="0.65")
    world.find("geom[@name='table']").set("pos", f"0 0 {TABLE_Z}")
    ET.SubElement(
        world,
        "geom",
        name="plate_floor",
        type="cylinder",
        size=f"{PLATE_RADIUS} 0.001",
        pos="0.235 0 -0.001",
        material="plate_orange",
        friction="1.2 0.02 0.002",
        condim="3",
    )
    # Each wedge is convex and shares the floor's body, excluding static/static
    # pairs. Sixteen wedges are sufficient for a smooth 150 mm rim at camera scale.
    for index in range(16):
        angles = np.array([index, index + 1]) * 2 * np.pi / 16
        vertices = []
        for angle in angles:
            for radius, z in (
                (FLAT_RADIUS, TABLE_Z),
                (PLATE_RADIUS, TABLE_Z),
                (PLATE_RADIUS, LIP_HEIGHT),
                (FLAT_RADIUS, 0.0),
            ):
                vertices.append([radius * np.cos(angle), radius * np.sin(angle), z])
        name = f"plate_lip_{index}"
        ET.SubElement(asset, "mesh", name=name, vertex=_numbers(np.array(vertices).ravel()))
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="mesh",
            mesh=name,
            pos="0.235 0 0",
            material="plate_orange",
            friction="1.2 0.02 0.002",
            condim="3",
        )


def write_scene(robot_xml: Path, output: Path) -> Path:
    """Build the plate scene with original fixed and gripper optical cameras.

    The fixed inspection camera is unchanged; the same two depth cameras and
    wrist camera used by inspection_sensors are added by its camera-only writer.
    The final file has nq=48/nv=42 and no equality constraint or welded brick.

    Returns:
        Absolute path of the complete scene.
    """
    from inspection_sensors import write_sensor_scene
    from multiview_scene import write_scene as write_single_scene

    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}_single.xml")
    write_single_scene(Path(robot_xml), temporary)
    root = ET.parse(temporary).getroot()
    visual = root.find("visual")
    ET.SubElement(visual, "global", offwidth="1024", offheight="768")
    _add_plate(root)
    world = root.find("worldbody")
    brick = world.find("body[@name='duplo_brick']")
    template = copy.deepcopy(brick)
    initial = sample_layout(np.array([0.235, 0, 0.00965, 1, 0, 0, 0]), 17)
    for index in range(6):
        material = f"duplo_plastic_{index}"
        ET.SubElement(
            root.find("asset"),
            "material",
            name=material,
            rgba=_numbers(PALETTE[initial.colors[index]]),
            specular="0.85",
            shininess="0.42",
        )
        body = brick if index == 0 else copy.deepcopy(template)
        suffix = "" if index == 0 else f"_{index}"
        if index:
            for element in body.iter():
                if "name" in element.attrib:
                    element.set("name", element.get("name") + suffix)
            world.append(body)
        body.attrib.pop("euler", None)
        body.set("pos", _numbers(initial.poses[index, :3]))
        body.set("quat", _numbers(initial.poses[index, 3:]))
        # Keep the collision boxes solid while hiding them from optical rays.
        for geom in body.findall("geom"):
            geom.set("rgba", _numbers(PALETTE[initial.colors[index]]))
            geom.set("material", material)
        for row, col in product(range(4), repeat=2):
            if (row + col) % 2:
                continue
            square = (row * 4 + col) // 2
            ET.SubElement(
                body,
                "geom",
                name=f"checker_{square}{suffix}",
                type="box",
                size="0.0021 0.000025 0.0018",
                pos=_numbers((-0.0063 + col * 0.0042, -0.01596, -0.0054 + row * 0.0036)),
                mass="0",
                contype="0",
                conaffinity="0",
                group="2",
                rgba=f"0.025 0.025 0.025 {int(initial.colors[index] == 'white_checker')}",
            )
    root.set("model", "so101_six_duplo_orange_plate")
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(temporary, encoding="unicode")
    write_sensor_scene(temporary, output)
    temporary.unlink()
    return output


def audit(scene: Path, output: Path, *, count: int = 120) -> dict:
    """Check CPU contacts, footprint clearance, inventory, and render a preview.

    Returns:
        Numeric audit also written beside the scene as layout_audit.json.
    """
    import mujoco
    from PIL import Image

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    contact_violations, maximum_contacts = [], 0
    min_gap, max_radius, min_clearance = np.inf, 0.0, np.inf
    blocker_counts = Counter()
    target_colors = Counter()
    pose_variants = Counter()
    started = time.perf_counter()
    layouts = [sample_layout(np.array([0.235, 0, 0.00965, 1, 0, 0, 0]), seed) for seed in range(count)]
    sampling_s = time.perf_counter() - started
    for layout in layouts:
        polygons = [footprint(pose) for pose in layout.poses]
        max_radius = max(max_radius, *(np.linalg.norm(polygon - PLATE_CENTER, axis=1).max() for polygon in polygons))
        min_gap = min(min_gap, *(footprint_gap(polygons[a], polygons[b]) for a in range(6) for b in range(a)))
        blocker_counts[layout.blocker_count] += 1
        target_colors[layout.colors[0]] += 1
        for pose in layout.poses[1:]:
            up = _rotation(pose[3:])[2, 2]
            pose_variants["upright" if up > 0.5 else "inverted" if up < -0.5 else "sideways"] += 1
            min_clearance = min(min_clearance, (LOCAL_CORNERS @ _rotation(pose[3:]).T + pose[:3])[:, 2].min())
        data.qpos[:] = model.qpos0
        data.qpos[6:] = layout.poses.ravel()
        set_appearance(model, layout.colors)
        mujoco.mj_forward(model, data)
        maximum_contacts = max(maximum_contacts, data.ncon)
        for contact in data.contact[: data.ncon]:
            names = (model.geom(int(contact.geom1)).name, model.geom(int(contact.geom2)).name)
            involves_brick = any(name and name.startswith(("brick_collision", "stud_collision")) for name in names)
            if contact.dist < -1e-5 and involves_brick:
                contact_violations.append({"seed": layout.seed, "geoms": names, "distance_m": float(contact.dist)})
    preview = layouts[17 % len(layouts)]
    data.qpos[:] = model.qpos0
    data.qpos[6:] = preview.poses.ravel()
    set_appearance(model, preview.colors)
    # An overhead audit camera complements the unchanged fixed inspection view.
    mujoco.mj_forward(model, data)
    output.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=640, width=960) as renderer:
        option = mujoco.MjvOption()
        option.geomgroup[3:] = False
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.235, 0, 0]
        camera.distance = 0.26
        camera.azimuth, camera.elevation = 90, -75
        renderer.update_scene(data, camera=camera, scene_option=option)
        Image.fromarray(renderer.render()).save(output / "scene_overhead.png")
        renderer.update_scene(data, camera="inspection", scene_option=option)
        Image.fromarray(renderer.render()).save(output / "scene_fixed_camera.png")
    result = {
        "scene": str(scene),
        "nq": model.nq,
        "nv": model.nv,
        "free_bodies": list(BODY_NAMES),
        "inventory": dict(Counter(INVENTORY)),
        "layout_count": count,
        "sample_ms_mean": 1000 * sampling_s / count,
        "min_footprint_gap_m": min_gap,
        "max_footprint_radius_m": max_radius,
        "min_floor_clearance_m": min_clearance,
        "blocker_counts": dict(blocker_counts),
        "target_colors": dict(target_colors),
        "distractor_orientations": dict(pose_variants),
        "maximum_initial_contacts": maximum_contacts,
        "penetrating_initial_contacts": contact_violations,
        "plate": {
            "center_xy_m": PLATE_CENTER.tolist(),
            "diameter_m": 2 * PLATE_RADIUS,
            "flat_floor_z_m": FLOOR_Z,
            "table_z_m": TABLE_Z,
            "lip_height_m": LIP_HEIGHT,
            "assumed_thickness_m": 0.002,
            "collision_lip_wedges": 16,
        },
        "cue_xy_is_deployable_observation": False,
    }
    (output / "layout_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", type=Path, default=Path("artifacts/duplo_inspection/rollouts/so101.xml"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/duplo_inspection/plate/scene.xml"))
    parser.add_argument("--audit-layouts", type=int, default=120)
    args = parser.parse_args()
    scene_path = write_scene(args.robot, args.output)
    print(json.dumps(audit(scene_path, scene_path.parent, count=args.audit_layouts), indent=2))  # ruff: ignore[print] -- CLI
