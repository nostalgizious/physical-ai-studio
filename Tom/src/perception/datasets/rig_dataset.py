"""Save a complete, labeled multi-camera pose as one dataset record."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from tempfile import mkdtemp
from uuid import uuid4

import cv2 as cv


COLORS = ("Red", "Blue", "White", "Yellow")
BARE_PLATES = "Empty scene"
PLATE_BRICK = "Brick on plate"
CONDITIONS = ("Healthy", "Defective", BARE_PLATES, PLATE_BRICK)
ROLES = ("wrist", "side", "top")
GOALS = {(color, condition): goal for color in COLORS for condition, goal in
         (("Healthy", 90), ("Defective", 30))}
GOALS[("", BARE_PLATES)] = 10
GOALS[("", PLATE_BRICK)] = 10
DEFAULT_ROOT = Path(__file__).resolve().parents[4] / "data" / "teleop_capture"


def goal_key(color, condition):
    return ("" if condition in (BARE_PLATES, PLATE_BRICK) else color or "", condition)


def collection_state(root):
    counts = Counter()
    done = set()
    for path in (root / "captures").glob("*/capture.json"):
        if path.parent.name.startswith("."):
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        counts[goal_key(record["color"], record["condition"])] += 1
        shot = record.get("guided_shot")
        if shot:
            done.add(shot["key"])
    return counts, done


def progress(root):
    return collection_state(root)[0]


def check_frames(frames, now):
    for role in ROLES:
        frame = frames.get(role)
        if frame is None or now - frame.received > 0.45:
            raise ValueError(f"Waiting for a fresh {role} frame")
        if role != "wrist" and (frame.depth is None or frame.scale is None):
            raise ValueError(f"Waiting for {role} depth")
    times = [frames[role].received for role in ROLES]
    if max(times) - min(times) > 0.12:
        raise ValueError("Waiting for closer camera timing")


def save_pose(root, frames, session, color, condition, trigger_utc, trigger_time, teleop=None, shot=None):
    if condition not in CONDITIONS:
        raise ValueError("Select a capture label")
    if condition == BARE_PLATES:
        color = None
    elif color not in COLORS:
        raise ValueError("Select a brick color")
    parent = root / "captures"
    parent.mkdir(parents=True, exist_ok=True)
    pose_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ_") + uuid4().hex[:8]
    folder = Path(mkdtemp(prefix=".saving-", dir=parent))
    try:
        cameras = {}
        for role in ROLES:
            f = frames[role]
            rgb_name = f"{role}_rgb.png"
            if not cv.imwrite(str(folder / rgb_name), f.color, [cv.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Could not save {rgb_name}")
            info = dict(device=f.device, frame_number=f.number, rgb=rgb_name,
                        width=f.color.shape[1], height=f.color.shape[0],
                        host_receipt_offset_ms=round(1000 * (f.received - trigger_time), 2),
                        device_timestamp_ms=f.device_ms)
            if role != "wrist":
                depth_name = f"{role}_depth.png"
                if f.depth is None or f.depth.dtype.name != "uint16" or f.depth.shape != f.color.shape[:2]:
                    raise ValueError(f"Invalid aligned depth for {role}")
                if not cv.imwrite(str(folder / depth_name), f.depth, [cv.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f"Could not save {depth_name}")
                info.update(depth=depth_name, depth_unit_m=f.scale, depth_aligned_to="rgb", depth_invalid=0)
            cameras[role] = info
        times = [f.received for f in frames.values()]
        record = dict(pose_id=pose_id, session=session, condition=condition,
                      color=color, trigger_utc=trigger_utc, host_receipt_span_ms=round(1000*(max(times)-min(times)), 2),
                      cameras=cameras, teleop=teleop)
        if condition in (BARE_PLATES, PLATE_BRICK):
            record.update(gripper_empty=True, bricks_on_plates=int(condition == PLATE_BRICK))
        if shot:
            record["guided_shot"] = dict(key=shot.key, number=shot.number, sequence="color-first", block=shot.block,
                                         setup=shot.setup, pose=shot.pose)
        (folder / "capture.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        destination = parent / pose_id
        folder.rename(destination)
        return destination
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise

