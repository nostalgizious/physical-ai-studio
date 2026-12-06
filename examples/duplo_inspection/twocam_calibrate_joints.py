# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Guide an operator through read-only joint calibration, saving each pose immediately."""

import argparse
import copy
import json
import math
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from twocam_hardware import JOINT_NAMES, JointCalibration, load_config, make_arm

# Each prompt repeats its own zero landmark and positive direction so it can stand alone at the bench.
JOINT_GUIDES = {
    "shoulder_pan": (
        "Shoulder pan (base swivel)",
        "Look down on the base. At zero the shoulder faces straight away from the controller-board mount (top left picture).",
        "Keep the base planted. Positive turns the whole shoulder clockwise as seen from above.",
    ),
    "shoulder_lift": (
        "Shoulder lift (side hinge above the base)",
        "Look from the side. At zero the elbow pivot is about 2.8 cm forward and 11.3 cm above the lift pivot (top middle picture).",
        "Keep the base still. Positive swings the upper arm forward about this shoulder hinge.",
    ),
    "elbow_flex": (
        "Elbow flex (hinge between upper arm and forearm)",
        "Look from the side. With shoulder lift at zero, elbow zero puts the wrist hinge about 13.5 cm forward and 5 mm above the elbow pivot (top right picture).",
        "Hold the upper arm still. Positive swings the forearm down about the elbow.",
    ),
    "wrist_flex": (
        "Wrist flex (hinge that tips the hand)",
        "Look from the side. With shoulder lift and elbow at zero, the wrist hinge and wrist-roll shaft are at the same height at wrist-flex zero (bottom left picture).",
        "Hold the forearm still. Positive tips the whole hand downward about the wrist hinge.",
    ),
    "wrist_roll": (
        "Wrist roll (shaft that twists the hand)",
        "Look from the jaw tips toward the base. With the wrist level, the moving jaw is above the fixed jaw at zero (bottom middle picture).",
        "Hold the wrist housing still. Positive twists the whole gripper clockwise in this view.",
    ),
    "gripper": (
        "Gripper (moving finger hinge)",
        "Look at the jaws from the side. At zero there is a small gap between the tips. Match the bottom right zero picture.",
        "Hold the hand still. Positive opens the moving finger away from the fixed finger.",
    ),
}


def ask(prompt):
    answer = input(prompt).strip()
    if answer.lower() in {"q", "quit"}:
        raise KeyboardInterrupt
    return answer


def read_pose(arm, index, ticks_per_unit):
    # The guarded Studio driver preserves torque on connect and disconnect.
    readings = []
    try:
        arm.connect()
        for i in range(9):
            if i:
                time.sleep(0.04)
            readings.append(float(arm.get_observation().joint_positions[index]))
    finally:
        arm.disconnect()
    if not all(math.isfinite(v) for v in readings):
        raise ValueError("The encoder returned a nonfinite value")
    spread = (max(readings) - min(readings)) * ticks_per_unit
    if spread > 4:
        raise ValueError(f"The joint moved {spread:.0f} encoder ticks during the reading. Hold it still and retry.")
    return statistics.median(readings)


def capture(arm, index, ticks_per_unit, degrees, label, *, return_to=None):
    title, zero, positive = JOINT_GUIDES[JOINT_NAMES[index]]
    while True:
        alternate = ""
        if return_to is not None and not math.isclose(degrees, return_to, abs_tol=1e-6):
            alternate = f" Or return to {return_to:g}° and type r."
        reply = ask(
            f"\n{title} | {label}\n{zero}\n{positive}\n"
            f"Press Enter at the requested angle, or type the angle you are holding.{alternate}\n"
            f"{title} | Hold {degrees:g}° from zero > "
        )
        try:
            if reply.lower() == "r" and return_to is not None:
                measured = return_to
            else:
                measured = float(reply) if reply else degrees
            if not math.isfinite(measured):
                raise ValueError("Enter a finite angle in degrees")
            value = read_pose(arm, index, ticks_per_unit)
        except ValueError as exc:
            print(f"{title} | {exc}")
            continue
        print(f"  {title} | {measured:+.2f}° → encoder {value:+.3f}")
        return value, math.radians(measured)


def write_joint(path, name, before, after):
    # Merge just this joint so camera IDs entered between captures are preserved.
    original = path.read_bytes()
    rig = json.loads(original)
    if rig["joint_calibration"][name] != before:
        raise RuntimeError(f"{name} was edited in another session. Restart to use the saved values.")
    rig["joint_calibration"][name] = after
    rig["calibration_verified"] = False
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / "rig.json"
        staged.write_text(json.dumps(rig, indent=2, allow_nan=False) + "\n")
        staged.chmod(path.stat().st_mode & 0o777)
        if path.read_bytes() != original:
            raise RuntimeError("The rig file changed during the save. Restart to resume.")
        staged.replace(path)


def clear_points(joint):
    joint["normalized_points"] = [None, None]
    joint["radian_points"] = [None, None]
    joint.pop("check_pose", None)


def measure_joint(path, name, arm, index, ticks_per_unit):
    joint = json.loads(path.read_text())["joint_calibration"][name]
    title = JOINT_GUIDES[name][0]
    while not joint.get("check_pose"):
        for slot in (0, 1):
            values, angles = joint["normalized_points"], joint["radian_points"]
            if values[slot] is not None and angles[slot] is not None:
                print(f"  {title} | Saved pose {slot + 1} is {math.degrees(angles[slot]):+.2f}°.")
                continue
            # A square sets 90° and its folded corner sets 45°. The jaw needs less travel.
            default = 0.0
            if slot == 1:
                target = 45.0 if name == "gripper" else 90.0
                if abs(math.degrees(angles[0]) - target) > 1:
                    default = target
            while True:
                stage = "Record the starting pose" if slot == 0 else "Record the second pose"
                value, angle = capture(arm, index, ticks_per_unit, default, stage)
                if slot == 0 or (abs(value - values[0]) * ticks_per_unit > 4 and abs(angle - angles[0]) > 1e-6):
                    break
                print(f"{title} | Choose a second position distinct from the first in both angle and encoder reading.")
            before = copy.deepcopy(joint)
            values[slot], angles[slot] = value, angle
            write_joint(path, name, before, joint)
        u0, u1 = joint["normalized_points"]
        q0, q1 = joint["radian_points"]
        first = math.degrees(q0)
        # Use the easy 45° reference only if it lies inside the two recorded poses.
        check = 45.0 if min(first, math.degrees(q1)) < 45 < max(first, math.degrees(q1)) else first
        value, measured = capture(arm, index, ticks_per_unit, check, "Position check", return_to=first)
        repeat = math.isclose(measured, q0, abs_tol=1e-6) or math.isclose(measured, q1, abs_tol=1e-6)
        if not repeat and min(abs(value - u0), abs(value - u1)) * ticks_per_unit <= 4:
            print(f"{title} | The encoder is still at a saved reference. Move to the check pose, or return to the first one.")
            continue
        predicted = q0 + (value - u0) * (q1 - q0) / (u1 - u0)
        print(f"  {title} | Measured {math.degrees(measured):+.2f}°, predicted {math.degrees(predicted):+.2f}°, "
              f"difference {math.degrees(predicted - measured):+.2f}°.")
        answer = ask(f"{title} | Type y to accept, press Enter to check again, or type redo to retake both poses > ").lower()
        before = copy.deepcopy(joint)
        if answer == "y":
            joint["check_pose"] = {
                "kind": "repeat_reference" if repeat else "independent_angle",
                "normalized": value,
                "measured_rad": measured,
                "predicted_rad": predicted,
            }
        elif answer == "redo":
            clear_points(joint)
        else:
            continue
        write_joint(path, name, before, joint)


def collect_limits(path):
    print("\nFor each joint, enter your verified minimum angle, maximum angle and maximum speed")
    print("in degrees, degrees and degrees/second, separated by spaces. Press Enter to leave a limit pending.")
    for name in JOINT_NAMES:
        joint = json.loads(path.read_text())["joint_calibration"][name]
        if None not in joint["safe_rad"] and joint["max_velocity_rad_s"] is not None:
            continue
        while reply := ask(f"{JOINT_GUIDES[name][0]} | Minimum °, maximum °, maximum °/s, or Enter to skip > "):
            try:
                low, high, speed = map(float, reply.split())
                if not all(math.isfinite(v) for v in (low, high, speed)) or low >= high or speed <= 0:
                    raise ValueError
            except ValueError:
                print("Enter three finite numbers with minimum < maximum and positive speed.")
                continue
            after = {**joint, "safe_rad": [math.radians(low), math.radians(high)], "max_velocity_rad_s": math.radians(speed)}
            write_joint(path, name, joint, after)
            break
    mapping = json.loads(path.read_text())["joint_calibration"]
    pending = [name for name, j in mapping.items() if None in j["safe_rad"] or j["max_velocity_rad_s"] is None]
    if pending:
        print("Saved joint measurements. Remaining limits:", ", ".join(pending))
    else:
        JointCalibration.from_dict(mapping)
        print("Joint calibration and limits validated. The live controller defaults to shadow.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Your rig.json")
    parser.add_argument("--redo", choices=JOINT_NAMES, help="Remeasure one joint's saved reference points")
    args = parser.parse_args()
    path = args.config.resolve()
    cfg = load_config(path, require_joint_mapping=False)
    motor = json.loads(Path(cfg["arm"]["motor_calibration"]).read_text())
    arm = make_arm(cfg["arm"])
    print("Support the arm and keep the base fixed. This tool reads encoders and preserves motor torque.")
    print("Use a square corner for 90° or fold it in half for 45°. If travel is limited, use a smaller known angle.")
    print("Each accepted pose is saved. Type q or press Ctrl-C to stop, then rerun the same command to resume.")
    reference = path.with_name("joint-angle-reference.png")
    if reference.exists():
        print("Zero and positive-angle pictures:", reference)
    if args.redo:
        previous = cfg["joint_calibration"][args.redo]
        if ask(f"{JOINT_GUIDES[args.redo][0]} | Type redo to clear its saved poses > ").lower() != "redo":
            return
        updated = copy.deepcopy(previous)
        clear_points(updated)
        write_joint(path, args.redo, previous, updated)
    for i, name in enumerate(JOINT_NAMES):
        if json.loads(path.read_text())["joint_calibration"][name].get("check_pose"):
            continue
        ticks_per_unit = (motor[name]["range_max"] - motor[name]["range_min"]) / (100 if name == "gripper" else 200)
        measure_joint(path, name, arm, i, ticks_per_unit)
    collect_limits(path)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Previously saved poses are ready to resume.")
