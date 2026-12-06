# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["rustypot==1.14.0"]
# ///
"""Recover an existing SO-101 motor calibration by reading its EEPROM at Studio's standard IDs."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import rustypot

if __package__:
    from .twocam_deploy_contract import JOINT_NAMES
else:
    from twocam_deploy_contract import JOINT_NAMES


def read_motors(port, baudrate):
    expected_model, definition = rustypot.find_model("sts3215")
    motor_ids = {i: definition for i in range(1, len(JOINT_NAMES) + 1)}
    calibration, observations = {}, {}
    # Bus.close releases only the serial port. Every transaction here is a register read.
    with rustypot.Bus(port, baudrate, 0.05, motor_ids) as bus:
        for i, name in enumerate(JOINT_NAMES, 1):
            try:
                model = bus.read_register(i, "model_number", retries=1)
                if model != expected_model:
                    raise ValueError(f"{name} (ID {i}) reported model {model}, expected STS3215 ({expected_model})")
                calibration[name] = {
                    "id": i,
                    "drive_mode": 0,  # Studio's EEPROM readback default. The STS3215 has no Drive_Mode register.
                    "homing_offset": bus.read_register(i, "homing_offset", retries=1),
                    "range_min": bus.read_register(i, "min_position_limit", retries=1),
                    "range_max": bus.read_register(i, "max_position_limit", retries=1),
                }
                observations[name] = {
                    "position_ticks": bus.read_register(i, "present_position", retries=1),
                    "torque_register": bus.read_register(i, "torque_enable", retries=1),
                }
            except (OSError, RuntimeError) as error:
                raise RuntimeError(f"Could not read {name} at ID {i} on {port}: {error}") from error
    return calibration, observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Rig JSON with the arm port and motor file path")
    args = parser.parse_args()
    arm = json.loads(args.config.read_text())["arm"]
    target = (args.config.resolve().parent / arm["motor_calibration"]).resolve()
    if target.exists():
        parser.exit(message=f"Motor calibration already exists at {target}. Use --calibration-sample with that file.\n")
    calibration, observations = read_motors(arm["port"], arm.get("baudrate", 1_000_000))
    print(json.dumps({"motor_calibration": calibration, "observations": observations}, indent=2))
    ambiguous = [
        name
        for name, c in calibration.items()
        if not 0 <= c["range_min"] < c["range_max"] <= 4095
        or (c["homing_offset"], c["range_min"], c["range_max"]) == (0, 0, 4095)
    ]
    if ambiguous:
        parser.exit(
            1,
            f"Factory or invalid calibration for {', '.join(ambiguous)}. Use the original follower JSON "
            "or the Studio calibration wizard. No file was saved.\n",
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "calibration.json"
        staged.write_text(json.dumps(calibration, indent=2) + "\n")
        os.link(staged, target)  # Publish the complete file and preserve any concurrent existing calibration.
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
