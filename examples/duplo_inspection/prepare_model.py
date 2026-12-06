# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Write the Studio plugin's SO-101 physics model with its calibrated profile applied."""

import argparse
from pathlib import Path
from xml.etree.ElementTree import tostring

from defusedxml import ElementTree
from physicalai_mujoco_plugin.compose import fetch_profile, load_robot_spec
from physicalai_mujoco_plugin.profiles.so101 import SO101_PROFILE


def main() -> None:
    """Resolve the pinned Menagerie assets and write the Studio robot MJCF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = load_robot_spec(SO101_PROFILE)
    model.meshdir = str((fetch_profile(SO101_PROFILE).parent / model.meshdir).resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # MuJoCo 3.16 serializes position servos as general actuators with an
    # "input" attribute. mjlab's 3.10 schema accepts the position shorthand.
    root = ElementTree.fromstring(model.to_xml())
    for servo in root.findall(".//default/general[@input='pos']"):
        servo.tag = "position"
        del servo.attrib["input"], servo.attrib["biastype"]
        servo.set("kp", servo.attrib.pop("gainprm"))
        bias = servo.attrib.pop("biasprm").split()
        servo.set("kv", str(-float(bias[2])) if len(bias) > 2 else "0")
    for servo in root.findall("actuator/general"):
        servo.tag = "position"
    args.output.write_text(tostring(root, encoding="unicode"), encoding="utf-8")


if __name__ == "__main__":
    main()
