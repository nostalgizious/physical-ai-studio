# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run the camera-estimate, IK-plan controller on the SO-101 rig.

The live loop, device drivers, joint calibration, watchdogs and the shadow/execute
switch are ``twocam_hardware.run_live``; only the actor is replaced by
``ikplan_controller.IkPlanController``. The controller plans inside the joint
ranges of the rig config and slows its plan to the config's joint speeds, the same
numbers the servo loop enforces.

Start with the gripper hovering over the chosen brick, jaws open.

    py=.venv-duplo/bin/python; ex=examples/duplo_inspection
    uv --no-config pip install --python $py mujoco==3.10.0 scipy   # once: the planner's dependencies
    $py $ex/ikplan_hardware.py --config RIG.json --preflight        # no devices: can this rig do the task?
    $py $ex/ikplan_hardware.py --config RIG.json --seconds 150      # shadow: cameras and encoders, no motion
    $py $ex/ikplan_hardware.py --config RIG.json --seconds 150 --execute

The arm stands still while a plan is computed (first plan about 6 to 10 s, the
regrasp plan 3 to 4 s) and after the handoff pose is reached. The log shows each
state change; the final report lists the estimates and plans.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from ikplan_controller import PLAY, SQUEEZE, IkPlanController, make_pool
from ikplan_limits import DECISION_S, JointLimits
from ikplan_planner import SCENE, decision_targets, plan_many, registered_offset
from twocam_scene import YELLOW_CENTER

LOG = logging.getLogger(__name__)


class Narrated:
    """Log the controller's state changes without touching its decisions.

    With a ``scorer`` (``sort_anomaly.AsyncScorer``) the wrist/side frames go to the
    anomaly inspector while the plan plays with closed jaws.
    """

    def __init__(self, controller: IkPlanController, scorer=None):
        self.controller, self.last, self.scorer = controller, None, scorer

    def __getattr__(self, name):
        return getattr(self.controller, name)

    def step(self, *observation) -> np.ndarray:
        target = self.controller.step(*observation)
        state = self.controller.state
        if self.scorer is not None and state == PLAY and target[5] < 0.30:
            self.scorer.offer(observation[2], observation[1])
        if state != self.last:
            LOG.info("controller: %s", self.controller.status)
            self.last = state
        return target


PREFLIGHT_BRICKS = ((0.0, 0.0, 0.0), (0.03, 0.02, 0.5), (-0.03, -0.025, -0.4), (0.0, 0.04, 0.7), (0.035, -0.03, 0.2),
                    (-0.02, 0.035, -0.7))  # plate-centre offsets in metres and yaw in radians


def preflight(limits: JointLimits, scene: Path, plate_offset=None) -> dict:
    """Without devices: plan six bricks across the plate inside the rig's limits."""
    jobs = [("clip", {"measured_q": None, "xy": [float(YELLOW_CENTER[0] + dx), float(YELLOW_CENTER[1] + dy)], "yaw": yaw,
                      "scene": scene, "limits": limits.to_payload(), "plate_offset": plate_offset})
            for dx, dy, yaw in PREFLIGHT_BRICKS]
    plans = plan_many(jobs, workers=3)
    planned = [plan for plan in plans if plan["ok"]]
    report = {"limits": limits.describe(), "plate_offset_m": plate_offset, "plannable": bool(planned),
              "bricks_planned": f"{len(planned)} of {len(plans)}",
              "errors": sorted({str(plan["error"]) for plan in plans if plan["error"]}),
              "plan_wall_s": [round(plan["wall_s"], 1) for plan in plans]}
    if planned:
        targets = [decision_targets(plan["controls"]) for plan in planned]
        report["planned_duration_s"] = round(float(np.median([len(t) for t in targets])) * DECISION_S, 1)
        report["duration_at_rig_speeds_s"] = round(float(np.median([len(limits.retime(t)) for t in targets])) * DECISION_S, 1)
    else:
        report["hint"] = ("The inspection cannot be planned inside this rig's joint ranges. The task needs about "
                          "shoulder_lift -100..0, elbow_flex 14..90, wrist_flex 25..95, wrist_roll -157..110 degrees.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scene", type=Path, default=SCENE, help="Rig MuJoCo scene used for kinematics and planning")
    parser.add_argument("--execute", action="store_true", help="Explicitly enable position commands and torque")
    parser.add_argument("--seconds", type=float, default=150.0)
    parser.add_argument("--no-relook", action="store_true", help="Play one plan; no second look before the regrasp")
    parser.add_argument("--plan-timeout", type=float, default=60.0, help="Stand still and stop if a plan takes longer")
    parser.add_argument("--grasp-check", action="store_true",
                        help="Close 0.05 rad tighter than the brick and use the stalled jaw encoder to detect an empty "
                             "lift, then look and plan again (up to two retries per grasp). Not validated in simulation")
    parser.add_argument("--preflight", action="store_true", help="Offline: check the rig's limits against the task")
    parser.add_argument("--save-looks", type=Path,
                        help="Folder for one image per camera look: both frames with the estimated brick and the "
                             "encoders' jaw tips drawn in. Check it in a shadow run before --execute")
    parser.add_argument("--anomaly", default="auto",
                        help="Anomaly detector: auto (the repository's Tom/ with .venv-detector), none, a Tom/ "
                             "folder, or the http://host:port of a running 'sort_anomaly.py serve'")
    parser.add_argument("--no-align", action="store_true",
                        help="Do not shift the frames onto the yellow plate's calibrated outline")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    limits = JointLimits.from_rig(args.config)
    if args.preflight:
        print(json.dumps(preflight(limits, args.scene, registered_offset(json.loads(args.config.read_text()))), indent=2))
        return
    import torch
    from ikplan_planner import rig_model
    from ikplan_scene import SceneEstimator
    from twocam_hardware import load_config, run_live

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = load_config(args.config)
    plate_offset = registered_offset(config)  # written by rig_register_arm.py; None before registration
    if plate_offset is None:
        logging.warning("This rig config has no arm registration: jaw positions may be centimetres off the cameras")
    estimator = SceneEstimator(rig_model(args.scene, plate_offset), device="cpu", align_plates=not args.no_align,
                               save_looks=args.save_looks)
    with make_pool(1) as pool:
        controller = IkPlanController(estimator, pool, scene=args.scene, relook=not args.no_relook, limits=limits,
                                      plan_timeout_s=args.plan_timeout, squeeze=SQUEEZE if args.grasp_check else 0.0,
                                      plate_offset=plate_offset)
        from sort_anomaly import AsyncScorer, VerdictTracker, make_inspector

        tracker = VerdictTracker()
        inspector = make_inspector(args.anomaly)
        scorer = None if inspector is None else AsyncScorer(inspector, tracker)
        report = run_live(Narrated(controller, scorer), config, execute=args.execute, seconds=args.seconds)
        if scorer is not None:
            scorer.wait(5)
            report["anomaly"] = tracker.summary()
            logging.info("anomaly verdict: %s", report["anomaly"])
    report["controller"] = {"final_state": controller.status, "plans": controller.log, "estimates": controller.estimates}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
