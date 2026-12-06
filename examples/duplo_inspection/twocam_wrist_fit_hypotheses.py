# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Explore extra optical constraints without overwriting the native hover fit.

  python examples/duplo_inspection/twocam_wrist_fit_hypotheses.py --dataset PATH --held-centre
  python examples/duplo_inspection/twocam_wrist_fit_hypotheses.py --dataset PATH --upstream-roll

The held centre is a simulator-bank measurement supplied by the coordinator,
not an observed held brick in the recordings. The upstream hypotheses assume
1.6 degrees per normalized wrist-roll unit, in either direction. Their roll
zero can be absorbed by the fitted extrinsics. Upstream fitting uses all six outlined frames; the held-centre alternative uses
the three training frames. Both are exploratory, not held-out validation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.spatial.transform import Rotation

from twocam_wrist_fit import BOUNDS, DEFAULT_OUTPUT, REFERENCE_ROTATION, SilhouetteFit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path)
    parser.add_argument("--held-centre", action="store_true")
    parser.add_argument("--upstream-roll", action="store_true")
    parser.add_argument("--target", nargs=3, type=float, default=(.006099, .000692, -.098074))
    args = parser.parse_args()
    fitter = SilhouetteFit(args.dataset, args.output)
    parameters = np.array(json.loads((args.output / "fit_parameters.json").read_text())["parameters"])
    if args.held_centre:
        target = np.array(args.target)

        def convert(z):
            position = z[:3]
            forward = target - position
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, [0., 0., -1.])
            right /= np.linalg.norm(right)
            up = np.cross(right, forward)
            rotation = np.column_stack([right, up, -forward]) @ Rotation.from_rotvec([0., 0., z[3]]).as_matrix()
            delta = Rotation.from_matrix(REFERENCE_ROTATION.T @ rotation).as_rotvec()
            return np.r_[position, delta, z[4:]]

        bounds = [(-.04, .035), (.04, .11), (-.085, -.005), (-.5, .5),
                  (40., 100.), (-.2, .2), (.01, .035)]
        objective = lambda z: fitter.loss(convert(z))
        result = differential_evolution(objective, bounds, seed=7, popsize=5,
                                        maxiter=40, tol=.01, polish=False)
        result = minimize(objective, result.x, method="Powell", bounds=bounds,
                          options={"maxiter": 50, "xtol": 1e-4, "ftol": 1e-4})
        alternative = convert(result.x)
        report = {
            "constraint": "Camera optical axis exactly passes through supplied bank centre, in gripper coordinates",
            "target_gripper_m": target.tolist(),
            "train_outline_rms_native_px": float(4 * np.sqrt(result.fun)),
            "parameters": alternative.tolist(),
            "limitation": "Finite seeded search over bounded physical mounts; not proof of global impossibility",
        }
        (args.output / "held_center_constraint_alternative.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        for sample in fitter.samples:
            image = fitter.image(sample)
            for polygon in fitter.polygons(alternative, sample):
                cv2.polylines(image, [polygon.astype(np.int32)], True, (0, 255, 255), 1)
            cv2.imwrite(str(args.output / f"center_constraint_ep{sample['episode']}_f{sample['frame']}.jpg"), image)
    if args.upstream_roll:
        reports = []
        for scale in (0., np.deg2rad(1.6), -np.deg2rad(1.6)):
            objective = lambda z: fitter.loss(z, list(range(len(fitter.samples))), roll_scale=scale)
            result = minimize(objective, parameters, method="Powell", bounds=BOUNDS,
                              options={"maxiter": 30, "xtol": 1e-4, "ftol": 1e-4})
            report = {
                "roll_scale_rad_per_normalized_unit": float(scale),
                "all_six_silhouette_rms_native_px": float(4 * np.sqrt(result.fun)),
                "parameters": result.x.tolist(),
            }
            reports.append(report)
            (args.output / "parent_hypotheses.json").write_text(json.dumps(reports, indent=2) + "\n")
            print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
