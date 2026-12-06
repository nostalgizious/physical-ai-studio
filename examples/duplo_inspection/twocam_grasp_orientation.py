# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Fit a camera-only jaw orientation for upright 2x2 bricks from mjlab handoff images."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from twocam_distill import RIG, sha256


class JawOrientation(nn.Module):
    """Regress cos(4*yaw), sin(4*yaw) on a 60 mm crop around the estimated target."""

    def __init__(self):
        super().__init__()
        axis = torch.arange(20, dtype=torch.float32) + .5 - 10
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("cells", torch.stack((xx, yy), -1))
        self.net = nn.Sequential(
            nn.Conv2d(6, 24, 3, padding=1), nn.BatchNorm2d(24), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Flatten(), nn.Linear(800, 64), nn.SiLU(), nn.Dropout(.15), nn.Linear(64, 2),
        )

    def forward(self, image: torch.Tensor, center_m: torch.Tensor):
        grid = (center_m[:, None, None, :] / .003 + self.cells) / (image.shape[-1] * .5)
        crop = F.grid_sample(image.float() / 255., grid, padding_mode="zeros", align_corners=False)
        return self.net(crop)


def angle_error_deg(reference, estimate):
    difference = 4 * (reference - estimate)
    return (torch.atan2(difference.sin(), difference.cos()).abs() / 4).rad2deg()


def fit(args):
    from twocam_ppo import write_json

    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    capture = torch.load(args.captures, map_location="cpu", weights_only=True)
    if capture["split"] != "train" or len(set(capture["clip_ids"])) != len(capture["clip_ids"]):
        raise ValueError("Expected distinct train-split layouts")
    crops = capture["crops"]
    with np.load(args.references, allow_pickle=False) as bank:
        lookup = {str(key): i for i, key in enumerate(bank["clip_ids"])}
        indices = [lookup[name] for name in capture["clip_ids"]]
        if not np.all(bank["split"][indices] == "train"):
            raise ValueError("All orientation labels must belong to train layouts")
        # Full-start displacement changes the arm and brick XY. It preserves brick yaw.
        w, x, y, z = bank["qpos"][indices, 0, 9:13].T
    yaw = torch.tensor(np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)), dtype=torch.float32)
    localizer = torch.jit.load(str(args.localizer)).eval()
    with torch.inference_mode():
        centers = localizer.from_crop(crops)
    model = JawOrientation()
    order = torch.randperm(len(yaw))
    train, val = order[args.validation_cases:], order[:args.validation_cases]
    if not len(val) or not len(train):
        raise ValueError("Both fit and validation need at least one independent train layout")
    labels = torch.stack(((4*yaw).cos(), (4*yaw).sin()), -1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.007)
    best, best_epoch, selected = float("inf"), -1, None
    for epoch in range(55):
        model.train()
        for batch in train[torch.randperm(len(train))].split(56):
            points = centers[batch] + torch.randn(len(batch), 2) * .0018
            loss = F.mse_loss(model(crops[batch], points), labels[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % 4 == 0 or epoch == 54:
            model.eval()
            with torch.no_grad():
                pred = model(crops[val], centers[val])
                score = angle_error_deg(yaw[val], .25 * torch.atan2(pred[:, 1], pred[:, 0])).median().item()
            if score < best:
                best, best_epoch = score, epoch
                selected = {key: value.clone() for key, value in model.state_dict().items()}
    if selected is None:
        raise ValueError("No finite orientation fit")
    model.load_state_dict(selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.script(model.eval()).save(str(args.output))
    report = {"seed": args.seed, "fit_layouts": len(train), "validation_layouts": len(val),
              "validation_clip_ids": [capture["clip_ids"][i] for i in val.tolist()],
              "zero_yaw_median_error_deg": angle_error_deg(yaw[val], 0).median().item(),
              "predicted_yaw_median_error_deg": best, "epoch": best_epoch, "model_sha256": sha256(args.output),
              "capture_sha256": sha256(args.captures), "bank_sha256": sha256(args.references)}
    write_json(args.output.with_suffix(".json"), report)
    print(f"Validation median orientation error {best:.2f} degrees across {len(val)} layouts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True, help="Train handoff crops and corresponding clip IDs")
    parser.add_argument("--localizer", type=Path, default=RIG / "visual_pickup_probe_dec06/handoff_localizer.ts")
    parser.add_argument("--references", type=Path, default=RIG / "bank_wide/references.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-cases", type=int, default=112)
    parser.add_argument("--seed", type=int, default=52913)
    fit(parser.parse_args())
