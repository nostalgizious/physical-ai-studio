# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Estimate whether the held brick is supported before commanding an opening."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def support_features(obs):
    wrist = F.avg_pool2d(obs["wrist"].float() / 255.0, 8).flatten(1)
    heightmap = F.avg_pool2d(obs["heightmap"].float() / 255.0, 8).flatten(1)
    return torch.cat((obs["proprio"][:, :12], wrist, heightmap), dim=1)


class SupportGate(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.register_buffer("threshold", torch.tensor(1.0))
        self.net = nn.Sequential(nn.Linear(len(mean), 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, features):
        logits = self.net(((features - self.mean) / self.std).clamp(-8, 8)).squeeze(-1)
        return torch.sigmoid(logits) >= self.threshold


def fit(captures, output, seed):
    from twocam_ppo import write_json

    torch.manual_seed(seed)
    torch.set_num_threads(2)
    features, targets, near, ids, decision_rows = [], [], [], [], []
    offset = 0
    for path in captures:
        capture = torch.load(path, map_location="cpu", weights_only=True)
        if capture["split"] != "train":
            raise ValueError("Gate fitting requires train-split captures")
        x, y = capture["x"], capture["supported"]
        features.append(x.flatten(0, 1))
        targets.append(y.flatten())
        near.append(capture["near"].flatten())
        ids.extend(capture["clip_ids"] * x.shape[0])
        n = x.shape[1]
        for end in capture["release_checks"]:
            if not 2 <= end < x.shape[0]:
                raise ValueError("Invalid release check index")
            world = torch.arange(n)
            frames = torch.arange(end-2, end+1)[:, None]
            decision_rows.append(offset + n * frames + world)
        offset += y.numel()
    X, y, near = torch.cat(features), torch.cat(targets), torch.cat(near)
    ids = np.asarray(ids)
    clips = np.unique(ids)
    if len(clips) < 8:
        raise ValueError("Too few independent training layouts for gate calibration")
    calibration = np.random.default_rng(seed).permutation(clips)[:max(4, len(clips) // 4)]
    train = torch.as_tensor(~np.isin(ids, calibration))
    cal = ~train & near
    if any(not bool(y[m].any() and (~y[m]).any()) for m in (train, cal)):
        raise ValueError("Gate fitting and calibration both need supported and unsupported examples")
    model = SupportGate(X[train].mean(0), X[train].std(0).clamp_min(.05))
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.002)
    pos = torch.where(train & y)[0]
    hard_neg = torch.where(train & near & ~y)[0]
    neg = torch.where(train & ~y)[0]
    if not len(hard_neg):
        raise ValueError("No unsupported near-goal example")
    for _ in range(450):
        ids_batch = torch.cat([pool[torch.randint(len(pool), (n,))] for pool, n in ((pos, 48), (hard_neg, 32), (neg, 16))])
        z = ((X[ids_batch] - model.mean) / model.std).clamp(-8, 8)
        loss = F.binary_cross_entropy_with_logits(model.net(z).squeeze(-1), y[ids_batch].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        # Match the actual release decision: three consecutive observations
        # after the arm settles. Transient frames remain in the fitting loss.
        windows = torch.cat(decision_rows, dim=1)
        windows = windows[:, (~train[windows[-1]]) & near[windows].all(0)]
        z = ((X[windows] - model.mean) / model.std).clamp(-8, 8)
        prob = torch.sigmoid(model.net(z).squeeze(-1)).amin(0)
        truth = y[windows[-1]]
        if not bool(truth.any() and (~truth).any()):
            raise ValueError("Calibration needs both supported and unsupported release decisions")
        # An ambiguous placement can wait with closed jaws. The withheld evaluation
        # then measures how often this train-layout calibration generalized.
        threshold = min(1.0, max(.5, float(prob[~truth].max()) + 1e-5))
        model.threshold.fill_(threshold)
        predicted = prob >= threshold
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.script(model.eval()).save(str(output))
    report = {"train_layouts": len(clips) - len(calibration), "calibration_layouts": calibration.tolist(),
              "fitting_frames": int(train.sum()), "calibration_release_decisions": len(truth),
              "physically_supported": int(truth.sum()), "predicted_supported": int(predicted.sum()),
              "false_open_decisions": int((predicted & ~truth).sum()), "threshold": threshold}
    write_json(output.with_suffix(".json"), report)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--captures", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=53217)
    args = p.parse_args()
    fit(args.captures, args.output, args.seed)
