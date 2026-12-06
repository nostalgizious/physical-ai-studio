"""Record synchronized SO-101 vision-student simulation camera views."""
from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import cv2
import imageio_ffmpeg
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--case", type=int, required=True)
    p.add_argument("--decisions", type=int, default=150)
    p.add_argument("--label", required=True)
    args = p.parse_args()
    from twocam_distill import RIG, checkpoint_observation_config, sha256
    from twocam_ppo import RecoveryEnv, load_baseline

    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    contract = checkpoint_observation_config(checkpoint)
    if not contract["no_reference"] or contract["heightmap_source"] != "rgb":
        raise ValueError("Expected a reference-free RGB vision student")
    config = SimpleNamespace(
        device="cuda:0", scene=RIG / "plate_scene.xml",
        teacher_checkpoint=RIG / "teacher_wide_plate_v1/plate_checkpoint_001000.pt",
        references=RIG / "bank_wide/references.npz", frame0_probability=1.0,
        steps=16, kickstart_updates=1, teacher_timing="state", teacher_lift_lead=True,
        teacher_max_seconds=120.0, reward_mode="milestone", objective_version=3,
        no_reference=True, progress_clock=contract["progress_clock"],
        camera_every=contract["camera_every"], heightmap_source="rgb",
        progress_window=0, progress_prior=.02, max_lag_frames=200,
    )
    env = RecoveryEnv(config, 1, "eval", profile="offset", evaluation=True, seed=args.seed)
    env.reset_cases(torch.tensor([args.case], device=env.device), args.seed, camera_seed=args.seed)
    obs = env.get_observations()
    actor, _ = load_baseline(config, obs, checkpoint)
    actor.reset()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    events = {"first_pinch": None, "first_lift": None, "complete": False,
              "wrong_grip": False, "truncated": False}

    def frame(step):
        fixed = [image[0].cpu().numpy() for image in env.vision.fixed_rgb()]
        wrist = obs["wrist"][0].permute(1, 2, 0).cpu().numpy()
        canvas = np.full((720, 1280, 3), (18, 25, 34), dtype=np.uint8)
        cams = [("TOP  /  FIXED RGB", fixed[0], (22, 108, 842, 608)),
                ("SIDE  /  FIXED RGB", fixed[1], (862, 108, 1258, 348)),
                ("WRIST  /  ROBOT RGB", wrist, (862, 368, 1258, 608))]
        for title, rgb, (x1, y1, x2, y2) in cams:
            tile = cv2.resize(rgb.astype(np.uint8), (x2-x1, y2-y1), interpolation=cv2.INTER_LINEAR)
            canvas[y1:y2, x1:x2] = tile[:, :, ::-1]
            cv2.putText(canvas, title, (x1+10, y1+25), cv2.FONT_HERSHEY_SIMPLEX, .57,
                        (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "SO-101  |  VISION STUDENT  |  SIMULATION", (24, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, .82, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{args.label}   /   seed {args.seed}   /   case {args.case}",
                    (24, 78), cv2.FONT_HERSHEY_SIMPLEX, .58, (171, 221, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Synchronized views  |  {step*.08:05.2f} s simulation time",
                    (24, 674), cv2.FONT_HERSHEY_SIMPLEX, .67, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Student policy controls all six joints", (865, 640),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (190, 210, 225), 1, cv2.LINE_AA)
        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    writer = imageio_ffmpeg.write_frames(str(args.output), (1280, 720), fps=12.5,
        codec="libx264", pix_fmt_out="yuv420p", output_params=["-crf", "23", "-movflags", "+faststart"])
    with torch.inference_mode(), closing(writer):
        writer.send(None)
        writer.send(frame(0))
        for step in range(1, args.decisions+1):
            action = actor(obs, stochastic_output=False)
            obs, _, _, extras = env._step(action, None)
            metrics = extras["task_metrics"]
            for name, key in (("first_pinch", "milestone_first_pinch"),
                              ("first_lift", "milestone_lifted")):
                if events[name] is None and bool(metrics[key][0]):
                    events[name] = step
            events["complete"] |= bool(metrics["complete"][0])
            events["wrong_grip"] |= bool(metrics["wrong_grip_seen"][0])
            events["truncated"] |= bool(metrics["truncated"][0])
            writer.send(frame(step))
            if step % 25 == 0:
                print(f"step {step}/{args.decisions}", flush=True)
            if bool(env.inner.finished[0]):
                break
    metadata = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
                    seed=args.seed, case=args.case, decisions=step, simulation_seconds=round(step*.08, 2),
                    controller="vision_student", scene=str(config.scene.relative_to(Path(__file__).resolve().parents[4])),
                    references=str(config.references.relative_to(Path(__file__).resolve().parents[4])),
                    cameras=["cam_high", "cam_low", "wrist_rgb"], events=events)
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
