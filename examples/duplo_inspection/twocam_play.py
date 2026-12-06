# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Watch a rig teacher or vision-student checkpoint in mjlab's browser viewer (viser).

mjlab's ``play`` needs a registered ManagerBasedRlEnv task; the rig envs are custom
(PlateEnv / VisionDistillEnv), so this script drives mjlab's ``MjlabViserScene``
directly on held-out starts (the same paired starts as the training evals).

Give a W&B run (or a local run dir). The newest checkpoint is fetched from the
``duplo-artifacts`` Modal Volume into ``artifacts/duplo_inspection/twocam/<run>/``
unless it is already there::

    cd physical-ai-studio
    PYTHONPATH=examples/duplo_inspection:../mjlab/src MUJOCO_GL=egl \\
      /home/ferdinand/Coding/MjlabWM/.venv/bin/python examples/duplo_inspection/twocam_play.py \\
      --wandb-run-path fsandco/so101-duplo-inspection/7j234yqc

then open http://localhost:8080. Student runs (``model_*.pt``, also PPO fine-tune
``actor_state_dict``) can switch live between the student and the teacher that
labels them; teacher runs (``plate_checkpoint_*.pt``) play the PPO teacher.
Only the selected world is drawn (env slider; "Hide others" toggles the overlay of
all worlds, which share one origin). The side panel shows the student's camera inputs (both D415 heightmaps with the
hover/plan cues, and the wrist RGB) and per-episode tracking status. The green
sphere is the reference brick position, the red one the actual target brick.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

PAS = Path(__file__).resolve().parents[2]
RIG_REL = "artifacts/duplo_inspection/twocam"
VOLUME = "duplo-artifacts"
ENTITY_PROJECT = "fsandco/so101-duplo-inspection"
SUBSTEPS_PER_FRAME = 4  # 16 physics substeps (5 ms) per 80 ms decision -> 50 Hz viewer


# ------------------------------------------------------------------ checkpoints
def _modal(*argv: str) -> str:
    return subprocess.run(["uvx", "modal", *argv], cwd=PAS, check=True, capture_output=True, text=True).stdout


def _number(path: str) -> int:
    match = re.search(r"(\d+)\.pt$", path)
    return int(match.group(1)) if match else -1


def list_checkpoints(run: str, local_dir: Path, remote: bool) -> list[str]:
    names = {p.name for p in local_dir.glob("*.pt")} if local_dir.is_dir() else set()
    if remote:
        try:
            out = _modal("volume", "ls", "--json", VOLUME, f"duplo_inspection/twocam/{run}")
            entries = json.loads(out)
            names |= {Path(e.get("Filename") or e.get("filename") or "").name for e in entries}
        except Exception as exc:  # offline or no Modal login: local files only
            print(f"(Modal Volume listing failed: {exc!r}; using local checkpoints)", flush=True)
    numbered = [n for n in names if re.fullmatch(r"(model_\d+|plate_checkpoint_\d+)\.pt", n)]
    return sorted(numbered, key=_number)


def fetch(run: str, name: str, local_dir: Path) -> Path:
    path = local_dir / name
    if not path.is_file():
        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"fetching {name} from Modal Volume {VOLUME} ...", flush=True)
        _modal("volume", "get", VOLUME, f"duplo_inspection/twocam/{run}/{name}", str(local_dir) + "/")
    return path


def local_path(remote_path: str | None) -> Path | None:
    """Map a Modal container path (/root/physical-ai-studio/...) to this checkout."""
    if not remote_path or remote_path == "None":
        return None
    p = Path(remote_path)
    if "artifacts" in p.parts:
        return PAS / Path(*p.parts[p.parts.index("artifacts"):])
    return p


def resolve_run(args) -> tuple[str, dict]:
    """Run name (= output dir) and the run's config."""
    if args.run_dir is not None:
        return args.run_dir.name, {}
    import wandb

    path = args.wandb_run_path
    if path.count("/") == 0:
        path = f"{ENTITY_PROJECT}/{path}"
    run = wandb.Api(timeout=30).run(path)
    cfg = dict(run.config)
    log_dir = cfg.get("log_dir") or ""
    return (Path(log_dir).name if log_dir else run.name), cfg


# ------------------------------------------------------------------ images
def _colormap(height: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """uint8 height [H,W] -> RGB, unseen cells dark grey."""
    t = height.astype(np.float32) / 255.0
    rgb = np.stack((0.15 + 0.85 * t**0.7, 0.2 + 0.7 * t, 0.55 * (1 - t) + 0.1), -1)
    rgb = np.where(seen[..., None] > 127, rgb, 0.12)
    return (rgb * 255).astype(np.uint8)


def heightmap_panel(hm: np.ndarray, scale: int = 4, *, source: str = "depth",
                    no_reference: bool = False) -> np.ndarray:
    """Display the selected sensor channels, with reference cues only when enabled."""
    if source == "rgb":
        height = _colormap(hm[0], hm[1])
        evidence = np.stack((hm[2], hm[3], np.zeros_like(hm[2])), -1)
        gap = np.full((hm.shape[1], 2, 3), 255, np.uint8)
        panel = np.concatenate((height[::-1], gap, evidence[::-1]), 1)
        if no_reference:
            luma = [np.repeat(hm[c, ::-1, :, None], 3, -1) for c in (4, 5)]
            lower = np.concatenate((luma[0], gap, luma[1]), 1)
            panel = np.concatenate((panel, np.full((2, panel.shape[1], 3), 255, np.uint8), lower), 0)
        return panel.repeat(scale, 0).repeat(scale, 1)
    hover, plan = hm[4].astype(np.float32) / 255, hm[5].astype(np.float32) / 255
    if no_reference:
        hover, plan = np.zeros_like(hover), np.zeros_like(plan)
    tiles = []
    for cam in range(2):
        rgb = _colormap(hm[2 * cam], hm[2 * cam + 1]).astype(np.float32)
        rgb = rgb * (1 - 0.6 * hover[..., None]) + 0.6 * hover[..., None] * np.array([255, 40, 40])
        rgb = rgb * (1 - 0.5 * plan[..., None]) + 0.5 * plan[..., None] * np.array([40, 230, 255])
        tiles.append(rgb[::-1].clip(0, 255).astype(np.uint8))
    gap = np.full((hm.shape[1], 2, 3), 255, np.uint8)
    panel = np.concatenate((tiles[0], gap, tiles[1]), 1)
    return panel.repeat(scale, 0).repeat(scale, 1)


def wrist_panel(wrist: np.ndarray, scale: int = 4) -> np.ndarray:
    return wrist.transpose(1, 2, 0).repeat(scale, 0).repeat(scale, 1)


# ------------------------------------------------------------------ player
class Player:
    def __init__(self, args):
        import viser
        from mjlab.viewer.viser.scene import MjlabViserScene

        import twocam_distill as td

        self.args, self.td = args, td
        self.run, cfg = resolve_run(args)
        self.local_dir = args.run_dir or PAS / RIG_REL / self.run
        self.checkpoints = list_checkpoints(self.run, self.local_dir, remote=args.run_dir is None)
        if not self.checkpoints:
            raise SystemExit(f"No model_*.pt / plate_checkpoint_*.pt for run {self.run!r}")
        chosen = args.checkpoint or self.checkpoints[-1]
        if chosen.isdigit():
            chosen = next(c for c in self.checkpoints if _number(c) == int(chosen))
        ckpt = fetch(self.run, chosen, self.local_dir)
        self.kind = "teacher" if chosen.startswith("plate_checkpoint") else "student"

        rig = (cfg.get("train_cfg") or {}).get("rig") or {}
        self.rig = rig
        saved = torch.load(ckpt, map_location="cpu", weights_only=False) if self.kind == "student" else {}
        contract = td.checkpoint_observation_config(saved, {
            **rig, "heightmap_source": args.heightmap_source or rig.get("heightmap_source", "depth")})
        contract["no_reference"] |= args.no_reference
        timing = td.checkpoint_teacher_config(saved, rig)
        teacher = ckpt if self.kind == "teacher" else (
            args.teacher_checkpoint or local_path(rig.get("teacher_checkpoint")) or td.DEFAULT_TEACHER)
        self.hidden = int(rig.get("hidden", args.hidden))
        # The teacher verifies its bank's checksum: default to the run's bank (e.g. bank_wide) when it is local.
        run_bank = local_path(rig.get("references"))
        references = args.references or (run_bank if run_bank and run_bank.exists() else td.RIG / "bank/references.npz")
        env_args = argparse.Namespace(
            scene=args.scene, references=Path(references), teacher_checkpoint=Path(teacher), device=args.device,
            camera_every=contract["camera_every"], hidden=self.hidden, frame0_probability=None,
            no_reference=contract["no_reference"], heightmap_source=contract["heightmap_source"],
            progress_clock=contract["progress_clock"],
            offset_starts=str((saved.get("infos") or {}).get("offset_starts", rig.get("offset_starts", False))).lower() == "true",
            teacher_timing=timing["teacher_timing"], teacher_max_seconds=timing["teacher_max_seconds"],
            teacher_lift_lead=timing.get("teacher_lift_lead", False),
            seed=args.seed,
            # Progress-indexed reference (stage 2): use the run's settings so the viewer matches training.
            progress_window=int(rig.get("progress_window", 0)),
            progress_prior=float(rig.get("progress_prior", 0.02)),
            max_lag_frames=int(rig.get("max_lag_frames", 200)))
        print(f"run {self.run} ({self.kind}), checkpoint {chosen}, teacher {teacher}", flush=True)
        self.env = td.VisionDistillEnv(env_args, args.num_envs, "eval", evaluation=True, seed=args.seed)
        self.sim = self.env.physics.sim
        self.student = None
        if self.kind == "student":
            self.student = td.VisionStudent(self.env.get_observations(), hidden=self.hidden,
                                           no_reference=self.env.no_reference,
                                           heightmap_source=self.env.heightmap_source,
                                           progress_clock=self.env.progress_clock is not None).to(args.device).eval()
            self._load_student(ckpt)
        self.driver = self.kind
        self.checkpoint = chosen
        self.seed = args.seed
        self.speed = 1.0
        self.paused = False
        self.restart_requested = True
        self.lock = threading.Lock()

        self.server = viser.ViserServer(host=args.host, port=args.port, label="duplo rig")
        self.scene = MjlabViserScene(self.server, self.sim.mj_model, args.num_envs, sim_model=self.sim.model,
                                     expanded_fields=self.sim.expanded_fields)
        self.scene.debug_visualization_enabled = True
        # All held-out worlds share one origin: draw only the selected one unless asked.
        self.scene.show_only_selected = not args.overlay_envs
        self._gui()
        # Push the scene to the viewer every few physics substeps (smooth motion).
        self._substeps = 0
        self._next_frame = time.perf_counter()
        original_step = self.env.physics.step

        def step(ctrl, force=None):
            original_step(ctrl, force)
            self._substeps += 1
            if self._substeps % SUBSTEPS_PER_FRAME == 0:
                self._show_frame()

        self.env.physics.step = step

    def _load_student(self, path: Path) -> None:
        saved = torch.load(path, map_location=self.args.device, weights_only=False)
        contract = self.td.checkpoint_observation_config(saved, {
            **self.rig, "heightmap_source": self.args.heightmap_source or self.rig.get("heightmap_source", "depth")})
        if contract["heightmap_source"] != self.env.heightmap_source:
            raise ValueError("Checkpoint uses another camera source; start the viewer with --checkpoint " + path.name)
        if contract["progress_clock"] != (self.env.progress_clock is not None):
            raise ValueError("Checkpoint uses another clock input; start the viewer with --checkpoint " + path.name)
        self.env.no_reference = self.student.no_reference = contract["no_reference"] or self.args.no_reference
        self.student.heightmap_source = self.env.heightmap_source
        self.env.camera_every = contract["camera_every"]
        self.env.plan_drop = 1.0 if self.env.no_reference else 0.0
        state = saved.get("student_state_dict") or saved.get("actor_state_dict")
        if state is None:
            raise SystemExit(f"{path} has neither student_state_dict nor actor_state_dict")
        missing, unexpected = self.student.load_weights(state, strict=False)
        if missing:
            raise SystemExit(f"{path}: missing student weights {missing[:5]}")
        if unexpected:
            print(f"(ignoring non-student weights: {unexpected[:5]})", flush=True)

    def _load_checkpoint(self, name: str) -> None:
        from mjlab.tasks.duplo_grasp.plate_run import load_checkpoint, load_plate_actor

        path = fetch(self.run, name, self.local_dir)
        if self.kind == "student":
            self._load_student(path)
        else:
            saved = load_checkpoint(path, self.env.inner.cfg, self.td.sha256(self.args.references))
            load_plate_actor(self.env.teacher, saved)
        self.checkpoint = name
        self.restart_requested = True

    # -------------------------------------------------------------- gui
    def _gui(self) -> None:
        gui = self.server.gui
        with gui.add_folder("Run"):
            self.info = gui.add_markdown("")
            pause = gui.add_button("Pause")
            restart = gui.add_button("Restart episodes")
            new_seed = gui.add_button("New starts (next seed)")
            speed = gui.add_slider("Speed", min=0.1, max=4.0, step=0.1, initial_value=1.0)
            drivers = ["student", "teacher"] if self.kind == "student" else ["teacher"]
            driver = gui.add_dropdown("Driver", drivers, initial_value=self.kind)
            ckpt = gui.add_dropdown("Checkpoint", self.checkpoints, initial_value=self.checkpoint
                                    if self.checkpoint in self.checkpoints else self.checkpoints[-1])

        @pause.on_click
        def _(_):
            self.paused = not self.paused
            pause.label = "Play" if self.paused else "Pause"

        @restart.on_click
        def _(_):
            self.restart_requested = True

        @new_seed.on_click
        def _(_):
            self.seed += 1
            self.restart_requested = True

        @speed.on_update
        def _(_):
            self.speed = float(speed.value)

        @driver.on_update
        def _(_):
            self.driver = driver.value
            self.restart_requested = True

        @ckpt.on_update
        def _(_):
            with self.lock:
                self._load_checkpoint(ckpt.value)

        with gui.add_folder("Episode"):
            self.status = gui.add_markdown("")
        with gui.add_folder("Student inputs"):
            self.hm_info = gui.add_markdown("")
            self.hm_image = gui.add_image(np.zeros((256, 514, 3), np.uint8), format="png")
            gui.add_markdown("Wrist RGB")
            self.wrist_image = gui.add_image(np.zeros((192, 256, 3), np.uint8), format="png")
        self.scene.create_scene_gui(camera_distance=0.9, camera_azimuth=135.0, camera_elevation=35.0)
        self.scene.create_overlay_gui()

    def _show_frame(self) -> None:
        env, i = self.env.inner, int(self.scene.env_idx)
        self.scene.clear()
        ref = env.refs.qpos[env.clip[i], env.frame[i], 6:9]
        self.scene.add_sphere(ref, 0.012, (0.1, 0.9, 0.2, 0.45))
        self.scene.add_sphere(self.env.physics.brick_xyz[i], 0.008, (0.95, 0.2, 0.2, 0.8))
        with self.server.atomic():
            self.scene.update(self.sim.data, env_idx=i)
        self.server.flush()
        # Real-time pacing (best effort: policy + cameras may be slower than real time).
        self._next_frame += SUBSTEPS_PER_FRAME * float(self.sim.mj_model.opt.timestep) / self.speed
        delay = self._next_frame - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            self._next_frame = time.perf_counter()

    def _panels(self, obs, metrics, done_seen, success, failed) -> None:
        env, i = self.env.inner, int(self.scene.env_idx)
        self.hm_image.image = heightmap_panel(obs["heightmap"][i].cpu().numpy(), source=self.env.heightmap_source,
                                              no_reference=self.env.no_reference)
        if self.env.heightmap_source == "rgb":
            self.hm_info.content = ("RGB stereo map: height (0–160 mm), seen | confidence (red), "
                                    "provisional foreground (green)" +
                                    ("; below: top luma | side luma" if self.env.no_reference else ""))
        else:
            self.hm_info.content = "Depth maps: cam_high height/seen | cam_low height/seen"
        self.hm_info.content += (". Sensor-only actor; reference slots are zero." if self.env.no_reference
                                 else ". Red = hover cue, cyan = plan cue.")
        self.wrist_image.image = wrist_panel(obs["wrist"][i].cpu().numpy())
        n = self.env.num_envs
        state = "complete" if bool(success[i]) else "failed" if bool(failed[i]) else "running"
        frame, terminal = int(env.frame[i]), int(env.refs.terminal[env.clip[i]])
        self.status.content = (
            f"**env {i}**: clip {int(env.clip[i])}, frame {frame}/{terminal} — **{state}**  \n"
            f"position error {float(metrics['position_error_m'][i]) * 1000:.1f} mm, "
            f"rotation error {np.degrees(float(metrics['rotation_error_rad'][i])):.1f}°  \n"
            f"batch: {int(success.sum())} complete, {int(failed.sum())} failed, "
            f"{n - int(done_seen.sum())} running of {n}")
        self.info.content = (f"**{self.run}** ({self.kind})  \ncheckpoint `{self.checkpoint}`  \n"
                             f"driver **{self.driver}**, seed {self.seed}  \n"
                             f"camera **{self.env.heightmap_source}**, no reference **{self.env.no_reference}**")

    # -------------------------------------------------------------- loop
    def loop(self) -> None:
        print(f"viewer: http://localhost:{self.args.port}", flush=True)
        n = self.env.num_envs
        while True:
            with self.lock:
                if self.restart_requested:
                    self.restart_requested = False
                    self.env.reset_cases(torch.arange(n, device=self.env.device) + self.args.case_offset, self.seed)
                    obs = self.env.get_observations()
                    if self.student is not None:
                        self.student.reset()
                    success = torch.zeros(n, dtype=torch.bool, device=self.env.device)
                    failed = torch.zeros_like(success)
                    finished_at = None
                    self._next_frame = time.perf_counter()
                if self.paused:
                    self.scene.update(self.sim.data, env_idx=int(self.scene.env_idx))
                else:
                    with torch.inference_mode():
                        actions = obs["teacher"] if self.driver == "teacher" else self.student(obs)
                    obs, _, _, extras = self.env.step(actions)
                    metrics = extras["task_metrics"]
                    success |= metrics["complete"]
                    failed |= metrics["failure"] & ~success
                    self._panels(obs, metrics, success | failed | self.env.inner.finished, success, failed)
                    if bool(self.env.inner.finished.all()):
                        finished_at = finished_at or time.perf_counter()
                        if time.perf_counter() - finished_at > 3.0:  # hold the final frame, then next starts
                            self.seed += 1
                            self.restart_requested = True
            if self.paused:
                time.sleep(0.05)


def main() -> None:
    sys.modules.setdefault("twocam_distill", __import__("twocam_distill"))
    import twocam_distill as td

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wandb-run-path", help="entity/project/run_id, or just the run id")
    source.add_argument("--run-dir", type=Path, help="Local run directory with checkpoints")
    parser.add_argument("--checkpoint", help="File name or number (default: newest)")
    parser.add_argument("--teacher-checkpoint", type=Path, help="Teacher for student runs (default: the run's)")
    parser.add_argument("--scene", type=Path, default=td.RIG / "plate_scene.xml")
    parser.add_argument("--references", type=Path, help="Reference bank (default: the run's, else bank/references.npz)")
    parser.add_argument("--num-envs", type=int, default=48, help="Held-out starts run in parallel (env slider picks one)")
    parser.add_argument("--overlay-envs", action="store_true", help="Draw all worlds on top of each other")
    parser.add_argument("--case-offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=731, help="Held-out start seed (training evals use 731)")
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--heightmap-source", choices=("depth", "rgb"),
                        help="Camera source for unstamped checkpoints (default: depth; saved source takes priority)")
    parser.add_argument("--no-reference", action="store_true", help="Force sensor-only student observations")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    Player(args).loop()


if __name__ == "__main__":
    main()
