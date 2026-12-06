# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run the camera-only command session in live MuJoCo, with missing or saturated images."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
from approach_vision import ApproachVision
from depth_geometry import DepthGeometry, JawKinematics
from face_visibility import FaceVisibility
from inspection_images import PHASE_FACES, ViewRecorder, capture_view
from inspection_sensors import InspectionSensors, augment
from inspection_session import CommandProgram, InspectionSession
from multiview_data import ContactGroups, certify
from PIL import Image, ImageDraw, ImageFont
from student_distill import digest, load_actor
from trajectory import STATION
from vision_grasp import VisualLiftCheck


@contextmanager
def diffuse_lights(rig: InspectionSensors, lights: list[int], *, enabled: bool) -> Iterator[None]:
    """Switch off the two direct lights only for the requested exposure."""
    if not enabled:
        yield
        return
    previous = rig.model.light_active[lights].copy()
    try:
        rig.model.light_active[lights] = 0
        yield
    finally:
        rig.model.light_active[lights] = previous


def inspection_photo(
    renderer: mujoco.Renderer,
    rig: InspectionSensors,
    options: mujoco.MjvOption,
    lamps: list[int],
    saturated: bool,
    diffuse: bool,
    exposure: float,
) -> np.ndarray:
    """Make a fresh primary exposure with gain applied to lighting before RGB clipping."""
    with diffuse_lights(rig, lamps, enabled=diffuse):
        renderer.update_scene(rig.data, camera="inspection", scene_option=options)
        if exposure != 1.0:
            for light in renderer.scene.lights[: renderer.scene.nlight]:
                light.ambient[:] *= exposure
                light.diffuse[:] *= exposure
                light.specular[:] *= exposure
        photo = renderer.render().copy()
    if saturated:
        photo.fill(255)
    return photo


def record_physics(history: dict, phase: str, model: mujoco.MjModel, data: mujoco.MjData, group: ContactGroups) -> None:
    """Record independent physics evidence after a command, outside the vision controller."""
    history["time"].append(float(data.time))
    history["qpos"].append(data.qpos.copy())
    history["qvel"].append(data.qvel.copy())
    history["phase"].append(phase)
    history["contacts"].append(group.read(model, data))


def verify_recorded_demo(scene: Path, capture: Path) -> dict:
    """Reload the scene and replay all recorded servo targets from the accepted approach."""
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    group = ContactGroups(model)
    with np.load(capture, allow_pickle=False) as archive:
        scale = float(archive["mass_scale"])
        brick = model.body("duplo_brick").id
        model.body_mass[brick] *= scale
        model.body_inertia[brick] *= scale
        mujoco.mj_setConst(model, data)
        mujoco.mj_setState(model, data, archive["initial_integration_state"], mujoco.mjtState.mjSTATE_INTEGRATION)
        controls, offsets = archive["actuator_targets_rad"], archive["substep_offsets"]
        phases, recorded = archive["phase"], archive["qpos"]
        if offsets[0] != 0 or offsets[-1] != len(controls) or len(offsets) != len(recorded):
            raise ValueError("Servo targets and observed trajectory have incompatible lengths")
        history = {
            "time": [data.time],
            "qpos": [data.qpos.copy()],
            "qvel": [data.qvel.copy()],
            "phase": [phases[0]],
            "contacts": [archive["contacts"][0]],
        }
        for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True), start=1):
            for target in controls[start:end]:
                data.ctrl[:] = target
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            record_physics(history, phases[i], model, data, group)
        qpos = np.asarray(history["qpos"])
        report = certify(model, *(np.asarray(history[key]) for key in ("time", "qpos", "qvel", "phase", "contacts")))
        return {
            "servo_targets": len(controls),
            "measured_states": len(qpos),
            "elapsed_from_approach_s": float(history["time"][-1] - history["time"][0]),
            "max_robot_joint_error_rad": float(np.abs(qpos[:, :6] - recorded[:, :6]).max()),
            "max_brick_center_error_m": float(np.linalg.norm(qpos[:, 6:9] - recorded[:, 6:9], axis=1).max()),
            "max_brick_quaternion_component_error": float(np.abs(qpos[:, 9:] - recorded[:, 9:]).max()),
            "contact_disagreements_after_first_command": int(
                np.any(np.asarray(history["contacts"])[1:] != archive["contacts"][1:], axis=1).sum()
            ),
            "ready_for_vla": report["ready_for_vla"],
            "faces": sorted(report["shots"]),
            "supported_regrasps": len(report["supported_regrasps"]),
            "hover": report["handoff"],
        }


def audit_captured_faces(
    model: mujoco.MjModel, recorder: ViewRecorder, history: dict, options: mujoco.MjvOption
) -> dict:
    """Grade the exact selected photos and crops with independent simulator geometry after the episode."""
    if not recorder.images:
        return {"faces": {}, "six_actual_exposures_pass": False}
    vision = FaceVisibility(model)
    data = mujoco.MjData(model)
    times = np.asarray(history["time"])
    brick = model.geom("duplo_visual").id
    measurements = {}
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        renderer.enable_segmentation_rendering()
        for face, crop in recorder.images.items():
            index = int(np.argmin(np.abs(times - crop.captured_at)))
            if abs(times[index] - crop.captured_at) > 1e-5 or crop.full_rgb is None:
                raise ValueError("A selected camera exposure is missing its synchronized pose or source frame")
            data.qpos[:] = history["qpos"][index]
            mujoco.mj_forward(model, data)
            optics = vision.measure(data)[face]
            renderer.update_scene(data, camera="inspection", scene_option=options)
            labels = renderer.render()
            visible = (labels[..., 0] == brick) & (labels[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
            x0, y0, x1, y1 = crop.box_xyxy
            pixels = int(visible.sum())
            inside = float(visible[y0:y1, x0:x1].sum() / max(pixels, 1))
            clipped = float((crop.full_rgb[visible].min(axis=-1) >= 225).mean()) if pixels else 1.0
            measurements[face] = {
                "captured_at_s": crop.captured_at,
                "visible_brick_px": pixels,
                "silhouette_inside_crop": inside,
                "visible_brick_clipped_fraction": clipped,
                "face_visible_fraction": optics.visible_fraction,
                "face_visible_px": optics.visible_pixels,
                "face_normal_dot": optics.normal_dot,
                "target_face_passes": bool(optics.passed),
                "accepted": bool(optics.passed and inside >= 0.98 and clipped <= 0.15),
            }
    return {
        "faces": measurements,
        "six_actual_exposures_pass": len(measurements) == 6 and all(x["accepted"] for x in measurements.values()),
    }


@contextmanager
def demo_video(path: Path | None, fps: float) -> Iterator:
    """Stream the actual camera feed without retaining full-resolution frames in memory."""
    if path is None:
        yield None
        return
    import imageio_ffmpeg

    writer = imageio_ffmpeg.write_frames(str(path), (960, 528), fps=fps, codec="libx264", pix_fmt_out="yuv420p")
    writer.send(None)
    try:
        yield writer
    finally:
        writer.close()


def demo_frame(
    rgb: np.ndarray, recorder: ViewRecorder, phase: str, mode: str, time: float, diffuse: bool, short_exposures: int
) -> Image.Image:
    """Show the camera exposure and the accepted measured crops from this trajectory."""
    panel = Image.new("RGB", (960, 528), "#16212a")
    panel.paste(Image.fromarray(rgb), (0, 0))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=16)
    for i, (face, label) in enumerate((
        ("+z", "Studs"),
        ("-z", "Underside"),
        ("+x", "Wall +X"),
        ("-x", "Wall -X"),
        ("+y", "Wall +Y"),
        ("-y", "Wall -Y"),
    )):
        x, y = 640 + (i % 2) * 160, (i // 2) * 160
        draw.text((x + 10, y + 8), label, font=font, fill="white")
        if face in recorder.images:
            crop = Image.fromarray(recorder.images[face].pixels)
            crop.thumbnail((148, 123), Image.Resampling.LANCZOS)
            panel.paste(crop, (x + (160 - crop.width) // 2, y + 31 + (123 - crop.height) // 2))
    status = mode.replace("_", " ")
    lighting = "diffuse" if diffuse else "direct"
    caption = f"{time:5.1f} s    {phase.replace('_', ' ')}    |    {status}    |    {len(recorder.images)}/6 photos"
    draw.text((11, 494), caption, font=font, fill="white")
    draw.text((653, 494), f"{lighting} light   {(0.5**short_exposures):g}x exposure", font=font, fill="white")
    return panel


def inspect(args: argparse.Namespace) -> None:
    """Run one continuous camera-controlled session from each requested held-out start."""
    actor, settings = load_actor(args.student, "cpu")
    if digest(args.references) != settings["bank_sha256"]:
        raise ValueError("Student weights and nominal motion bank must match")
    with np.load(args.references, allow_pickle=False) as source:
        eval_rows = np.flatnonzero(source["split"] == "eval")
        initial = source["qpos"][eval_rows, 0].copy()
        v0 = source["qvel"][eval_rows, 0].copy()
        families = source["start_family"][eval_rows] if "start_family" in source else np.full(len(eval_rows), "upright")
        ids = source["clip_ids"][eval_rows]
    eligible = np.flatnonzero(families == args.start_family) if args.start_family else np.arange(len(ids))
    if not len(eligible):
        raise ValueError(f"No held-out references for start family {args.start_family!r}")
    base_profile = args.scenario if args.scenario in ("clean", "severe", "blackout") else "reflection"
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    calibration = json.loads(args.calibration.read_text())
    geometry = DepthGeometry(calibration["camera_calibration"], calibration["tabletop_bias_xy_m"])
    jaw_geometry = JawKinematics(args.scene)
    verifier = VisualLiftCheck.load(args.verifier)
    with InspectionSensors(args.sensor_scene) as rig:
        lamp_ids = [
            mujoco.mj_name2id(rig.model, mujoco.mjtObj.mjOBJ_LIGHT, name)
            for name in ("oblique_inspection_light", "overhead_inspection_light")
        ]
        if args.alternate_light and min(lamp_ids) < 0:
            raise ValueError("Alternate illumination needs the two switchable lights in the glossy sensor scene")
        for k in range(args.cases):
            index = eligible[k % len(eligible)]
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, k]))
            model = mujoco.MjModel.from_xml_path(str(args.scene))
            mass = rng.uniform(0.75, 1.25)
            model.body_mass[model.body("duplo_brick").id] *= mass
            model.body_inertia[model.body("duplo_brick").id] *= mass
            d = mujoco.MjData(model)
            mujoco.mj_setConst(model, d)
            d.qpos[:], d.qvel[:] = initial[index], v0[index]
            truth_family = str(families[index])
            if args.challenge_start:
                from side_pick import initialize_start

                support = "studs_down" if args.challenge_start == "studs_down" else "side_pos_x"
                yaw = np.pi / 2 if args.challenge_start == "side_north" else 0.0
                initialize_start(model, support, initial[index, 6:8], yaw)
                d.qpos[6:], d.qvel[6:] = model.qpos0[6:], 0.0
                truth_family = args.challenge_start
            shift = rng.uniform([-0.002, -0.006], [0.002, 0.006])
            d.qpos[6:8] += shift
            d.ctrl[:] = d.qpos[:6]
            mujoco.mj_forward(model, d)
            group = ContactGroups(model)
            first_packet = augment(rig.capture(d.qpos), base_profile, args.seed + k, 0)
            measured_xy = geometry.on_table(first_packet["depth"])
            selected = args.start_family or "upright"
            start_packets = 0
            if args.approach_classifier:
                selector = ApproachVision.load(args.approach_classifier, geometry)
                for capture in range(16 if args.retake_approach else 8):
                    mujoco.mj_step(model, d, nstep=32)
                    with diffuse_lights(rig, lamp_ids, enabled=capture >= 8):
                        packet = augment(rig.capture(d.qpos), base_profile, args.seed + k, capture + 1)
                    start_packets += 1
                    selected = selector.update(packet, float(d.time))
                    if selected != "observe_again":
                        measured_xy = geometry.on_table(packet["depth"])
                        break
            if selected in ("request_reposition", "observe_again"):
                results.append({
                    "trial": k,
                    "heldout_placement": int(ids[index]),
                    "start_family": truth_family,
                    "selected_start_program": selected,
                    "start_packets": start_packets,
                    "duration_s": float(d.time),
                    "handoff": "withheld",
                    "simulated_task_certified": False,
                    "optical_crops": [],
                    "command_finished": False,
                    "mode_counts": {selected: 1},
                    "max_target_change_during_hold_rad": 0.0,
                    "bin_decision": None,
                })
                print(f"Case {k}: {selected} before descent", flush=True)
                continue
            plan = CommandProgram.from_approach(args.references, d.qpos[:6], selected, measured_xy)
            session = InspectionSession(actor, plan, settings["servo_config"], settings["sensor_every"], d.qpos[:6])
            recorder = ViewRecorder()
            options = mujoco.MjvOption()
            options.geomgroup[:] = [1, 1, 1, 0, 0, 1]
            options.sitegroup[:] = 0
            history = {field: [] for field in ("time", "qpos", "qvel", "phase", "contacts")}
            modes = Counter()
            view_samples = {}
            changes = []
            last_mode = None
            mode_started_at = 0.0
            outage = None
            terminal_at = None
            longest_hold_diff = 0.0
            alternate_frames = 0
            short_exposures = 0
            alternate_saved = False
            elapsed_budget = (len(plan.controls) * 0.02 + 30.0) if args.scenario != "blackout" else 2.0

            record_demo = args.record_demo and k == 0
            recorded_targets = []
            if record_demo:
                integration = mujoco.mjtState.mjSTATE_INTEGRATION
                initial_state = np.empty(mujoco.mj_stateSize(model, integration))
                mujoco.mj_getState(model, d, initial_state, integration)
            with (
                mujoco.Renderer(rig.model, height=480, width=640) as renderer,
                demo_video(args.output / "inspection.mp4" if record_demo else None, 1 / session.period) as video,
            ):
                record_physics(history, plan.phases[0], model, d, group)
                lift_monitor = VisualLiftCheck(verifier.model, threshold=verifier.threshold)
                lift_decision = "observe_again"
                hover_since = None
                hover_seen = False
                for step in range(int(elapsed_budget / session.period)):
                    t = float(d.time)
                    phase = str(plan.phases[session.frame])
                    exposure = None
                    previous_frame = session.frame
                    if (
                        outage is None
                        and phase == "view_top"
                        and args.scenario in ("glare_burst", "sensor_burst", "hold_blackout")
                    ):
                        outage = t
                    in_burst = outage is not None and t < outage + 1.6
                    lost = (
                        args.scenario == "blackout"
                        or (args.scenario == "sensor_burst" and in_burst)
                        or (args.scenario == "hold_blackout" and outage is not None)
                    )
                    actor_sample = step % settings["sensor_every"] == 0
                    if actor_sample or phase.startswith("lift_") or phase in PHASE_FACES or phase == "handoff":
                        profile = "blackout" if lost else base_profile
                        diffuse = args.alternate_light and last_mode == "await_lift_confirmation" and not lost
                        with diffuse_lights(rig, lamp_ids, enabled=diffuse):
                            raw = rig.capture(d.qpos)
                        packet = augment(raw, profile, args.seed + k, step + start_packets)
                    if actor_sample:
                        session.observe(packet, t)
                    if phase.startswith("lift_"):
                        lift_decision = lift_monitor.update(packet, t, "lift_check", d.qpos[5], d.qvel[5])
                    if phase in PHASE_FACES or phase == "handoff":
                        retaking = last_mode in ("retake_inspection_view", "await_hover_confirmation") and not lost
                        saturated = lost or (in_burst and args.scenario == "glare_burst")
                        midpoint = jaw_geometry.midpoint(d.qpos[:6])
                        exposure = capture_view(
                            partial(inspection_photo, renderer, rig, options, lamp_ids, saturated),
                            geometry,
                            packet["depth"],
                            midpoint,
                            diffuse=args.alternate_light and retaking,
                            bracket=args.bracket_rgb and retaking and not in_burst,
                        )
                        photo, original = exposure.selected, exposure.direct
                        crop, nearby = exposure.crop, exposure.at_gripper
                        alternate_frames += int(exposure.diffuse)
                        short_exposures += exposure.short_exposures
                        if phase in PHASE_FACES:
                            counts = view_samples.setdefault(phase, Counter())
                            counts[
                                "crop_missing" if crop is None else "near_jaw" if nearby else "depth_unconfirmed"
                            ] += 1
                            recorder.observe(phase, t, crop, d.qvel[:6], nearby)
                            if (
                                photo is not original
                                and nearby
                                and not alternate_saved
                                and not (args.output / "retake_diffuse.png").exists()
                                and PHASE_FACES[phase] in recorder.images
                            ):
                                bounds = crop.box_xyxy
                                Image.fromarray(original).crop(bounds).save(args.output / "retake_direct.png")
                                Image.fromarray(photo).crop(bounds).save(args.output / "retake_diffuse.png")
                                alternate_saved = True
                        else:
                            still = (
                                nearby
                                and np.linalg.norm(midpoint - STATION) < 0.035
                                and np.abs(d.qvel[:6]).max() < 0.20
                            )
                            hover_since = (t if hover_since is None else hover_since) if still else None
                            hover_seen = hover_since is not None and t - hover_since >= 0.48 - 1e-7
                    old_target = session.last_target.copy()
                    targets, mode = session.tick(
                        t,
                        d.qpos[:6].copy(),
                        d.qvel[:6].copy(),
                        set(recorder.images),
                        lift_decision,
                        hover_confirmed=hover_seen,
                    )
                    if mode != last_mode:
                        changes.append({"time_s": t, "mode": mode, "phase": phase})
                        last_mode = mode
                        mode_started_at = t
                    modes[mode] += 1
                    if video is not None:
                        if exposure is None:
                            rig.data.qpos[:] = d.qpos
                            mujoco.mj_forward(rig.model, rig.data)
                            rgb = inspection_photo(renderer, rig, options, lamp_ids, lost, False, 1.0)
                        else:
                            rgb = exposure.selected
                        panel = demo_frame(
                            rgb,
                            recorder,
                            phase,
                            mode,
                            t,
                            exposure.diffuse if exposure else False,
                            exposure.short_exposures if exposure else 0,
                        )
                        video.send(np.asarray(panel))
                        recorded_targets.append(targets.copy())
                    if mode != "inspection_active":
                        if session.frame != previous_frame:
                            raise ValueError("Hold advanced the inspection program")
                        longest_hold_diff = max(longest_hold_diff, float(np.max(np.abs(targets - old_target))))
                    for target in targets:
                        d.ctrl[:] = target
                        mujoco.mj_step(model, d)
                    mujoco.mj_forward(model, d)
                    record_physics(history, str(plan.phases[session.frame]), model, d, group)
                    if mode == "holding_for_vla":
                        terminal_at = t if terminal_at is None else terminal_at
                        if t - terminal_at >= 0.80:
                            break
                    else:
                        terminal_at = None
                    if args.scenario == "hold_blackout" and outage is not None and t - outage > 3.0:
                        break
                    if (
                        (mode == "retake_inspection_view" and t - mode_started_at >= 6.0)
                        or (mode == "await_lift_confirmation" and t - mode_started_at >= 2.4)
                        or mode == "request_grasp_recovery"
                    ):
                        break
            physical = certify(model, *(np.asarray(history[k]) for k in ("time", "qpos", "qvel", "phase", "contacts")))
            selected_photos = audit_captured_faces(rig.model, recorder, history, options)
            if record_demo and recorded_targets:
                panel.save(args.output / "inspection_views.jpg", quality=94)
                np.savez_compressed(
                    args.output / "trajectory.npz",
                    **{key: np.asarray(value) for key, value in history.items()},
                    actuator_targets_rad=np.concatenate(recorded_targets),
                    physics_timestep_s=model.opt.timestep,
                    substep_offsets=np.r_[0, np.cumsum([len(group) for group in recorded_targets])],
                    mass_scale=mass,
                    initial_shift_xy_m=shift,
                    training_program=plan.clip,
                    initial_integration_state=initial_state,
                )
                audit = verify_recorded_demo(args.scene, args.output / "trajectory.npz")
                audit["selected_photos"] = selected_photos
                (args.output / "replay_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
            row = {
                "trial": k,
                "heldout_placement": int(ids[index]),
                "command_training_clip": plan.clip,
                "tabletop_estimate_xy_m": None if measured_xy is None else measured_xy.tolist(),
                "start_family": truth_family,
                "selected_start_program": selected,
                "start_packets": start_packets,
                "mass_scale": mass,
                "shift_xy_m": shift.tolist(),
                "scenario": args.scenario,
                "alternate_light_exposures": alternate_frames,
                "short_rgb_exposures": short_exposures,
                "duration_s": float(d.time),
                "optical_crops": sorted(recorder.images),
                "accepted_images": {
                    face: {
                        "captured_at_s": crop.captured_at,
                        "box_xyxy": crop.box_xyxy,
                        "area_px": crop.area_px,
                        "clipped_fraction": crop.clipped_fraction,
                        "color_fraction": crop.color_fraction,
                        "lighting": "diffuse" if crop.diffuse else "direct",
                        "exposure_gain": crop.exposure_gain,
                    }
                    for face, crop in recorder.images.items()
                },
                "command_finished": terminal_at is not None,
                "simulated_motion_certified": physical["ready_for_vla"],
                "simulated_task_certified": physical["ready_for_vla"] and selected_photos["six_actual_exposures_pass"],
                "selected_photo_audit": selected_photos,
                "handoff": "ready_for_vla"
                if hover_seen and recorder.complete and terminal_at is not None
                else "withheld",
                "sensor_confirmed_hover": bool(hover_seen),
                "bin_decision": None,
                "max_target_change_during_hold_rad": longest_hold_diff,
                "mode_counts": dict(modes),
                "visual_samples_by_phase": view_samples,
                "mode_transitions": changes,
                "physical_evaluation": physical,
            }
            results.append(row)
            if k == 0:
                for face, crop in recorder.images.items():
                    Image.fromarray(crop.pixels).save(args.output / f"inspection_{face}.png")
                    if crop.full_rgb is not None:
                        Image.fromarray(crop.full_rgb).save(args.output / f"full_{face}.png")
            print(f"Case {k}: {row['handoff']}, {len(recorder.images)}/6 crops, {row['duration_s']:.2f} s", flush=True)
    (args.output / "session_eval.json").write_text(
        json.dumps(
            {
                "cases": results,
                "student": str(args.student),
                "scenario": args.scenario,
                "alternate_light_enabled": args.alternate_light,
                "short_exposure_enabled": args.bracket_rgb,
                "start_family_source": "optical classifier" if args.approach_classifier else "external command",
                "diffuse_pregrasp_retake_enabled": args.retake_approach,
                "seed": args.seed,
                "ready": sum(r["handoff"] == "ready_for_vla" for r in results),
                "false_ready": sum(
                    r["handoff"] == "ready_for_vla" and not r["simulated_task_certified"] for r in results
                ),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "sensor-scene", "references", "student", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--scenario",
        choices=("clean", "reflection", "severe", "sensor_burst", "glare_burst", "blackout", "hold_blackout"),
        required=True,
    )
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--start-family", help="Select a named supported orientation among the held-out starts")
    parser.add_argument(
        "--record-demo",
        action="store_true",
        help="Save the first controlled trajectory, its actual exposures and an annotated camera video",
    )
    parser.add_argument(
        "--approach-classifier", type=Path, help="Let camera packets select or withhold the acquisition program"
    )
    parser.add_argument(
        "--retake-approach",
        action="store_true",
        help="Hold the open approach for up to eight fresh packets in diffuse light if the first eight cannot decide",
    )
    parser.add_argument(
        "--challenge-start",
        choices=("studs_down", "side_east", "side_north"),
        help="Change only the evaluation fixture to an unsupported initial orientation",
    )
    parser.add_argument(
        "--alternate-light",
        action="store_true",
        help="Retake unusable primary views with the two directional glare lights switched off",
    )
    parser.add_argument(
        "--bracket-rgb",
        action="store_true",
        help="Request a new half- or quarter-exposure inspection photo if the nominal pixels cannot be verified",
    )
    parser.add_argument(
        "--calibration", type=Path, default=Path("artifacts/duplo_inspection/sensors/tabletop_calibration.json")
    )
    parser.add_argument(
        "--verifier", type=Path, default=Path("artifacts/duplo_inspection/multiview/vision_retry/grasp_verifier.pt")
    )
    parser.add_argument("--seed", type=int, default=24680)
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("--cases must be positive")
    if args.challenge_start and not args.approach_classifier:
        parser.error("--challenge-start needs --approach-classifier to test pregrasp camera decisions")
    if args.retake_approach and not (args.approach_classifier and args.alternate_light):
        parser.error("--retake-approach needs --approach-classifier and --alternate-light")
    inspect(args)
