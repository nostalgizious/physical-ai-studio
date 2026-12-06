# SO-101 six-face inspection

The VLA hands a loose 2×2 DUPLO to the inspection controller from an open approach above the table. The controller grasps it, turns four faces toward one fixed camera, sets it down, regrips the other pair of faces, then reseats and lifts it into a stopped, closed-jaw hover. The VLA owns the subsequent acceptance/rejection decision, placement and release. The simulated station is (235, 0, 125) mm in the robot base frame. The target has studs up and local +X facing robot right. An unmarked square brick has four equivalent lateral orientations. Absolute yaw on the physical rig would need a visible distinguishing feature or a known incoming orientation.

This extends the neighboring Claude Fable research in `../research_notes/SO101 LEGO defect sorting VLA approaches`, especially `hybrid_vla_trajectory.md` and `defect_inspection_lighting.md`. It implements the known inspection motion as a separate skill and preserves the high-resolution inspection crops for a downstream defect detector. Defect classification and bin placement belong downstream of this experiment.

## What ran

- The trajectory generator produced 100 independently certified 42.7 s upright references, split by placement into 80 train and 20 evaluation clips. Each has three acquired grasps and two supported releases. Actual jaw and table contact drives the free brick. The experiment also includes complete 54.8 s side-start policy references and longer source traces retaining the first miss and explicit retry where applicable.
- Three privileged residual PPO runs each used 4,096 mjlab worlds, native dex-tracking survival sampling and 24 decisions per world per update. The first used 120 updates. The wider-randomization teacher used 160 updates and a geometric correction from the fingertip Jacobian during acquisition. The mixed upright/side teacher used 180 updates over 92 train placements. PPO explores in physics. The camera distillation stage later supervises the student on a frozen teacher's actual actions.
- Zero residual replays the nominal joint program. In the ordinary upright evaluation it completed 183/320 disturbed full inspections versus 319/320 for the first PPO teacher. On a separate wider test (±4 mm X, ±12 mm Y, ±35% mass, 15–60 mN horizontal pulse), the scores were 126/320 scripted, 236/320 geometric feedback, 256/320 first PPO, and 304/320 feedback PPO. All four completed the 20 nominal placements. The geometry-plus-PPO checkpoint was selected on separate training-placement trajectories before that comparison.
- In the mixed evaluation the teacher completed 200/200 disturbed upright and 35/40 disturbed side-start inspections, plus all 24 nominal cases. The script completed 100/200 and 20/40 respectively. The side policy test covers an initial support on local +X with the studs pointing roughly along world −X. Separate CPU trajectories physically reoriented all four lateral starts, two per direction. Four studs-down tests in that corpus ended with the part supported and an unsuccessful normalization.

`artifacts/duplo_inspection/multiview/` holds the reference banks, sampled physics conditions, training logs and checkpoints. `evaluation/`, `stress/`, and `mixed/evaluation/` hold independent per-trial `full_task_eval.json` results. `mixed/evaluation/example/` contains a continuous side-start video, six full-resolution stills and the VLA handoff payload with the final gripper command. The shareable run summary is in `artifacts/duplo_inspection/multiview/RESULTS.md`.

## Cameras and evidence

The original `scene.xml` uses the calibrated SO-101 follower profile, a free 3 g brick with a box and four collidable studs, and one fixed inspection camera on robot right (world −Y). Its visible mesh includes hollow studs, the underside and its central tube. The contact model covers external gripping and table contact. It approximates internal cavity contact, clutch forces, friction and motor response. The part mesh attribution and license are in `assets/LDRAW-LICENSE.txt`. [LDraw DUPLO part 3437](https://library.ldraw.org/parts/6083)

The derived `artifacts/duplo_inspection/sensors/scene_sensors.xml` adds the second fixed right-side depth camera and a monocular RGB camera on the gripper bracket. The camera student takes two 48×64 metric depth frames, invalid-depth masks, 16 wrist contour features from 64×64 RGB, and measured robot joints, velocity, previous residual, nominal command, phase and time. The scalar joint correction is predicted for each of six actuators at 12.5 Hz. The example camera cadence is 6.25 Hz. The low-level setpoints run at 200 Hz. The cameras used by the policy and the 640×480 anomaly images have separate roles. The fixed inspection camera alone supplies the six detector inputs.

The wrist encoder uses connected red chroma, fills highlights and holes, and measures contour geometry and confidence. It is calibrated for a red brick and a yellow arm. The corruption profiles include exposure changes, RGB highlight streaks, structured depth holes, depth-edge errors and correlated sensor loss. `--glossy-render` also changes the visual material and adds two oblique lights so reflections change with the physical pose. External depth is calibrated in metres with invalid pixels set to NaN. Hardware integration should use registered color/depth images at the primary camera, synchronized capture timestamps, calibrated camera poses and robot joint measurements in the trained order. On real parts, compare recorded reflection and invalid-depth fractions to the supplied samples. Oblique glare can produce incorrect depth. Cross-polarized visible illumination is an option for reducing hotspots on the inspection images. [RealSense optical filters](https://dev.realsenseai.com/docs/optical-filters-for-intel-realsense-depth-cameras-d400/), [Edmund Optics on polarization](https://www.edmundoptics.com/knowledge-center/application-notes/optics/introduction-to-polarization)

The independent physics scorer requires an unobstructed projection of at least 70% of the sampled face and 250 effective pixels, a normal-to-camera cosine of at least 0.55, and a stable exposure of at least 0.24 s during an airborne bilateral grip. It checks six distinct local face normals, images acquired across grasps, at least two supported releases followed by lifts, and the final 0.48 s of the hover. Final position error must stay within 25 mm and orientation error within 20°. It also checks joint speed, linear/angular speed, bilateral contact, clearance and drift. An underside exposure covers the cavity opening. Detecting an interior defect requires separate camera and anomaly-model validation.

The live controller checks color and registered depth at the jaws before saving each photo. For cropping, it includes adjacent red studs and the projected volume of a 2×2 brick around the encoder-measured jaw midpoint. This keeps shadowed faces and isolated stud rows at the original camera resolution. After each simulated session, a separate audit checks the intended face at the exact shutter time, requires the crop to contain at least 98% of the visible brick pixels, and allows at most 15% of those pixels to be white-clipped. Each `session_eval.json` records the controller's handoff and the independent audit separately.

## Train and repeat

Run from the Studio root. The following selects the local CUDA environment used for the experiment. Its mjlab dependencies include MuJoCo 3.10, MuJoCo Warp, PyTorch and RSL-RL. The reference generator used CPU MuJoCo 3.16 plus NumPy, SciPy and defusedxml. Pillow and imageio-ffmpeg render the stills and videos. The generated XML uses relative asset paths. Keep the Studio tree, `rollouts/assets` and `examples/duplo_inspection/assets` in their existing relative locations.

```bash
D=examples/duplo_inspection
A=artifacts/duplo_inspection
M=$A/multiview
export PYTHONPATH="$PWD/../mjlab/src:$PWD/$D"
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mj=(uv run --no-project --python /home/ferdinand/Coding/MjlabWM/.venv/bin/python python)
ref=(uv run --no-project --python /tmp/duplo-test-env/bin/python python)

"${ref[@]}" "$D/multiview_scene.py" --robot "$A/rollouts/so101.xml" --output "$M/scene.xml"
"${ref[@]}" "$D/multiview_data.py" --scene "$M/scene.xml" --output /tmp/inspection-upright --trials 100 --workers 6 --seed 49131
"${ref[@]}" "$D/side_pick.py" --scene "$M/scene.xml" --output /tmp/inspection-side --episodes 36 --long-episodes 16 --seed 81173 --workers 6
"${ref[@]}" "$D/inspection_bank.py" --upright /tmp/inspection-upright/references.npz \
  --side /tmp/inspection-side/references.npz --output /tmp/inspection-mixed/references.npz
```

Each mixed reference starts at the successful, authorized attempt. The original hard-start archives keep the preceding miss, physical recovery, explicit request, observation and all applied targets. The native survival sampler can reset a training world to a state within a measured clip. Full-start evaluation begins above a supported, free block and controls it continuously through the terminal hover.

```bash
"${mj[@]}" -m mjlab.tasks.duplo_grasp.multiview_run train --scene "$M/scene.xml" --references "$M/mixed/references.npz" \
  --num-envs 4096 --steps 24 --updates 180 --save-every 30 --seed 1139 --frame0-probability .55 \
  --spawn-x-m .003 --spawn-y-m .008 --mass-variation .30 --push-max-n .05 --hold-dwell-decisions 3 --output /tmp/inspection-ppo
"${mj[@]}" -m mjlab.tasks.duplo_grasp.multiview_run eval --scene "$M/scene.xml" --references "$M/mixed/references.npz" \
  --checkpoint "$M/mixed/ppo/multiview_checkpoint_000180.pt" --num-envs 264 --record-limit 264 --seed 87031 --output /tmp/inspection-eval
"${ref[@]}" "$D/multiview_evaluate.py" --scene "$M/scene.xml" --references "$M/mixed/references.npz" \
  --rollouts /tmp/inspection-eval/{zero,ppo}_trajectories.npz --output /tmp/inspection-eval --workers 6 --evidence --evidence-family side_pos_x
```

`student_distill.py collect` labels real simulated trajectories with the frozen deterministic PPO. The DAgger option executes the student and asks the teacher for its action on each visited state. Both stages record compact image encodings. `fit` keeps all frames and disturbances from each original placement in one split, trains a clean student and a reflection-augmented student, and saves the best validation epoch of each. `eval` runs teacher and students from identical measured starts with identical mass, placement and force schedules. It exports measured state and sensor health for the independent scorer. Blackout evaluation reports uninterrupted movement separately from handoff eligibility. `session_replay.py` tests the physical pause/hold/resume behavior.

```bash
"${mj[@]}" "$D/student_distill.py" collect --trials 160 --batch-size 80 --seed 58713 --output /tmp/inspection-labels
"${mj[@]}" "$D/student_distill.py" fit --datasets /tmp/inspection-labels/dataset.npz --epochs 72 --output /tmp/inspection-students
"${mj[@]}" "$D/student_distill.py" collect --trials 80 --case-offset 160 --batch-size 80 --seed 190447 \
  --student-checkpoint /tmp/inspection-students/student_reflection.pt --profile reflection --teacher-mix 0 --output /tmp/inspection-dagger
"${mj[@]}" "$D/student_distill.py" fit --datasets /tmp/inspection-labels/dataset.npz /tmp/inspection-dagger/dataset.npz \
  --epochs 72 --output /tmp/inspection-refit
"${mj[@]}" "$D/student_distill.py" eval --student-checkpoints /tmp/inspection-refit/student_reflection.pt --trials 80 --batch-size 80 \
  --seed 76101 --profile reflection --output /tmp/camera-comparison --score
```

Use the matching `--references` and `--teacher-checkpoint` for the mixed bank or wide-randomization teacher. Checkpoints include the reference identity and actuator limits. The physical sorting driver's motor and angle calibration must match the simulator before real-arm deployment.

The mixed command below reproduces the student trained on physically shiny, student-driven trajectories. Its stationary inspection holds support fresh exposures under alternate lights.

```bash
mixed=(--scene "$M/scene.xml" --references "$M/mixed/references.npz" --teacher-checkpoint "$M/mixed/ppo/multiview_checkpoint_000180.pt")
"${mj[@]}" "$D/student_distill.py" collect "${mixed[@]}" --seed 41932 --trials 184 --batch-size 92 --output /tmp/mixed-labels
"${mj[@]}" "$D/student_distill.py" fit --datasets /tmp/mixed-labels/dataset.npz --epochs 72 --output /tmp/mixed-initial
"${mj[@]}" "$D/student_distill.py" collect "${mixed[@]}" --student-checkpoint /tmp/mixed-initial/student_reflection.pt \
  --case-offset 184 --trials 92 --batch-size 92 --seed 457761 --teacher-mix 0 --profile reflection --glossy-render \
  --record-severe --output /tmp/mixed-dagger
"${mj[@]}" "$D/student_distill.py" fit --datasets /tmp/mixed-labels/dataset.npz /tmp/mixed-dagger/dataset.npz \
  --epochs 100 --train-profiles robust --output /tmp/mixed-robust
"${mj[@]}" "$D/student_distill.py" eval "${mixed[@]}" --student-checkpoints /tmp/mixed-robust/student_robust.pt \
  --student-names robust --trials 120 --batch-size 120 --seed 48217 --profile severe --glossy-render --score --output /tmp/mixed-score
```

The reference tools need CPU MuJoCo 3.16. A portable invocation is `uv run --no-project --python 3.12 --with mujoco==3.16.0 --with scipy --with numpy --with pillow --with imageio-ffmpeg --with defusedxml python`. For CUDA, the sibling mjlab project provides MuJoCo 3.10, MuJoCo Warp, RSL-RL and its PyTorch dependencies. The recorded runs used PyTorch 2.11.0+cu128, MuJoCo Warp 3.10.0.3, Warp 1.18.0 and RSL-RL 5.4.0.

## VLA handoff and retry

`inspection_session.py` selects a training command program from a measured approach or calibrated tabletop depth localization. The actor API takes only image features, robot encoders and commanded program state. `InspectionSession.tick` produces the per-step actuator targets. Two good sensor packets start/resume the motion. A sustained camera loss freezes the reference clock and repeats the current servo targets, including the jaw. `ViewRecorder` checks stationary, well-exposed crops and measured depth near the jaws. A missed exposure extends that pose for a new frame. A failed lift stops the inspection for recovery. On completion the controller physically holds for VLA takeover.

`vision_grasp.py` trains a camera-only grasp verifier on independent hard-start episodes. `grasp_retry.py` provides the simulator's force-bearing reference protocol. The VLA receives `failed_grasp`, `observe_again`, or a confirmed lift. A supported, settled, open-jaw recovery can offer `retry_available`. A new `retry_grasp` request must carry a unique `request_id` and the current `attempt_id`. A second failed lift can exhaust the configured attempt budget. No failure commands a drop or chooses a bin.

```bash
"${mj[@]}" "$D/session_replay.py" --scene "$M/scene.xml" --sensor-scene "$A/sensors/scene_sensors.xml" \
  --student "$M/student/models/student_reflection.pt" --references "$M/references.npz" \
  --cases 5 --scenario glare_burst --output /tmp/inspection-recapture
```

The measured hard-start corpus and explicit retry events are in `multiview/challenging_starts/`. The sensor verifier's training and disjoint test packets, weights and per-window outcomes are in `multiview/vision_retry/`. The external-camera pregrasp estimator's calibration and separate test errors are in `sensors/tabletop_calibration.json`. The simulator exposes jaw forces for scoring. An optical estimate of retention can be wrong for a part snagged on one jaw.

### Camera-only handoff

`approach_vision.py` learns three responses from a tabletop-centered height map from each depth camera and the wrist contour. It selects the upright program, selects the demonstrated sideways program when the studs point toward world −X, or requests repositioning. Inadequate or conflicting views return `observe_again`. The selector requires two consistent camera packets. The evaluator alone knows the initial support face.

```bash
"${mj[@]}" "$D/approach_vision.py" --physics-scene "$M/scene.xml" --sensor-scene "$A/sensors/scene_sensors.xml" \
  --glossy-scene "$A/sensors/glossy/scene_sensors.xml" --calibration "$A/sensors/tabletop_calibration.json" \
  --references "$M/mixed/references.npz" --output /tmp/approach-optics
"${mj[@]}" "$D/session_replay.py" --scene "$M/scene.xml" --sensor-scene "$A/sensors/glossy/scene_sensors.xml" \
  --references "$M/mixed/references.npz" --student "$M/mixed/student/robust/student_robust.pt" \
  --approach-classifier "$M/mixed/approach/approach.pt" --start-family side_pos_x --cases 4 --scenario severe \
  --alternate-light --bracket-rgb --retake-approach --output /tmp/camera-only-inspection
```

With the classifier enabled, `--start-family` selects the simulation test fixtures. Only camera packets determine the program invoked. Add `--challenge-start studs_down` to exercise the pregrasp refusal and reposition response. The VLA can also supply a program when it has an independent observation of the initial orientation.

With `--retake-approach`, eight inconclusive camera packets keep the arm at its open approach for up to eight further exposures under diffuse light. A confident reposition request returns immediately. On the same 28 held-out severe-glare trials, the extra observations increased complete, camera-selected inspections from 20 to 24. All 96 unsupported starts in a separate severe-glare test requested repositioning, and all 12 full blackouts waited.

To reproduce the recorded demonstration, use the camera-only command above with `--seed 64137 --cases 1 --record-demo`. It writes `inspection.mp4`, the six full frames and crops, the exact actuator sequence in `trajectory.npz`, and `replay_audit.json`. The archive includes its initial MuJoCo integration state, mass scale and substep offsets. The audit reloads the scene, executes the saved controls, and checks each chosen crop against the visible brick silhouette and intended face. The precomputed demonstration is in `artifacts/duplo_inspection/multiview/demo/`.

For acquisition on a camera rig, feed the two calibrated 48×64 axial-depth maps in metres and the 64×64 wrist RGB frame to `ApproachVision.update` and `InspectionSession.observe`. Keep the high-resolution primary RGB registered to the primary depth view. `inspection_images.capture_view` takes a camera callback with a diffuse-light switch and relative exposure gain. It acquires a new image at each requested setting, checks the crop against metric depth near the measured jaws and passes it to `ViewRecorder`. The auxiliary camera supplies corroborating projected points when primary depth is missing. The half- and quarter-exposure settings model gain before clipping. On hardware, hold the pose while capture settings take effect and timestamp each new frame. A saturated image supplies no missing detail for the detector.

Call `InspectionSession.tick` with measured joints and velocities, recorded face names, the current lift-verifier output and the observed hover confirmation. Apply its targets at 5 ms spacing. `holding_for_vla` requires all six accepted crops and a confirmed stopped hover. A reported failed lift latches a recovery request. A constrained live driver can use `visual_retry_replay.py` as a reference for supported recovery, explicit request deduplication and a fresh pregrasp estimate.

## Wide-bank camera-guided inspection

`twocam_staged_policy.py` controls the SO-101 from the approximate upright-brick handoff on the yellow plate. It estimates the target XY and the grasp angle from two fixed RGB views, computes a grasp using the SO-101 kinematics, and presents the brick to the inspection cameras. The placement detector consumes the wrist RGB, fixed-camera map and measured joints. It checks for three consecutive stable observations before allowing the jaws to open for a second grasp. The policy uses fixed move durations and receives no clip, reference trajectory or reference-phase clock.

The observation pipeline is shared with the Studio recording reader. `RGBHeightMap.from_rgb(top, side)` in `twocam_rgb_height.py` returns the six-channel plate map, and `twocam_deploy.wrist_tensor` converts a full wrist frame to the policy input. `StagedInspection.commands` accepts batches of those two tensors and proprioception beginning with six joint positions in radians and six velocities scaled by 0.3. Start the generator with the measured handoff, then send it fresh public observations each 80 ms. It yields desired joint positions. The benchmark limits the change from measured position and interpolates each command across 16 servo ticks. A runtime adapter must apply those same limits and the follower's calibrated limits.

From the Studio checkout, run the following with a Python environment containing the sibling mjlab checkout, MuJoCo Warp, PyTorch and RSL-RL.

```bash
export PYTHONPATH="examples/duplo_inspection:../mjlab/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
R=artifacts/duplo_inspection/twocam
S="$R/staged_inspection_dec06"
python examples/duplo_inspection/twocam_staged_inspection.py eval \
  --teacher-checkpoint "$R/teacher_wide_plate_v1/plate_checkpoint_001000.pt" \
  --view-goals "$S/view_goals.npy" --placement-goals "$S/placement_goals.npy" \
  --yaw-model "$S/jaw_orientation.ts" --support-gate "$S/placement_gate.ts" \
  --support-depths-mm 0 3 6 --post-pickup full --centered-release \
  --seed 224891 --cases 48 --case-indices "$S/setdown_holdout_indices.json" \
  --output /tmp/staged-setdown.json
```

The benchmark loads the wide bank and teacher for the mjlab environment and scores physical contact, camera visibility, support, reacquisition and final pose. On the 48 reserved layouts, 38 starts earned two physical side views and three reached the five-face upright handoff. Using a fixed forearm during opening completed zero handoffs on the same starts. `inspection_replay.mp4` shows the top, side and wrist feeds for clip 10250, which finished, and clip 80, which reached placement and kept its jaws closed. To reproduce the recording, add `--video /tmp/inspection.mp4 --video-clips 10250 80` to the command. Use `--no-centered-release` to run the fixed-forearm comparison.

Runtime inference requires the calibrated arm model, `visual_pickup_probe_dec06/handoff_localizer.ts`, the yaw and support detectors, and the two arrays of fitted joint goals. Add `--grasp-residual "$R/staged_grasp_residual_dec06/selected_residual.ts"` to test the separate bounded PPO pickup correction. The R2 recurrent student's PPO finetune uses `twocam_ppo.py` and mjlab's `MjlabDistillPpoRunner`. The bounded correction uses `twocam_grasp_residual_ppo.py` and `MjlabOnPolicyRunner`. Both use a privileged training critic and sensor-only actors.

The 16-update recurrent PPO pilot started from R2 checkpoint 275. Its validation-selected candidate and the distilled checkpoint both recorded zero early acquisitions and zero complete handoffs on the independent 16 nominal and 16 displaced starts. The exporter retained checkpoint 275. The separate bounded pickup correction and the staged pickup without that correction each retained the correct brick on 31 of 48 independent pickup trials. The staged evaluation command above uses the original camera-guided pickup.

To inspect the camera correction on a real frame, run `twocam_recorded_grasp_check.py` with the Studio recording zip, `--annotations "$R/rgb_height_replay/manual_targets.json"`, `--localizer "$R/visual_pickup_probe_dec06/handoff_localizer.ts"`, a JSON `--output` and an optional PNG `--figure`. Each test uses eight synthetic 20 mm offsets around a manually outlined brick. The output includes projections at two assumed heights and the original region for comparison. The experiment reports and recording overlay are in `artifacts/duplo_inspection/twocam/staged_inspection_dec06/`.

The `studio_openvino/{xy,yaw,support}` directories are Physical AI Studio single-pass model packages. `twocam_staged_openvino.StudioHead` calls `physicalai.inference.InferenceModel` on Intel CPU. The recorded-hover check below uses the Studio packages to estimate target XY and orientation, then computes pickup waypoints with static SO-101 kinematics. Run it in an environment with Studio Runtime, OpenVINO, MuJoCo and SciPy.

```bash
python examples/duplo_inspection/twocam_staged_shadow.py \
  --dataset ../experiment_setup_documentation/cad4bf20-4cae-440b-bf9c-4e9f39db9d5c.zip \
  --rig-config "$R/deployment/rig-5C94083107/rig.json" --scene "$R/plate_scene.xml" \
  --studio-heads "$S/studio_openvino" --view-goals "$S/view_goals.npy" \
  --check-bounded-ik --output /tmp/studio-inspection-handoffs.json
```

The replay treats the last frame of each of the 20 recorded hovers as a handoff. The inferred jaw centre lands inside the map in all 20. The planner returns 15 pickups. All 15 exceed the shoulder-lift range in the current rig configuration. Its stored shoulder references cover 0°, 45° and 90°, and the configuration marks calibration as unverified. A search within those limits reproduced both fingertip positions within 2 mm at all four waypoints for one of the 15 plans. With the planner's minimum 35 mm approach and lift, seven matched. Those are static reach checks. Establish the shoulder-lift mapping and usable range at the actual hover and pickup before attempting these trajectories on the arm.

## MotionDisco and FARO

`multiview_bridge.py` replays the same full scene and 8,540 actuator samples per upright clip with native MotionDisco schedule checks, the Shinka runner and FARO's discrete contact validators. `multiview/planner/bridge_report.json` records contact disagreements and numerical replay errors. The installed FARO trajectory optimizer assumes a leading free-flyer. This integration exercises its contact representation and validators for the fixed-base SO-101. The full motion is generated by the physical grasp planner and residual policy.
