# SO-101 pickup and inspection trajectories

The [presentation media](presentation/) include a direct camera student picking up a blue brick, a separate reference-assisted six-face inspection, and physical anomaly images. The simulator and recurrent training changes for this branch are in the [companion mjlab commit](https://github.com/Atarilab/mjlab/commit/c44d27b6a2c960ee83266070901c473d3e6b03a8). Check it out alongside Studio as `../mjlab` when running the simulation and training commands below.

For the reference-free RGB progress-clock student, the [SO-101 deployment guide](DEPLOY.md) covers checkpoint
selection, Physical AI Runtime/OpenVINO export, recorded replay, motor calibration, and live shadow control.

For **six-face inspection, privileged PPO, camera distillation and VLA retries**, see [Full inspection and camera distillation](INSPECTION.md). The camera-controlled sideways-start demonstration is in `artifacts/duplo_inspection/multiview/demo/inspection.mp4`. The same directory contains the trajectory and the six actual detector frames and crops.

## PPO after two-camera mixed-policy distillation

`twocam_ppo.py` fine-tunes students from `twocam_distill.py`. It reads the
camera and reference settings from the distilled checkpoint. It uses the local mjlab fork's `MjlabDistillPpoRunner` and
`DistillPPO`, following the tracking task's student fine-tune recipe in
`../mjlab/.claude/distillation.md`. The heightmap and wrist encoders, input
normalization, GRU and joint-delta head come from the distilled checkpoint. The
runner checks that its initial deterministic actions match the student exactly.
The frozen rig-v2 teacher supplies state-aligned absolute joint-target labels.
Only the student commands the 16 servo ticks in each 80 ms decision. The
teacher imitation coefficient decays to zero over the first 60 of 240 PPO
updates. The reference-free actor uses wrist RGB, the runtime RGB height map,
joint feedback and its previous command throughout training and deployment.
For a student distilled with `--progress-clock`, PPO also passes the 66 public
features computed from joint velocity, stillness and elapsed time since
handoff. Its frozen baseline, pickup refit, PPO updates and exported actor use
the same clock. Physical rewards and the teacher's measured-progress matcher
use no deadline for reaching individual poses.

From the Studio checkout, launch the December 6 fine-tune with the following command.

```bash
uvx modal run --detach examples/duplo_inspection/modal_train.py::finetune
```

Add `--wait` to submit while distillation is running. A CPU function waits for
`vision_student_rgb_noref_contact_h100_dec06/model_499.pt` and its matching
48-case final student evaluation. It checks their contents on the Modal volume
before requesting an H100. To inspect readiness, run
`uvx modal run examples/duplo_inspection/modal_train.py::finetune --preflight-only`.
The default output is
`duplo-artifacts:/duplo_inspection/twocam/vision_student_rgb_noref_contact_ppo_h100_dec06`.
Concurrent submissions for the same output share one launch reservation.
If Modal interrupts the reserved job, its next worker restores the same
checkpoint, optimizer, imitation schedule and completed validation batches.
Each interrupted simulator episode restarts from a physical reset.
For a pinned intermediate checkpoint, supply its path and iteration with
`--student-checkpoint` and `--expected-iteration`, choose a fresh `--output`,
and add `--intermediate`. This also accepts the checkpoints saved between
distillation evaluations. PPO measures the exact frozen source during paired
validation and records its SHA-256 in `run.json`.

The original bank uses 384 training worlds for 192 train clips. The wide bank
uses 2,048 training worlds for 961 train clips and reserves 236 clips for
evaluation. The native mjlab sampler keeps at least two resident worlds per
train clip. Every milestone episode begins
at the physical hover. mjlab applies randomized IK offsets of up to ±8 mm
along each lateral axis and ±18 mm vertically on the original bank. The wide
teacher uses ±20 mm and ±40 mm respectively. Brick placement, mass, five
bystanders and camera corruption also vary. The private critic receives simulator
state and evidence of already earned milestones. Its compatible hidden weights
come from the teacher. Before the first PPO update, the runner collects pickup
demonstrations on train layouts. It sends the teacher's six endpoint targets
through the same 16-tick interpolation used on the arm and retains episodes
with a held brick at least 20 mm above its start for three decisions. It fits
the student GRU and action head for 12 epochs with balanced moving and holding
samples. The camera encoders, input normalization and exploration scale stay fixed
during this fit. The runner keeps the change only if the student achieves more
clean lifts within 16 seconds on paired, separately seeded train starts and
the number of wrong grips stays at or below baseline. `acquisition_refit.json`
includes both measurements. A fresh value head is then calibrated on complete
physical returns from the chosen actor on train layouts.
`critic_refit.json` records held-out calibration error and whether the fit
improved on the fresh head.

| Physical evidence | One-time reward |
|---|---:|
| Stable top face visible in the overhead camera while supported and released | 0 (inspection evidence) |
| Confirmed two-jaw target pinch | 0.5 |
| Target lifted clear of support for three decisions | 4 |
| Newly inspected held side face visible in a fixed camera for three decisions | 1 per face |
| Controlled setdown on the yellow plate after two side faces | 2 |
| Lift with a different grip after setdown | 4 |
| All five faces credited and stable studs-up handoff at the rig inspection point | 10 |

Objectives 2 and 3 give a stationary hover zero task reward. Before pickup
and regrasp it pays changes in lateral alignment, depth, jaw closure and
loaded lift clearance. At timeout it reverses any unconfirmed shaping for the
unfinished acquisition. Genuine pinches and lifts count even if the top view
has yet to qualify. Wrong-object contact and lift cost at most 1.05 combined
per episode. Drop costs are capped at 2, and changes of servo command carry a
small cost. The return uses a discount of 1 and a
120-second physical horizon. The reference matcher helps the teacher label
the current state. The reward and completion tests read physical evidence
independently of the reference frame.

New PPO runs use objective 3. During a controlled release, a brick can tip
on the plate while the jaws are still opening. A supported brick with both
jaws clear may travel up to 13 mm from the release anchor during that motion.
Setdown credit still requires three settled decisions within 12 mm, with open
jaws and plate contact. Resumed runs and checkpoint evaluations use the
objective recorded for that checkpoint.

To reproduce the timing check in the mjlab environment, run
`python examples/duplo_inspection/twocam_teacher_delay_check.py --ppo-milestones`
with `PYTHONPATH=examples/duplo_inspection:../mjlab/src` and `MUJOCO_GL=egl`.
It compares two physically displaced starts with delayed repeats and a stationary
control and writes the measured per-case results to
`artifacts/duplo_inspection/twocam/rgb_height_replay/ppo_milestone_delay_check.json`
for the original objective (version 1).

To compare a parked gripper, the privileged teacher, the teacher's six
endpoints under deployment interpolation, and a deterministic student on
identical offset starts, run
`python examples/duplo_inspection/twocam_hover_check.py --student-checkpoint PATH --output hover_check.json`
in the same environment. It records the initial camera hashes, first pinch
and lift decision, wrong grips, full completions, and return. Pass
`--objective-version 1` to reproduce the old labels and rewards. Add
`--teacher-lift-lead` to isolate the corrected endpoint command with the old
reward. The December 6 source checkpoint, paired replay and lift-command
ablation are summarized in
`artifacts/duplo_inspection/twocam/hover_diagnosis/paired_rollouts.json`.

Validation compares the candidate with the frozen student on 96 matched cases
per profile from 48 held-out clips. The selected checkpoint faces 192 fresh
cases per profile. Both policies get identical initial states, noise and
camera inputs at reset. Nominal starts use ±3 mm lateral and ±12 mm vertical
offsets. Reports include achieved displacement, early acquisition, per-face
coverage, setdown, regrasp, handoff, and wrong grips. A pickup anywhere within
the episode can earn the full reward.

`selected_student.pt` contains the deterministic policy selected for deployment.
PPO is promoted when the final test shows a paired full-task recovery gain on
meaningfully displaced starts (at least 3 mm laterally and 6 mm overall, exact
one-sided paired test at 0.05), retains nominal full-task success, and keeps
wrong-grip rates at or below baseline. Otherwise the export uses the original
distilled weights. `result.json` identifies the chosen weights.
`run.json` records the resolved mjlab source paths, settings and input hashes.
TensorBoard events and the `validation/` and `test/` reports live in the PPO output.

### Wide-plate student with the robot progress clock

From the Studio checkout, the following command submits full PPO after the
relaunched wide run publishes checkpoint 499 and its 96-case distillation evaluation.
The CPU gate verifies the selected teacher's bank checksum and the checkpoint's
clock flag before allocating the GPU. Both the checkpoint wait and the GPU
worker use durable Modal calls, so a detached PPO submission can survive a
launcher disconnect. The runner samples pickup demonstrations
and evaluation cases across the wide bank. Each policy in a paired evaluation
gets the same layouts and starting offsets.

```bash
rig=artifacts/duplo_inspection/twocam
uvx modal run --detach examples/duplo_inspection/modal_train.py::finetune \
  --wait --progress-clock --expected-iteration 499 --expected-cases 96 \
  --student-checkpoint "$rig/vision_student_rgb_noref_clock_wide_h100_r2/model_499.pt" \
  --teacher-checkpoint "$rig/teacher_wide_plate_v1/plate_checkpoint_001000.pt" \
  --references "$rig/bank_wide/references.npz" \
  --output "$rig/vision_student_rgb_noref_clock_wide_r2_ppo_from499"
```

For an early integration test, use `--pilot --intermediate`, the first saved
`model_0.pt`, `--expected-iteration 0` and a separate output directory.
This runs 16 native PPO updates, reduces teacher imitation over the first
eight, and compares two checkpoints on 16 paired cases per start profile. A
fresh set of 16 cases per profile tests the selected checkpoint. Both the
pilot and the full run keep the 120-second task horizon. The nominal suite
uses ±3 mm lateral and ±12 mm vertical offsets on both banks.

The `student_clock_zero` driver of `twocam_hover_check.py` suppresses only
the public clock on a clock-trained actor. Run `--drivers student student_clock_zero`
to compare both controllers on matching camera images and initial poses.

The first wide-checkpoint pilot, held-out comparisons, physical reward controls
and the relaunched student's local PPO compatibility test are recorded in
`artifacts/duplo_inspection/twocam/hover_diagnosis/wide_ppo_pilot.json`.
The H100 pilot trained with objective 2. In a separate replay of 16 recorded
successful motions, objective 3 credited all 16 handoffs. The checkpoint at
the end of the pilot recorded zero pinches on 16 displaced starts spread
across the held-out plate layouts.

For the original stage-1 checkpoint, the local entry point can still run the
tracking objective with the Python environment used for distillation.

```bash
rig=artifacts/duplo_inspection/twocam
env PYTHONPATH=examples/duplo_inspection:../mjlab/src MUJOCO_GL=egl \
  uv run --no-project --python /home/ferdinand/Coding/MjlabWM/.venv/bin/python \
  python examples/duplo_inspection/twocam_ppo.py train --reward-mode tracking \
    --student-checkpoint "$rig/vision_student_s1/model_799.pt" \
    --output "$rig/vision_student_s1_recovery_ppo"
```

## Deployment cameras for the two-camera visual student

Distillation, recovery PPO, evaluation and the live player build the same mjlab camera rig. The December 6 Studio recording supplies 20 synchronized top, side and wrist RGB episodes. The arm photo `WhatsApp Image 2026-12-06 at 01.01.51.jpeg` sets the side and approximate height of the mount. The printed bracket carries the lens on the rolling gripper, about 60 mm to the side and level with the gripper servo. The jaw outlines in the video determine the aim and a fitted 62.2° vertical field of view. The wrist sensor renders the full 16:9 view and area-resizes it to the student's 64×48 input. The top and side pinhole fits use the three plate rims. The earlier depth recording still supplies the metric depth noise model.

Under `artifacts/duplo_inspection/twocam/deployment_camera_fit/`, `mount_photo_and_sim.jpg` compares the physical and simulated mounts, `wrist/before_after_contact.jpg` overlays the projected jaws on real frames, and `wrist_held_comparison.jpg` shows the same simulated grasp with both rigs. Across 1,525 simulated airborne, two-jaw grasp poses the median projected brick center is 52% across and 76% down the frame. The hardware episodes document hovering, so vertical framing during a physical grasp remains unverified. Newly started runs use the calibrated rig, including when loading older weights. The checkpoint retains its original training history.

## Reference-free RGB student

The student uses the wrist image, measured joints, previous target and a height map from the top and side RGB streams. At runtime, supply synchronized, uncropped 16:9 RGB frames from the calibrated mounts. Construct the estimator once and reuse it each control cycle.

```python
from twocam_rgb_height import RGBHeightMap

estimator = RGBHeightMap(device="cpu")
heightmap = estimator.from_rgb(top_rgb, side_rgb)  # uint8 [1, 6, 64, 64]
```

Each cell covers 3 mm. The six channels contain height over 0–160 mm, visibility, confidence, foreground and the floor-projected luminance from each camera. A visibility of zero means the height is unknown. White bricks and occlusions can fall into this category. Replaying the recorded Studio RGB pairs on one Intel Core Ultra 5 225H thread took 28 ms median and 50 ms at the 95th percentile across 64 pairs, excluding archived video decoding. An upright red brick measured 32 mm, and two stacked upright bricks measured 64 mm. One flat red brick measured 36 mm against a nominal 19 mm body height. See the real frames and simulator checks in `artifacts/duplo_inspection/twocam/rgb_height_replay/`.

Mixed-policy distillation uses the frozen PPO teacher and mjlab's `MjlabDistillationRunner`. The teacher advances its private trajectory using the measured arm, brick pose and contacts. Inspection and release transitions require consecutive physically stable samples. A delayed pickup can resume from the same waypoint. At 120 seconds a stalled training episode truncates. The deployed student receives no trajectory, phase or task clock.

During lift, when both jaws contact a brick still resting on the plate, the
teacher can command a waypoint 8 mm higher within the same lift phase. The
progress matcher advances to airborne frames only after the support contact
clears. Fresh reference-free, state-guided distillation runs keep teacher
execution on 20% of late episodes by default, up to the initial teacher
probability, so extended student stalls cannot displace all expert rollouts.

Run `examples/duplo_inspection/twocam_teacher_delay_check.py` in the same mjlab environment to repeat the controlled timing check. It runs two held-out starts twice, delaying one member of each pair by 18 control decisions during approach. All four recorded runs attained six inspection views and the final handoff. Changing only the clock by two seconds produced identical teacher labels. The per-case results are in `artifacts/duplo_inspection/twocam/rgb_height_replay/teacher_delay_check.json`.

From the Studio checkout, use a fresh output directory to reproduce the December 6 run.

```bash
rig=artifacts/duplo_inspection/twocam
uvx modal run --detach examples/duplo_inspection/modal_train.py::main --gpu H100 --wandb-secret wandb \
  --cmd "examples/duplo_inspection/twocam_distill.py train --heightmap-source rgb --no-reference \
    --teacher-timing state --no-teacher-lift-lead --teacher-max-seconds 120 --offset-starts \
    --init-student $rig/vision_student_s2_h100/model_100.pt --num-envs 512 --steps 24 --updates 500 \
    --p-start 0.85 --p-end 0 --ramp 0.6 --lr 0.00015 --save-every 25 --eval-every 50 --eval-envs 48 \
    --wandb-group rgb-noref-state --output $rig/vision_student_rgb_noref_state_h100_replay"
```

## Recorded cameras for the plate student

New teacher-only collections with `plate_student.py collect` use `--profile recorded`. DAgger and evaluation default to the frontend saved with the student. Older checkpoints default to the original clean frontend. Start a fresh collection to use recorded optics and pooling with new weights.

The fit uses the five 640×480 streams in `experiment_setup_documentation/data.zip`. At native resolution the median 10–90% edge widths across sampled strong, isolated transitions were 2.9 px on the low RealSense, 3.4 px on the high RealSense and 8.6 px on the wrist. These widths include defocus, motion and compression. Both depth streams use 1 mm units. At 0.5–0.6 m, 95% of successive valid depth readings differed by at most 2 mm in this take. Median zero-return fractions across frames were 39% low and 26% high. Host timestamps give roughly 30 Hz for the fixed views and 15 Hz for the wrist.

The student renders the low and high views in that order, with fitted downward angles of 4.8° and 59.0° and vertical fields of view near 43°. The fit uses the three 180 mm plate rims and metric depths from stationary surfaces. At a representative jaw opening, the recorded wrist mount places the fixed and moving fingertips at (541, 286) and (276, 305) in native pixels. The corresponding landmarks in the recording are approximately (545, 295) and (275, 305). Wrist FOV and orientation use the existing bracket estimate. The recording has no joint encoders or camera calibration files.

For hardware, supply registered color and metric axial depth from 409522061795 (low) and 243722064948 (high), plus Innomaker wrist RGB. `recorded_camera.resize_camera_packet` accepts the native arrays, including batched packets. For Z16 input pass `depth_scale_m=0.0010000000474974513` for these cameras. RGB uses area sampling. Depth uses the center ray of each output pixel so zero returns and foreground boundaries survive downsampling. Both domains use 96×72 fixed views, a 64×48 wrist view, and the same 352-feature extractor. Express deployment intrinsics in the resampled pixel grid. Hardware mounting or registration changes require updating the calibration used to unproject the fixed views and project into the wrist image.

The audit compares 96 real time samples with 96 poses from 12 held-out simulator rollouts using the full-bank rig-v2 teacher at update 100. Each simulator pose was rendered with both camera configurations. The range and coverage errors below are mean absolute differences between the real and simulated temporal means in each cell of the student's 8×8 maps.

| Student feature error | Previous | Recorded |
|---|---:|---:|
| Low range, normalized to the 1.2 m policy limit | 0.224 | 0.039 |
| High range, same scale | 0.129 | 0.025 |
| Low fraction of usable depth | 0.372 | 0.075 |
| High fraction of usable depth | 0.234 | 0.066 |

On the calibrated pixels alone, changing the pooling reduced range error from 0.051 to 0.039 low and from 0.041 to 0.025 high. It averages usable returns and tapers cells with less than 25% support. The wrist detector grows a red contour from a magenta core. On seven additional hand-outlined frames from the same take, median intersection-over-union increased from 0.31 to 0.83. It returned empty masks on both additional frames after release. Only the red target was available for real contour validation.

The comparison image and numerical audit are in `artifacts/duplo_inspection/twocam/camera_alignment/`. The high RGB view still averages about 25 luminance levels brighter in simulation on an 8-bit scale. The physical take has one brick and the teacher rolls out with six, so the comparison measures an unpaired observation distribution. Hardware policy success needs a separate evaluation.

To reproduce the comparison from the Studio checkout with the project MuJoCo environment and FFmpeg on PATH, run

```bash
rig=artifacts/duplo_inspection/twocam
PYTHONPATH=examples/duplo_inspection:../mjlab/src MUJOCO_GL=egl \
python examples/duplo_inspection/plate_camera_alignment.py \
  --archive ../experiment_setup_documentation/data.zip --scene "$rig/plate_scene.xml" \
  --references "$rig/bank/references.npz" --teacher-checkpoint "$rig/bank_teacher_v2/plate_checkpoint_000100.pt" \
  --rig-v2 --cases 12 --frames 96 --decisions 180 --output "$rig/camera_alignment"
```

## Two-view pickup baseline

The following two-view pickup experiment established the short grasp baseline.

The runnable scenes and 24 saved trajectories are in `artifacts/duplo_inspection/rollouts/`. Each scene uses the SO-101 follower from Studio's MuJoCo plugin, one loose 2×2 DUPLO-sized brick, a table, and fixed camera `inspection`. Copy the directory together with its `assets/` folder. Start with `scene_trial_001.xml`, `trial_001.json`, and the two-camera video `artifacts/duplo_inspection/pickup.mp4`.

The experiment extends the adjacent Claude Fable notes in `../research_notes/SO101 LEGO defect sorting VLA approaches/`, particularly sections 5–7 of `hybrid_vla_trajectory.md` and the camera setup in `defect_inspection_lighting.md`. The script solves fingertip inverse kinematics for each pickup, uses a minimum-jerk joint trajectory to approach and close across the brick, then lifts and carries it to a common inspection station. It holds for 0.60 s, commands a 16° wrist roll, and holds again for 0.65 s. The object moves under gravity, jaw contacts, and friction throughout. A failed lift gets one new grasp attempt using the observed simulated position.

## Experiment

The fixed station is at (235, 0, 125) mm in base coordinates. A uniform sampler places a single brick on a flat table at x = 205–255 mm, y = −20 to +45 mm and yaw = ±12.6°. The planner reads the brick position from the simulator. The collision model uses a 31.8 × 31.8 × 19.2 mm box of assumed mass 3 g. Four solid-looking studs are visual geometry in the primary scene. The sensitivity run enables contact on all four studs. Neither configuration models underside cavities, stud clutch, manufacturing tolerances, or a brick fastened to a plate.

The development sweep used seed 42. The reported evaluation uses a fresh seed, 20261204, after choosing the spawn window. All 24 evaluation traces are included, including the failures.

| Test on the same 24 placements | Passes | What was tested |
|---|---:|---|
| CPU MuJoCo 3.16 lift | 23 | The brick's center rose more than 55 mm during a lift attempt |
| CPU MuJoCo inspection | 22 | Successful lift, clearance during the final hold, station error, drift and contact on both jaws |
| MotionDisco/Shinka candidate evaluation | 22 | Generated commands replayed in fresh MuJoCo physics and kept the brick center within 15 mm of the station throughout the last 0.50 s |
| mjlab on CUDA, MuJoCo 3.10 / Warp | 23 | Same initial states and per-step controls. During the final inspection hold, center error ≤15 mm at every sampled frame, no table contact, and force-bearing contacts on both jaws in ≥90% of samples |
| CPU replay with jaw held fully open | 0 | Same trajectories, final half-second position criterion |
| CPU replay with brick shifted +5 mm / −5 mm along base Y | 20 / 0 | Same saved commands with a pickup-position error |
| CPU replay with collidable studs | 23 | Same saved commands and poses, final half-second position criterion |

CPU trial 000 lifted then dropped the brick during presentation. The same commands retained it in mjlab. Trial 005 failed in both engines. Across the 22 successful CPU trials, minimum brick-body clearance during the hold exceeded 100 mm and final center error stayed below 8 mm. The controls-only position test also passed on those same 22 trials. The asymmetric response to lateral offset matters for a physical setup with one moving jaw; an alignment error of a few millimeters changed the result in this model.

The stationary camera is 20 cm from the station. The two snapshots from trial 001 are `inspection_front.png` and `inspection_hold.png` under `artifacts/duplo_inspection/`. `inspection_views.json` measures the unoccluded brick pixels using renderer segmentation. The snapshots show visible surfaces of the presented brick. This experiment does not evaluate defect recognition, physical hardware, or camera-based localization.

## Generate or render

Run these commands from the Studio root. The packaged model resolves its mesh files locally. Building the robot from the plugin is only needed to refresh that model.

```bash
demo=examples/duplo_inspection
out=artifacts/duplo_inspection
uv venv --python 3.12 /tmp/duplo-env
uv pip install --python /tmp/duplo-env/bin/python 'mujoco==3.16.0' numpy scipy defusedxml pillow imageio-ffmpeg
/tmp/duplo-env/bin/python "$demo/trajectory.py" --model "$out/rollouts/so101.xml" \
    --seed 20261204 --trials 24 --output /tmp/duplo-new
MUJOCO_GL=egl /tmp/duplo-env/bin/python "$demo/render_trial.py" \
    "$out/rollouts/trial_001.json" "$out/rollouts/scene_trial_001.xml" --output /tmp/duplo-video
/tmp/duplo-env/bin/python "$demo/replay_controls.py" "$out/rollouts" /tmp/duplo-controls.json
```

`prepare_model.py OUTPUT.xml` runs in an environment with `physicalai-mujoco-plugin==0.6.1` and `mujoco==3.16.0`. It loads Studio's SO101_PROFILE, including its calibrated joint limits, jaw collision shapes and actuator force limits, then writes the equivalent position servo syntax understood by both simulator versions. Menagerie package 2026.9.4 supplies the meshes. The asset license and model attribution are in `rollouts/assets/`.

## Use in mjlab

The tested sibling checkout is `../mjlab` at `262f4a42`. From the Studio root, use that checkout's environment with its MuJoCo 3.10 and MuJoCo Warp dependencies. The loader passes each complete scene to `mjlab.sim.Simulation`, sets the initial state once, and feeds only joint targets thereafter. Each episode runs in one world.

```bash
uv run --project ../mjlab python examples/duplo_inspection/mjlab_replay.py \
    --trace artifacts/duplo_inspection/rollouts/trial_001.json \
    --device cuda:0 --output /tmp/duplo-mjlab.json
uv run --project ../mjlab python examples/duplo_inspection/mjlab_replay.py \
    --rollouts artifacts/duplo_inspection/rollouts \
    --device cuda:0 --output /tmp/duplo-mjlab-batch.json
```

### Residual PPO grasp

The sibling mjlab checkout contains a runnable task in `src/mjlab/tasks/duplo_grasp/`. The scripted arm brings its open jaws above the chosen block. At 12.5 Hz a small MLP adds up to ±0.046 rad of shoulder pan and ±0.035 rad of jaw correction to the 200 Hz joint targets. The controller keeps the last pan correction once the jaws close. The actor reads the simulated block position and robot feedback relative to the reference. The critic also sees the randomized mass and push. The actor starts with zero mean correction and learns from online RSL-RL PPO rewards for alignment, lifting and retention.

The reference bank comes from 100 scripted placements, seed 610231. Splitting original attempt IDs before filtering left 78 training placements and 22 held-out placements. The training bank uses the 66 clean first-attempt successes. All 22 held-out placements enter evaluation. The native `dex_tracking` survival sampler shares a failure-weighted start-frame distribution across the training clips. It explicitly starts 45% of episodes before descent and can start the rest at measured intermediate states. Every evaluation starts above a loose block on the table. Mid-grasp training starts restore the measured held state. Only pre-contact starts with raised jaws receive placement offsets.

The training run used 4,096 simultaneous MuJoCo Warp worlds on an RTX 5060 Laptop GPU, 48 PPO updates and 16 decisions per world per update. This yielded 3,145,728 online decisions in 75.5 s of rollout and optimization after initialization. The block mass ranged from 2.25 to 3.75 g with matching inertia changes. Full randomized starts shifted the block uniformly by ±2 mm in X and ±6 mm in Y. Each full rollout received an 80 ms horizontal push of 15–45 mN with random direction and onset around closing or lifting.

| Held-out mjlab evaluation, seed 90210 | Script only | Script + residual PPO |
|---|---:|---:|
| Nominal placements, lift and hold | 22/22 | 22/22 |
| Nominal placements, both inspection views | 22/22 | 22/22 |
| Randomized lift and hold, 64 draws per placement | 936/1,408 (66.5%) | 1,406/1,408 (99.9%) |
| Same draws, both inspection views | 870/1,408 (61.8%) | 1,396/1,408 (99.1%) |

Repeating the paired evaluation with identical inputs reproduced every inspection outcome and every learned grasp. One script-only grasp changed, giving 937/1,408 on the repeat.

The paired controllers received identical initial states, mass, and push. Grasp scoring required at least 55 mm of lift, a block center within 35 mm of the jaw midpoint, force on both jaws and no table contact at each of three observations during a 0.24 s hold. The scripted carry then blended the pan correction into the common station target, kept the commanded jaw closure and rotated the wrist. For each of the two inspection holds, the block had to stay within 15 mm of the station throughout the sampled final 0.50 s, with both jaws bearing force and the table clear in at least 90% of those samples. Picking and presenting are scored in physics. Camera-based localization, defect classification and real-arm transfer still need separate validation.

From the Studio root, these commands retrain to a new directory and evaluate the saved checkpoint. With the repo's usual environment, use `mj=(uv run --project ../mjlab python -m)`. The following selects the installed CUDA environment used for this experiment.

```bash
out=artifacts/duplo_inspection/residual_ppo
scene=artifacts/duplo_inspection/rollouts/scene_trial_001.xml
mj=(env PYTHONPATH="$PWD/../mjlab/src" uv run --no-project --python /home/ferdinand/Coding/MjlabWM/.venv/bin/python python -m)
"${mj[@]}" mjlab.tasks.duplo_grasp.run train --scene "$scene" --references "$out/references.npz" \
    --num-envs 4096 --steps 16 --updates 48 --seed 731 --output /tmp/duplo-training
"${mj[@]}" mjlab.tasks.duplo_grasp.run eval --scene "$scene" --references "$out/references.npz" \
    --checkpoint "$out/checkpoint.pt" --num-envs 1430 --seed 90210 --output /tmp/duplo-evaluation \
    --inspection-trace artifacts/duplo_inspection/rollouts/trial_001.json --record-example
```

To rebuild the bank, run the generator above with `--seed 610231 --trials 100` and pack its output with `"${mj[@]}" mjlab.tasks.duplo_grasp.reference /tmp/duplo-new /tmp/references.npz`. In `artifacts/duplo_inspection/residual_ppo/`, `checkpoint.pt` includes the actor, critic, optimizer and survival evidence. `training.jsonl` records PPO updates, and `evaluation.json` records every paired outcome and perturbation. `pickup.mp4` renders the measured poses in `example.json` for the first randomized case in which PPO recovered a missed inspection. That block started 5.49 mm off target along negative Y.

## Use in MotionDisco and FARO

The local MotionDisco checkout is `0df8eab`, with FARO submodule `458afa0`. The MotionDisco evaluator accepts a candidate implementing `plan_scene(scene_path) -> controls_rad`. It uses the local Shinka runner and independently replays the returned controls to score them. No API key or model training is needed for evaluation.

```bash
uv run --project ../motiondisco --with 'mujoco==3.16.0' --with scipy --with defusedxml python \
    examples/duplo_inspection/motiondisco_eval.py \
    --scenes artifacts/duplo_inspection/rollouts \
    --program_path examples/duplo_inspection/trajectory.py --results_dir /tmp/duplo-motiondisco
/tmp/duplo-env/bin/python examples/duplo_inspection/motiondisco_faro.py \
    --rollout artifacts/duplo_inspection/rollouts/trial_001.json --output /tmp/duplo-planner.json
```

The FARO adapter maps measured table/brick/jaw contacts to discrete modes and uses FARO's native contact validators. In trial 001 it produced six modes, with zero replay contact mismatches, schedule errors or invalid transitions. Face labels use fingertip locations in the brick frame. FARO's KSO/TO optimizer requires a leading free-flyer in `RobotConfig` and indexes actuated configurations after seven floating-base coordinates. Applying it to this fixed-base arm still requires a fixed-base formulation or a constrained-base port. The trajectories here were generated by the scripted IK controller.

## Trace format

`controls_rad[k]` is the six position targets applied before physics step k+1, in radians and actuator order. `initial_qpos` and `initial_qvel` describe the initial state. `frames` contains measured and commanded joints, full state, free-brick position (metres), quaternion (wxyz), both jaw tips, contact counts and summed jaw normal force. Controls are recorded at 200 Hz and observations at 50 Hz plus the terminal state. The physical Studio driver expects its own calibrated joint representation. The saved numbers are simulator controls.
