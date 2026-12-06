# Deploy the DUPLO inspection student on the SO-101

Run these commands from the `physical-ai-studio` checkout. The policy takes over at a hover above the selected brick. The supervisor or operator ends the inspection and takes control at handoff. The actor outputs six joint commands on every decision.

## Local setup

The hackathon branch includes the two presentation student checkpoints, the OpenVINO packages for `xxmnca6w/model_0` and `ebdp6vrt/model_0`, and the MuJoCo scene assets. To rerun the original simulated episodes, fetch the wide-layout reference bank and teacher with `--with-sim-inputs` below. A physical deployment uses the operator's own rig configuration and Studio motor calibration.

This checkout has a Python 3.12 environment at `.venv-duplo`. On another Linux machine, create it with the same Physical AI Runtime, OpenVINO and native student dependencies.

```bash
uv venv --python 3.12 .venv-duplo
uv --no-config pip install --python .venv-duplo/bin/python --torch-backend cpu \
  -r examples/duplo_inspection/twocam_deploy_requirements.txt
```

Use these variables for the commands below.

```bash
py=.venv-duplo/bin/python
ex=examples/duplo_inspection
rig=artifacts/duplo_inspection/twocam
run=fsandco/so101-duplo-inspection/ebdp6vrt
training="$rig/vision_student_rgb_noref_clock_wide_h100_r2"
deploy="$rig/deployment/ebdp6vrt"
dataset=../experiment_setup_documentation/cad4bf20-4cae-440b-bf9c-4e9f39db9d5c.zip
```

## Select and export

With a W&B and Modal login that can read this run, select the best evaluated checkpoint, export it and run it on the Studio recording in one command.

```bash
"$py" "$ex/twocam_checkpoint.py" --run "$run" --iteration best \
  --replay-dataset "$dataset" --camera-only
```

The command verifies the W&B run ID against the volume and pairs each numbered checkpoint with its complete 96-case student evaluation. It ranks by completed inspections with all views, then endpoint success, then mean held views. The later iteration wins an exact tie. Inspect `held_out_student` in the resulting `selection_N.json`, including the absolute success rate. Selection identifies a candidate for testing. A pinned `--iteration N` also works between evaluations.

The output directory `$deploy/model_N` contains OpenVINO IR, a Physical AI Runtime `manifest.json` and a parity report. Export loads the original student and normalization buffers, exposes the 256-value GRU state as an explicit input and output, then checks three recurrent sequences against PyTorch, including a reset and a nonzero initial state. It publishes the package after the checks pass. A matching export can be reused. The command reads the cloud volume and runs the export on the local CPU.

The replay compares 64 decisions against PyTorch and saves the per-frame targets and timing under `$deploy/replay_model_N_camera_only.json`. Replace `--camera-only` with `--hardware-config /path/to/rig.json` to include the recording arm's measured joints. Omit both replay arguments to select and export only.

To export a local distilled checkpoint or a clock-enabled PPO `selected_student.pt` to a fresh directory, run

```bash
"$py" "$ex/twocam_export.py" --checkpoint /path/to/student.pt --output /path/to/export
```

## Replay real camera observations

Use the iteration printed by the selection command. The dataset argument accepts either the Studio LeRobot v3 zip or its extracted root.

```bash
iteration=0
model="$deploy/model_$iteration"
checkpoint="$training/model_$iteration.pt"
"$py" "$ex/twocam_deploy.py" --dataset "$dataset" --model "$model" \
  --camera-only --compare-checkpoint "$checkpoint" --steps 64 \
  --report "$deploy/replay_model_$iteration.json"
```

`--camera-only` uses the actual top, side and wrist images with synthetic zero joint feedback. Once the recording arm's normalized-to-radian calibration is available, replace `--camera-only` with `--hardware-config /path/to/rig.json`. The replay then uses recorded joint positions, reorders them by name and estimates velocities from their timestamps. Each episode resets the GRU, progress clock and previous command. The report includes predicted targets, cross-backend error, and preprocessing plus inference latency. That latency excludes archive extraction, video decoding, camera acquisition and serial I/O. For plain PyTorch use `--backend torch --model "$checkpoint"`.

## Check the selected policy in closed-loop simulation

`--with-sim-inputs` on the checkpoint command also downloads the exact wide-layout reference bank and teacher used by this W&B run. Use the existing CUDA mjlab environment for the simulation. On this workstation its interpreter is `/home/ferdinand/Coding/MjlabWM/.venv/bin/python`.

```bash
"$py" "$ex/twocam_checkpoint.py" --run "$run" --iteration "$iteration" --with-sim-inputs
env PYTHONPATH="$ex:../mjlab/src" MUJOCO_GL=egl \
  /home/ferdinand/Coding/MjlabWM/.venv/bin/python "$ex/twocam_hover_check.py" \
  --student-checkpoint "$checkpoint" --references "$rig/bank_wide/references.npz" \
  --teacher-checkpoint "$rig/teacher_wide_plate_v1/plate_checkpoint_001000.pt" \
  --drivers student --cases 8 --seed 9671 --output "$deploy/hover_model_$iteration.json"
```

Check clean lifts, wrong grips, timeouts and completed handoffs on fresh starts before a supervised physical pickup. The simulator provides task scoring. The hardware actor consumes the sensor inputs below and carries its own recurrent state.

### Checkpoints exercised on this workstation

The original run `xxmnca6w` stopped after publishing `model_0.pt`. Its OpenVINO export, 64-decision recording replay and four-case closed-loop simulation are under `$rig/deployment/xxmnca6w`. The simulated student completed zero of four handoffs. To reproduce the original export, use `--run fsandco/so101-duplo-inspection/xxmnca6w --iteration 0`. [Original W&B run](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/xxmnca6w)

The commands above point to the rerun `ebdp6vrt`, which uses the same actor and camera contract. Its first published evaluation recorded zero complete inspections in 96 cases. Both initial exports serve as integration checks. Rerun the selection command as later evaluated checkpoints arrive. [Rerun in W&B](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/ebdp6vrt)

The checkpoint-0 replays used the Intel CPU, three recorded RGB streams and synthetic joint feedback. Each replay covered 64 decisions across two episodes. The timings include image processing and controller inference and exclude video decoding, camera acquisition and serial I/O.

| Run | Max. target difference from PyTorch | 95th percentile | Maximum | Decisions over 80 ms |
| --- | ---: | ---: | ---: | ---: |
| `xxmnca6w` | 3.35 × 10⁻⁷ rad | 72 ms | 154 ms | 3 of 64 |
| `ebdp6vrt` | 3.24 × 10⁻⁷ rad | 48 ms | 72 ms | 0 of 64 |

A separate default-shadow test used recorded 1080p frames, simulated 30 Hz capture and a stationary simulated arm. It completed 15 decisions with zero motor writes and zero missed policy ticks. Measure the same timing with the connected cameras and follower.

## Set up the physical rig

1. Use Studio's SO-101 setup to identify and calibrate the follower. Copy `examples/duplo_inspection/twocam_hardware.example.json` to a rig-specific file. Set its serial port, Studio motor calibration JSON path, the top and side RealSense serial numbers, and the wrist UVC device. Use exclusive access to these devices during the session.
2. Match the `studio-cad4bf20` camera geometry. Check the yellow plate rim against both fixed views and the jaw outlines in the wrist view. All three streams use uncropped 16:9 RGB. The shared `RGBHeightMap` computes the six channels from top and side RGB. The full wrist frame reduces to 64×48. The fitting overlays live under `artifacts/duplo_inspection/twocam/deployment_camera_fit/`.
3. Run the joint calibration script below. It saves each pose and resumes from the last one. Use a square corner for 90° and fold it in half for 45°. The default arm references are 0° and 90° with a check at 45°. The gripper defaults to 0° and 45°. You can enter another measured angle within comfortable travel or repeat the first reference at the check. Enter your verified joint limits and speeds when prompted.

If an already-calibrated follower's motor JSON is missing, set `arm.motor_calibration` to the desired local filename in the rig config. With the powered follower connected, the following command reads the six motors at Studio's standard IDs and saves their existing EEPROM calibration. It also prints raw positions and torque status. Factory-default or invalid values require the original calibration file or Studio's **Robots → SO101 Follower → Calibration** wizard. A saved calibration from the recording machine also preserves any software-specific drive directions.

```bash
config=/path/to/rig.json
uv run --no-project --python 3.13 "$ex/twocam_read_motor_calibration.py" --config "$config"
```

```bash
config=/path/to/rig.json
"$py" "$ex/twocam_calibrate_joints.py" "$config"
"$py" "$ex/twocam_hardware.py" --config "$config" --validate-config
"$py" "$ex/twocam_hardware.py" --config "$config" --actor "$model" --seconds 30
```

The last command runs in **shadow**. It reads joints and RGB, warms the model, and logs proposed motion while leaving servo configuration, torque and setpoints alone. Check pose directions, camera freshness, timing and proposed targets. Shadow uses host acquisition timestamps to pair streams. Hardware exposure synchronization requires verification on the rig.

On the original workstation, the local rig directory for follower `5C94083107` also contains a shadow launcher. The optional argument sets the duration in seconds. Use the commands above with your own rig configuration on a fresh checkout.

```bash
artifacts/duplo_inspection/twocam/deployment/rig-5C94083107/shadow.sh 30
```

This launcher uses OpenVINO CPU with `xxmnca6w/model_0` and the wrist JPEG decoder in `.venv-duplo/lib`. The rig uses RealSense device serials `243722064948` (top) and `409522061795` (side), plus the Innomaker wrist camera. These are the serials reported by the RealSense SDK. All three streams use the full 16:9 view at 640×360 and 30 fps. If the startup check reports a joint outside its measured interval, support the arm, move that joint by hand into the displayed range, and rerun the launcher.

For a supervised trial with the validated checkpoint, position the arm at the trained hover and set `calibration_verified` in that arm's config after the independent checks. Run the same command with `--execute`, a bounded `--seconds` and the physical stop within reach. The driver seeds the target with the measured pose before enabling torque. The session stops on timeout, an operator interrupt or a sensor/servo fault. An activated follower receives a measured-position hold on normal disconnect. Check the physical lift and handoff before extending the trial.

## Control timing and units

The actor runs every 80 ms. On CPU, OpenVINO uses one FP32 inference stream with two threads so the camera and serial workers can run concurrently. Its joint input is the six angles in radians, velocities in rad/s multiplied by 0.3, and the difference between the previous command and measured angle divided by `DELTA_SCALE`. Joint order is shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll and gripper. The 66 progress-clock features track stillness, completed holds and elapsed policy time from handoff.

Each endpoint is the measured position plus `clip(action, -1.5, 1.5) * DELTA_SCALE`. Training interpolates to this endpoint at 200 Hz and clips each substep. The physical follower interpolates over the same interval at 100 Hz, applying joint limits and the calibrated speed bounds at each tick. The actor receives the actual last sent command. The physical monitor checks input freshness, inference deadlines and joint tracking. Compare the real servo response during supervised testing.
