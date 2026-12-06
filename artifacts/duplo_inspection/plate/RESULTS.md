# SO-101 six-brick plate experiments

On 120 held-out six-brick layouts, the previous privileged tracker completed 77 inspections, the newly trained target-only PPO completed 32 and replaying the motor commands completed seven. The new PPO learned to push neighbors but did not surpass the previous tracker. Giving it 0.8 s to settle improved its handoff in a separate paired test. All results are from simulation. [Held-out three-controller audit](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/g51gu7r4)

## Completed residual PPO study

The teacher ran for 400 updates, 4,915,200 decisions and 51 min 48 s of logged PPO time on the laptop GPU. Each of its 116 clips delivered training transitions at every update. The native allocator revised quotas at updates 69, 138, 207, 276 and 345. At the end there were 16,518 confirmed bank states, including 1,145 with a loaded jaw touching a bystander. All 116 clips had at least one such state. The sampler actually restored a stored state on 136 of 49,330 accepted starts (0.28%). The other starts came from a fitted reference state.

| Update | Targets lifted / 48 | Six faces / 48 | Stable hover / 48 | Full inspections / 48 | Cleared blocker then lifted / 48 |
|---:|---:|---:|---:|---:|---:|
| 40 | 43 | 17 | 8 | 8 | 6 |
| 80 | 46 | 24 | 14 | **11** | 5 |
| 160 | 45 | 30 | 11 | 9 | 8 |
| 320 | 47 | 26 | 8 | 6 | 9 |
| 400 | 47 | 21 | 10 | 8 | 12 |

Mean reward per 80 ms decision rose from 0.377 in updates 1–20 to a peak 20-update average near 0.421, ending at 0.403 in updates 381–400. Training episodes reaching their reference endpoint rose from 319/4,924 (6.5%) to 693/1,509 (45.9%) across those same first and last windows. Many training episodes start partway through a trajectory. The table uses frame-zero starts on fixed validation layouts. The best checkpoint under the prespecified full-inspection criterion was update 80. The chart in `teacher-multiclip-object/reward_and_collisions.png` shows decision reward and the conditional frequency of target cutoffs. The two dotted lines mark changes to bank admission.

| Controller on 120 held-out layouts | Intended lift | Cleared blocker then lifted | Six faces | Full inspection | Full with all bystanders inside | Wrong brick lifted |
|---|---:|---:|---:|---:|---:|---:|
| Recorded commands | 96 | 7 | 23 | 7 | 6 | 4 |
| Previous privileged tracker | 113 | 18 | 80 | **77** | **59** | 0 |
| Selected target-only PPO | 109 | 18 | 49 | 32 | 25 | 4 |

Controllers shared the initial state, mass variation, handoff height and disturbance schedule for each of the 120 cases. Of the 96 cases built from held-out original references, the prior tracker completed 61 and the new PPO completed 26. Of the 24 cases built from the new clutter references, those counts were 16 and six. A full inspection requires all six ray-tested faces across multiple grasps, two distinct supported reacquisitions, no wrong lift and an oriented held hover. Keeping every other brick inside the plate is reported separately. The selected checkpoint is `teacher-multiclip-object/plate_checkpoint_000080.pt`. [Training](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/2o5j77lt) · [Paired physical audit](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/g51gu7r4)

## Cluttered inspection trajectories

The immutable original corpus contains 100 upright and 16 sideways references. The planner computed arm targets with bounded inverse kinematics, drove the six motors in MuJoCo, and measured the freely moving target. Successful trajectories met the contact, camera visibility, regrasp and hover criteria. The MotionDisco and FARO adapters validated their contact representations. A fixed-base FARO trajectory optimization was not part of the experiment.

The additional native corpus retained 30 complete inspections from 84 fresh six-brick layout proposals using 27 distinct original motor programs. Each proposal replayed controls from reset in the orange plate scene with all six bricks free. The accepted target paths include the motion that actually occurred in the crowd. There are 20 upright and four sideways training additions, plus four upright and two sideways held-out additions. Target colors are 15 red, five yellow, six baby blue and four white checkerboard. Of the 30 starts, 24 had a neighboring footprint within 8 mm and 27 had a neighbor in the jaw corridor. Two demonstrated a contact clearance before pickup. Clips span 42.7 to 54.8 seconds. The training/evaluation split of the augmented corpus is 116/30. Source placement and layout assignments respect the split.

| Same initial states and motor commands | Target lifted | Six faces visible | Two or more supported regrasps | Stable final hover | Full inspections with bystanders inside |
|---|---:|---:|---:|---:|---:|
| Native MuJoCo | 30 | 30 | 30 | 30 | 30 |
| mjlab MuJoCo Warp | 30 | 12 | 10 | 7 | 6 |

Each stored interval contains four 5 ms servo commands and a measured state every 20 ms. Replaying all 30 accepted native trajectories reproduced the recorded positions and velocities exactly in that setup. The GPU replay performed 67,710 state observations across the 30 trials. The main transfer gap appeared after the initial lift. Neither simulation test measures hardware success or guarantees six accepted photos of a glossy physical brick. The motor data, full states and rejected proposals are under `clutter-references/`. [Native example videos](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/t4xz3bcu) · [GPU replay audit](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/c8lf0f71)

All 97 native jaw-free support intervals had a positive normal support force at every sampled state. The median of the per-window median forces was 0.02943 N, equal to the weight of the nominal 3 g brick. A jaw can tap the brick while it sits on the plate, producing several free intervals before a single reacquisition. Grouping those intervals by the next sustained lift yields 66 distinct regrasps. Twenty-four native clips executed two and six clips executed three. In GPU replay, 10/30 clips executed at least two distinct regrasps. The earlier count of 16 included repeated taps. The six complete GPU inspections still pass. See `contact-audit/reference_support.json` and `contact-audit/regrasps/plate_audit.json`.

## Object-tracking teacher and resident clip allocation

The corrected teacher trains a fresh PPO residual over the recorded servo commands. The objective uses the three object terms from mjlab’s dex tracking task. The per-second weights are +6 for position/orientation tracking, −3 for orientation shortfall and +4 for signed motion progress. The scorer multiplies their sum by the 0.08 s decision interval. An invalid target pose, position error above 80 mm, or orientation error above 0.50 rad ends a training episode. The reward depends exclusively on the target brick. Contacts, arm pose, grasp, release, shove and inspection milestones contribute no separate terms. Contact and the phase-independent image audit remain informative diagnostics. [Teacher reward and training history](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/2o5j77lt)

The earlier checkpoint at update 400 retained survival evidence for 5,393 start frames and zero physical bank states. A preliminary object-only run populated a bank, but still drew clips at resets. Those runs stopped. The current teacher uses the native `allocate_clips` and `reapportion_clips` over 512 worlds. Its 256 pairs cover all 116 training clips. Half of the target transition share comes from usable clip length and half from the ten hardest sufficiently supported start frames, with a 0.01 floor. The roster refreshes every 69 completed PPO updates. A world adopts a changed assignment at its next episode reset. At update 1 all 116 clips delivered transitions, totaling 12,288; the individual quotas were four or six worlds. W&B’s clip table records continuous target shares, integer pair quotas, actual residence, delivered transitions, worst local frames and their support. Its phase table and plots record sampled starts, failures and bank coverage.

Within an assigned clip, failure after `n` control decisions receives survival `1 − 0.997^n`, and reaching the end receives 1. The native sampler reserves a 10% frame-zero draw and decays evidence with a 69-update half-life. Each local frame can retain three confirmed policy-reached states. A restore carries the joints, all six bodies, target mass, residual servo state and disturbance state. Fitted starts for new clutter clips use the recorded bystander arrangement half of the time and independently drawn clutter for the rest. Evaluation always uses fresh layouts. The camera student receives neither the reference nor this sampler state.

The same six-brick teacher also ran with 4,096 parallel worlds on the 8 GB RTX 5060 Laptop GPU. This separate capacity test resumed checkpoint 120, assigned 30–42 resident worlds per clip, and completed one PPO update of 98,304 transitions across all 116 training clips. The update took 28.35 s after initialization. The process took about 6 min 30 s including startup, state restoration, W&B and checkpointing. Peak contact-buffer occupancy was 7.3%. Its one update is excluded from the main study and checkpoint selection. [4,096-world run](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/rnxgckus)

## Collisions and clearance

The object-only teacher can push or slide a neighbor. Touching a neighbor or the rim carries zero direct reward and never triggers a termination. A collision that moves the target beyond the tracking tolerance can still end an episode. A random fitted reset screens out overlaps between a newly spawned bystander and the arm. Loaded contacts reached during a rollout are eligible for the survival bank.

Across the 30 GPU reference replays, 25 touched a bystander before their first target cutoff. Every one of those 685 touch decisions earned a positive reward. In clip 200004 the gripper opened 9.75 mm of clearance at 3.90 s, earned +0.437 and later lifted the target. Its first target-tracking cutoff was at 16.96 s. In clip 200028 the corresponding figures were 7.77 mm, +0.463, 2.72 s and 23.68 s. A neighbor touch coincided with three of the 26 first cutoffs. The object pose determined those cutoffs. The measured shoves and their reward components are in `contact-audit/report.json`. [Private contact audit and shove table](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/2r97j9si)

Across the complete PPO run, 402,812 decisions ended with loaded jaw contact on a neighbor. A target tracking cutoff occurred on 1.37% of those decisions and 0.67% of the other decisions. Contact is more common in difficult configurations, and the measured frequencies alone cannot establish causality. The definitive termination inputs are target position, orientation and validity.

In the 120-trial held-out evaluation, the selected PPO touched neighbors in 114 trials before crossing a target cutoff. Of 4,136 such decisions, 4,132 earned positive reward. Their mean was +0.400 and their minimum was −0.164. Recomputing the object-only reward from the saved poses matched the GPU reward within 0.000001 per decision. The filmed success cleared 17.1 mm for the yellow brick and completed two distinct regrasps. The filmed failure cleared 8.3 mm for the white checkerboard brick, missed its second regrasp and never exposed its −Y face. [Watch both held-out rollouts](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/mebblwxd)

The original bank rejected both shove snapshots because its uniform 2 mm overlap limit was below observed jaw compression in the compliant solver. One scene also had a resting bystander overlapping the plate by 2.07 mm. Across 13,424 decision boundaries in the 24 training references, the 95th percentiles when touching were 3.37 mm for jaw-to-brick contact and 3.44 mm for a bystander against the plate floor or table. We used 3.5 mm for those pairs, retaining 2 mm for the other geometry pairs. The fraction passing the overlap check rose from 27.2% to 85.2% across those training boundaries. New GPU replays confirmed that both measured shoves pass. Admission also requires an accurate target pose, bystanders inside the plate, no airborne bilateral pinch on a wrong brick and subsequent survival. See `contact-audit/bank_contact_calibration.json` and `contact-audit/mjlab_shove_admission.json`.

Checkpoint 80 independently touched neighbors in 45/48 fresh validation trials before crossing its target-error threshold. All 1,634 such decision endpoints had positive rewards, averaging +0.408. Five trials showed a measured clearance before a target lift. In the filmed yellow-brick trial the teacher opened 15.86 mm of clearance at 3.20 s for +0.506. It lifted the target, then missed one face and the final hover. A separate trial exposed all six faces of the white checkerboard brick. [Watch the two policy rollouts](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/ycz5tix3)

In the checkpoint-120 survival bank, 108 of 2,136 confirmed policy states had force-bearing jaw contact with a bystander. Those states cover 72 training clips. This count reconstructs each saved state with its actual joint and object pose, velocity, target mass and last servo command. The normal-force threshold is 10 µN. The result is in `teacher-multiclip-object/bank_contacts_000120.json`.

The update-320 teacher lifted 47/48 targets and exposed all six faces in 26 trials. Twenty of those 26 missed the stable final hover. Nineteen of the twenty still had a continuous airborne pinch for the final 0.48 s, while 17 exceeded the 20 mm/s target speed limit. Across those twenty misses the median peak speed was 37.7 mm/s. The corresponding median peak in the demonstrations was 0.093 mm/s and every reference stayed below 20 mm/s. The median observed drift was only 2.0 mm. An object can remain close to the desired position while moving too quickly for a reliable handoff. This is consistent with the objective, whose signed progress term supplies zero reward on a stationary reference. [Update-320 physical audit](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/p3hh8zfp)

Holding the final six servo targets for another 0.8 s isolated how much settling matters. Each trial had to retain the target continuously. All six views and both distinct regrasps had to be complete by the original deadline. In 32 original update-320 trials with enough post-end footage, the number passing increased from 6 to 20. A fresh repeat on all 48 validation starts went from 7 to 17, with 11 gains and one loss. The selected update-80 teacher then went from 27 to 43 complete inspections on a separate paired set of 120 held-out trials. Completions with every bystander inside rose from 20 to 32. This before/after comparison uses the same continuous simulation for each individual trial. Repeated GPU rollouts of the same initial configuration can have different contact outcomes. The fixed-deadline evaluation remains the basis for checkpoint selection. [All 48 validation holds](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/3kki51sv) · [All 120 held-out holds](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/lbjwnlek)

## Paired teacher evaluation

The table uses seed 913557, all 24 held-out original placements, 48 fresh plate configurations and MuJoCo Warp in mjlab. All four controllers received identical initial joint and object states, target masses and handoff errors. The measured starting-height offset spanned −11.81 to +11.46 mm. Each cell is a count out of 48.

| Controller | Intended brick lifted | Cleared blocker then lifted | Six geometric views | Complete inspection | Complete with all other centers inside plate | Wrong brick lifted |
|---|---:|---:|---:|---:|---:|---:|
| Original commands alone | 42 | 3 | 11 | 7 | 7 | 0 |
| Original privileged tracker | 48 | 5 | 30 | 30 | 25 | 0 |
| New plate PPO throughout | 46 | 16 | 28 | 13 | 11 | 1 |
| New PPO for obstructed acquisition, original tracker afterward | 46 | 9 | 30 | 29 | 24 | 2 |

The last controller selected its actor from measured obstruction, target grip and bystander displacement. The 29 completions break down as 6/12 below −4 mm, 9/14 within 4 mm and 14/22 above +4 mm. Five trials both demonstrated a measured clearance and completed the entire inspection. The unrestricted plate PPO pushed at least one bystander center outside the 75 mm radius in 18/48 trials. Native CPU MuJoCo independently gave 7/24, 14/24 and 11/24 completions for the original commands, original tracker and full plate PPO. [mjlab audit](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/54xt28pi) · [Acquisition-only correction audit](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/ximpkpnn)

A lift requires force on both jaws, an airborne target center above 55 mm and at least 0.24 s of continuous evidence. A measured clearance requires contact with an initially interfering brick, at least 4 mm of displacement and clearance gain, and 8 mm of final jaw clearance before pickup. A full inspection requires six stable, ray-tested right-camera views across multiple grasps, two supported releases followed by reacquisition, and a final 0.48 s oriented hover. Wrong-brick lifts disqualify completion. These geometry counts measure opportunities for photography. In held-out case 33, the teacher opened an additional 11.4 mm of jaw clearance after a 10.3 mm low start and produced six accepted RGB crops of the baby-blue brick under simulated illumination bracketing. See `teacher-photos-blue/contact_sheet.png` and `teacher-photos-blue/photos.json` for the images and exposure settings. The earlier white-brick example is in `nominal/white-photos/`.

## Watching two decisions play out

Both 22-second videos in `teacher-long/videos-180/` replay the measured joint and six-brick poses at 2× speed. An oblique view of the plate and the fixed inspection camera are synchronized. The target is circled in the overview for the first two simulation seconds. The labels use measured contacts and the offline visibility audit. [Watch the update-180 rollouts](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/0oybgcay)

In case 103 the gripper starts 5.8 mm below its nominal hover over the white checkerboard brick. The gripper opens 10.0 mm of extra clearance, lifts the brick at 4.8 s, and sets it down at 16.9 s and 31.8 s. It achieves sustained lifts again at 24.2 s and 39.7 s. All six faces qualify and the brick remains held at the end. All five bystander centers stay in the plate. In case 73 the same PPO clears a blocker and lifts the baby-blue target. At the first regrasp pinch, its center is 23.3 mm from the reference XY, compared with 1.9 mm in case 103. It never makes a second sustained lift. Both Y faces are missing and the target ends on the plate. This checkpoint completed 11/48 validation layouts when allowed to control the entire inspection.

## Training and sensors

The main teacher ran 120 PPO updates × 256 worlds × 24 decisions, or 737,280 decisions, in **621.9 s** after initialization on an RTX 5060 Laptop GPU. The existing mixed bank had 92 training placements and 24 held-out placements. Full starts and survival-sampled intermediate starts used freshly drawn layouts. Target mass and inertia varied together by ±30%. A 128-world follow-up ran 32 × 32 decisions per world in **182.2 s**, adding a randomly directed 15–45 mN horizontal pulse to the held target for 80 ms. All 24 follow-up evaluation targets received a pulse. The original tracker and the pulse-trained teacher completed 18/24 and 10/24 full inspections on that fixture. [Plate PPO](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/s9d7i7bh) · [Disturbance training](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/k3e1byhp)

The two fixed cameras require registered RGB and metric depth. Both are on the robot’s right, at (340, −240, 215) and (110, −260, 230) mm in the base frame, with 45° vertical field of view. The wrist RGB camera is at (3, −65, −45) mm in the gripper frame and has a 65° vertical field of view. The external views are 96×64 and the wrist image is 64×64 for control. Inspection photos use the primary fixed camera at 640×480. The sensing pipeline varies specular appearance, glare, depth holes and missing frames. The modeled orange plate has a 75 mm radius, flat inner radius 69 mm and assumed 6 mm lip. The teacher’s original target placements cluster in the central part of the plate. Generalization to targets all around the rim remains unverified.

The frontend automatically identified the intended brick on 72/72 centered clean and reflective handoffs, and 71/72 severely corrupted handoffs. Its 95th-percentile XY errors were 4.1 and 4.4 mm for the two corruption profiles. The detector localized 403/432 obstacle or target instances within 15 mm. These are perception measurements. See `vision_audit.json` for occlusions, temporal tracking and color-specific breakdowns.

## Camera student

The final fit saw 184 independently seeded layouts and 81,296 labeled motor decisions. Of the 184 rollouts, 104 were full teacher trajectories, 48 were short on-policy grasp corrections and 32 were full mixed teacher/student trajectories. The placement- and layout-disjoint fit/validation split was 147/37 episodes. Measured start-height offsets spanned −11.79 to +11.72 mm. Target identities were 89 red, 26 yellow, 37 baby blue and 32 white checkerboard. Target identity and simulator states were used only for rendering, teacher labels or evaluation.

Deployment feeds 352 camera-derived features and 12 measured joint positions/velocities through a 192-unit encoder and a 192-unit GRU. The GRU outputs 16 bounded six-joint servo samples at 200 Hz per decision. The final variant also learns a future joint pose five decisions ahead from those same observations. Cameras update every two 80 ms decisions. Acquisition uses the initial jaw-midpoint XY derived from measured encoders. An uncertain initial target holds position, and `reset_for_hover()` clears the old visual identity and memory when the VLA retries. Running the trained actor on the same acquired pixels and encoders with the reference bank absent or replaced yielded identical moving commands. `deployment_verification.json` records the comparison.

New collections with the corrected teacher derive the student's handoff label from the measured visual and contact history. A positive label requires all six face dwells across grasps, two distinct supported reacquisitions, a sustained final hover, and no previous wrong-brick lift. The physical traces stay in the collection process. The saved student inputs remain camera features and encoders. On all 48 checkpoint-80 validation rollouts the terminal label agreed with the independent physical audit, including all 11 successes.

Four additional full camera sequences used the selected update-80 teacher, fresh reflective clutter and two upright and two sideways starts. They contain 2,438 motor decisions. The first sideways case earned nine predecision handoff labels and the other three earned zero. This collection verifies the new teacher-to-student data path. The student results below refer to the existing fit. [Camera sequences](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/72ou3kmw)

The bootstrap fit took **62.8 s** for 65 epochs. Its student lifted 0/8 on a closed-loop pilot. The second fit took **107.4 s** for 110 epochs. It lifted 0/24 under reflection or severe corruption. Adding a sensor-based initial pickup, which computes jaw targets online from the detected brick and arm calibration, gave 13/24 physical lifts and zero complete inspections with that second student. The final fit took **161.7 s** including local data loading, validation and W&B finalization. It selected epoch 155 of 165 at a held-out command RMSE of 0.0352 rad. These are optimization or fit times. Individual teacher-data collection shards took about 1–6 minutes and ran concurrently. [Final student training](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/sv55qmmd)

On 24 fresh layouts across all 24 held-out reference placements, the final GRU lifted 13/24 targets. A camera-guided first grasp followed by the same GRU lifted 14/24. Both controllers used identical starting states per case and received no reference trajectory. Neither completed a six-face inspection or signaled a final handoff in 56 s. The camera-guided controller obtained at most two geometric face views in a single episode. The first column below reports the final physical audit with bilateral airborne contact and a dwell requirement.

| Final student | Target lifts | Lifts with reflections | Lifts with severe corruption | Low / middle / high start lifts | Trials lifting a wrong brick | Full inspections |
|---|---:|---:|---:|---|---:|---:|
| Learned camera GRU | 13/24 | 6/12 | 7/12 | 5/8 · 2/6 · 6/10 | 1/24 | 0/24 |
| Camera-guided pickup then GRU | 14/24 | 8/12 | 6/12 | 3/8 · 4/6 · 7/10 | 0/24 | 0/24 |

The reflection and severe subsets used different layouts. Both controllers saw the same layout and camera corruption within each paired trial. The raw evaluator also records incidental single-jaw displacement. The wrong-brick counts above require both jaws and sustained loss of support. [Learned camera GRU under reflection](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/kcdazkh7) · [Camera-guided pickup under severe corruption](https://forge.coreweave.com/wandb/fsandco/so101-duplo-inspection/runs/gcvrwu7e)

## Reproduction

From the Studio checkout, use the environment containing MuJoCo, mjlab, MuJoCo Warp, rsl-rl, Torch and W&B. The following defines the paths used below.

```bash
export PYTHONPATH="examples/duplo_inspection:../mjlab/src"
export MUJOCO_GL=egl
p=artifacts/duplo_inspection/plate
r=artifacts/duplo_inspection/multiview/mixed/references.npz
w=artifacts/duplo_inspection/multiview/mixed/ppo/multiview_checkpoint_000180.pt
python examples/duplo_inspection/plate_references.py --scene "$p/scene.xml" --references "$r" \
  --output "$p/clutter-references" --seed 86510279 --workers 4
python examples/duplo_inspection/plate_reference_replay.py --scene "$p/scene.xml" \
  --source "$p/clutter-references/native_full.npz" --output /tmp/duplo-clutter-replay/mjlab_trajectories.npz
python examples/duplo_inspection/plate_contact_audit.py --verify-warp
python examples/duplo_inspection/plate_contact_audit.py \
  --policy-rollouts "$p/teacher-multiclip-object/validation-80/ppo_trajectories.npz"
python -m mjlab.tasks.duplo_grasp.plate_run train --reward-profile object --scene "$p/scene.xml" \
  --references "$p/clutter-references/augmented.npz" --reference-layouts "$p/clutter-references/native_full.npz" \
  --num-envs 512 --steps 24 --updates 400 --save-every 40 --sampler-log-every 20 --seed 810731 \
  --push-min-n 0.015 --push-max-n 0.045 --wandb-mode online --output /tmp/duplo-resident-ppo
python -m mjlab.tasks.duplo_grasp.plate_run eval --scene "$p/scene.xml" --references "$r" \
  --checkpoint "$p/teacher/plate_checkpoint_000120.pt" --warm-start "$w" \
  --num-envs 48 --record-limit 48 --seed 913557 --controllers zero warm ppo acquisition --output /tmp/duplo-plate-eval
python examples/duplo_inspection/plate_student.py eval --scene "$p/scene.xml" --references "$r" \
  --teacher-checkpoint "$p/teacher/plate_checkpoint_000120.pt" --student-checkpoint "$p/student-visual-feedback/student.pt" \
  --physics cpu --camera-every 2 --profile reflection --duration 56 --trials 12 --seed 104927 --output /tmp/duplo-student-eval
```

The evaluation CLI uses references to construct matched test fixtures and record diagnostics. `RawCameraController.act(packet, measured_joints, measured_velocities)` is the deployment entry point. Use `--visual-acquisition` in the evaluation command to test the camera-guided pickup front end. Raw states and actual issued motor targets are saved in each evaluation directory. `plate_audit.py` scores them independently of any reference phase. `planner/plate.json` records native MotionDisco and FARO contact-schedule checks on the shared six-body scene. FARO’s fixed-base optimizer has not been run.
