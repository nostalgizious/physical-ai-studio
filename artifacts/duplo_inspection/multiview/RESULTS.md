# SO-101 inspection training runs

The controller takes a 2×2 DUPLO from an open approach, presents the studs, underside and four walls to a fixed camera on the robot’s right, then holds the part in an oriented hover for the VLA. The physically executed sequence takes 42.7 s from upright and 54.8 s from the trained sideways approach. Camera holds can extend either sequence. The VLA owns the bin decision, transport and release.

Paths below are relative to `artifacts/duplo_inspection/multiview/`. Reproduction commands and the camera contract are in `examples/duplo_inspection/INSPECTION.md` at the Studio root.

**Watch `demo/inspection.mp4`** for an end-to-end sideways inspection under severe reflections. The video shows the primary camera and the actual images accepted for the defect detector. The camera selector chose the motion. A fresh physics replay of the 12,000 motor targets reproduced the measured joints, brick pose and post-command contact flags exactly. All six detector crops contained the full visible brick silhouette, met their target-face geometry thresholds, and had less than 10% white clipping on the visible part. The original 640×480 exposures, cropped PNGs, joint trajectory, timestamps and per-face measurements are in `demo/`.

## Privileged residual control

| Evaluation in mjlab | Scripted reference | Residual PPO |
|---|---:|---:|
| Upright, 20 nominal placements | 20/20 | 20/20 |
| Upright, 320 disturbed trials, up to 6 mm lateral error and ±25% mass | 183/320 | 319/320 |
| Upright, wider test, up to 12 mm lateral error and ±35% mass | 126/320 | 304/320 |
| Mixed bank, 24 nominal placements | 24/24 | 24/24 |
| Mixed bank, 200 disturbed upright trials | 100/200 | 200/200 |
| Mixed bank, 40 disturbed sideways trials | 20/40 | 35/40 |

Each cell counts a complete inspection with two or more supported regrasps, six exposed local faces and a stable, held, oriented finish. An independent scorer uses measured states, contacts, occlusion and a dwell window. The first teacher, the wider-randomization teacher and the mixed teacher ran for 120, 160 and 180 PPO updates respectively at 4,096 worlds × 24 decisions. Total training was 45,219,840 decisions. The first teacher scored 256/320 in the wider test. The wider teacher adds acquisition feedback from the fingertip Jacobian. The geometric feedback alone scored 236/320. Training used the local `dex_tracking` survival sampler.

`mixed/ppo/multiview_checkpoint_000180.pt` is the teacher for the mixed student. The corresponding bank `mixed/references.npz` contains 92 training and 24 evaluation placements. The upright bank has an 80/20 split. The 16 additional long references begin on the local +X face with studs pointing toward world −X. All trajectories use a free block with simulated forces at the jaws and table. Symmetry-equivalent physical probes also completed two examples from each of the other lateral support directions. Four inverted probes remained unsuccessful. See `evaluation/full_task_eval.json`, `stress/full_task_eval.json`, `mixed/evaluation/full_task_eval.json` and `challenging_starts/equivalent_search/audit.json`.

## Optical student

The residual student has 56,070 parameters. It observes metric depth and validity from two fixed cameras on the right, a compact contour from the RGB camera on the gripper, and 30 robot measurements and command values. The 12.5 Hz student receives fresh camera packets at 6.25 Hz and adds its correction to 200 Hz motor targets. It receives no object pose, contact state or future object trajectory. Teacher actions come from PPO in physics. DAgger adds teacher labels at states reached by the student. All descendants of a placement share its train/validation assignment.

| Upright full-start evaluation, 80 trials each | Clean images | Moderate reflections | Glossy material, harsh lights and severe sensor corruption |
|---|---:|---:|---:|
| Teacher with the same optical handoff gate | 80/80 | 80/80 | 77/80 |
| Student trained on clean images | 79/80 | 0/80 | 0/80 |
| Reflection-augmented student | 80/80 | 79/80 | 52/80 |
| Reflection student with on-policy DAgger labels | — | 80/80 | 56/80 |
| Student trained with severe glare and single-modality dropouts | — | 79/80 | 76/80 |

These paired MJWarp trials compare the controllers on the scheduled evaluation command for each placement. They include 20 nominal starts and 60 starts with disturbed placement, mass and force. Handoff also requires a usable sensor packet at the terminal frame. In the harsh condition the final student physically completed 79/80, with a usable handoff on 76. The privileged teacher physically completed all 80. Under total blackout every handoff was withheld. One diagnostic deliberately kept the nominal motion advancing without cameras and found 73/80 physical completions with the DAgger student. The live camera controller has a separate hold-and-resume test below.

The upright robust fit used 170,880 decision labels from 320 physical rollouts. The mixed robust fit used 152,820 decision labels from 276 physical rollouts, including 92 disturbed student-driven trajectories under a shiny rendering material. Camera artifacts include pose-dependent specular highlights, spatially correlated depth holes, range errors, exposure changes and simultaneous sensor loss. See `student/models_robust/`, `mixed/student/robust/`, the `collection.json` files, and the `face_scores/full_task_eval.json` files in the corresponding evaluation directories.

In a separate paired CPU MuJoCo ablation, the upright student completed 38/40 full motions with only the two depth streams, and 38/40 with only wrist RGB. The teacher completed 39/40 on these same 20 nominal and 20 disturbed cases. These motion tests kept the reference clock advancing. The protected handoff also needs a registered inspection photo and depth evidence at the jaws. See `student/ablation_depth_only/` and `student/ablation_wrist_only/`.

The mixed MJWarp comparison used **120 paired trials** with seed 48217. These comprise 24 nominal starts, 80 disturbed upright starts and 16 disturbed sideways starts. The disturbances used up to 8 mm lateral error, ±30% mass and a 15–50 mN horizontal pulse.

| Mixed controller | Moderate, six faces and usable terminal sensor | Severe, six faces and oriented hover | Severe, also usable terminal sensor |
|---|---:|---:|---:|
| Privileged PPO | 115/120 | 116/120 | 102/120 |
| Initial reflection-augmented student | 119/120 | 59/120 | 55/120 |
| Mixed robust student | **119/120** | **116/120** | **101/120** |

The mixed robust student completed all 16 disturbed sideways cases in moderate reflection. Under severe glare 11/16 disturbed and 3/4 nominal sideways cases qualified for handoff. In 15 severe trials the student completed the physical sequence but the sensor gate withheld handoff. Physical starts, impulses, masses and placement offsets matched across the two optical runs. One of the 120 independent GPU teacher replays diverged at contact and changed the full-task outcome. These paired comparisons use each evaluation reference as the commanded motion. The live tests below let cameras choose the training reference and request each frame. See `mixed/student/eval_reflection/face_scores/full_task_eval.json` and `mixed/student/eval_severe/face_scores/full_task_eval.json`. A continuous student rollout and its six measured poses are in `mixed/student/eval_severe/evidence/example/`.

## Fresh cameras during a physical inspection

The live CPU MuJoCo controller selects a training reference from a measured approach and a calibrated depth estimate, takes actual inspection-camera crops and checks the position of the visible part against the measured jaw midpoint. The live cases vary mass by ±25% and initial X/Y by up to 2/6 mm. The independent physics scorer runs afterward. During camera loss the nominal clock stops and the arm repeats the last six servo targets. The jaw remains closed during held inspections.

| Camera condition in the live session | Qualified six-view handoffs |
|---|---:|
| A 1.6 s saturated inspection frame, trained robust student | 12/12 |
| Sustained severe glare, fixed direct lights, normal exposure | 0/12 |
| Switch direct lamps off for a fresh frame, first implementation | 6/12 |
| Use both calibrated depth views and repeat the lift exposure | 8/12 |
| Add exposure bracketing and allow for the projection of the jaw midpoint near a face edge | 12/12 |
| Repeat the complete acquisition procedure on a fresh seed | 12/12 |
| Fresh seed with exposure bracketing alone, direct lights on | 0/12 |
| Sideways from the mixed bank with the complete acquisition procedure | 8/8 |

The first 12 severe trials were development cases. The fresh 12 used seed 736951. All reported ready handoffs also passed the independent physics audit. The paired images `student/session_robust/severe_bracket/retake_direct.png` and `retake_diffuse.png` were captured at the same pose. The second image is a new exposure. On this shiny optical setup the direct light needed to be switchable. External depth is still noisy in the alternate-light model. The last two studies used 4 distinct sideways placements or 12 distinct upright placements, with fresh perturbations. Under permanent camera loss at approach or while holding a lifted brick the controller withheld 10/10 handoffs, with a maximum change of 0 radians in commanded targets during holds. See `student/session/`, `student/session_robust/` and `mixed/student/session_side/`.

The final photo audit uses each exposure's exact timestamp, independent face visibility, and the simulated visible part silhouette. A color-based crop in a development trial kept only 88.8% of a shadowed wall. The delivered crop now includes the projected volume of the known brick around the measured jaws after color and depth verification. On replay, the same crop contained 100%. In the following cohorts, every ready handoff passed all six photo and motion checks. Every delivered crop contained the entire visible silhouette and had less than 15% white clipping on the brick. Trials reuse held-out placements with different perturbations.

| Start information and camera condition | Certified handoffs | Accepted photos | Report under this directory |
|---|---:|---:|---|
| Upright family supplied, severe | 12/12 | 72 | `student/session_robust/full_frame_fresh/` |
| Supported sideways family supplied, severe | 8/8 | 48 | `mixed/student/session_side/full_frame/` |
| Cameras choose, moderate, upright and sideways | 12/12 and 4/4 | 96 | `mixed/approach/full_frame_*_moderate/` |
| Cameras choose, severe, sideways | 5/8 | 30 | `mixed/approach/full_frame_side/` |
| Cameras choose, fresh severe seed 845219, upright and sideways | 12/16 and 8/12 | 120 | `mixed/approach/full_frame_*_severe_fresh/` |
| Same fresh severe starts, second observation under diffuse light when uncertain | **15/16 and 9/12** | **144** | `mixed/approach/retake_fresh_{upright,side}/` |

## Starting orientation from cameras

The pregrasp selector was trained with 910 simulated starts across seven orientation groups, including inverted and oblique placements. Arm placements assigned to confidence calibration were disjoint from the fitting placements. In the first independent set of 252 starts, moderate glare yielded 66 appropriate acquisition choices for 72 supported starts, 180 correct reposition requests, five deferrals and one unnecessary reposition. Severe glare yielded 38 appropriate acquisitions, 162 correct reposition requests, 49 deferrals and three unnecessary reposition requests. There were zero incorrect acquisition choices in that set. All 252 blackout cases waited for new evidence.

In the eight sideways trials under severe glare, two deferred before descent and one reached a final lift that the cameras could not confirm. A separate 12 inverted starts and 12 sideways starts facing the wrong direction requested repositioning before descent. Four complete blackouts waited. See `mixed/approach/orientation_eval.json` and the `mixed/approach/live_*` session reports.

The camera driver can keep the open approach stationary for a second observation under diffuse lighting when the first eight packets are inconclusive. This adds at most 1.28 s and keeps the original two-packet confidence requirement. It raised the development sideways result to 6/8. On the 28 fresh severe-glare trials it raised independently certified handoffs from 20 to 24, with all 144 selected photos passing. Of the four withheld cases, one upright start remained uncertain, two supported sideways starts unnecessarily requested repositioning, and one sideways grasp requested recovery after descent. In a further 96 severe trials, all 32 inverted, 32 east-facing and 32 north-facing starts requested repositioning before descent. Twelve complete blackouts returned `observe_again`. See `mixed/approach/retake_*/session_eval.json`.

On a second, paired 336-start set, the selected conservative rejection thresholds issued 90 of 96 supported programs in moderate glare and 58 of 96 in severe glare. Neither condition triggered a wrong program. A two-packet threshold calibration admitted 81 supported programs in severe glare and two incorrect acquisitions. The conservative checkpoint in `mixed/approach/approach.pt` remains the one used in live evaluations. See `mixed/approach_confirm/orientation_eval.json` and `mixed/approach_consensus/orientation_eval.json`.

## Failed grasps and externally authorized retries

The hard-start corpus includes 52 continuous episodes, 83 attempts, 41 failures, 31 externally requested retries and 27 successful retry grasps. Corrupted poses, failed attempts and four exhausted retries remain in `challenging_starts/`. A valid VLA request names the current attempt and supplies a new request ID. The live recovery checks that the part is supported before opening and retracting the jaws.

The learned visual verifier was tested on 96 lift windows from 60 disjoint episodes. With moderate glare it confirmed all 47 physically successful grasps, identified 39 of 49 failures and deferred the remaining 10. Under severe corruption it confirmed 34/47 successful grasps and incorrectly reported one as failed. Total optical loss deferred all 96. See `vision_retry/evaluation.json`.

In a live retry experiment all six deliberately missed, supported parts were successfully picked up following a fresh request. In the wider exploratory set one part snagged on a single jaw and was incorrectly called held. A small holding-motion probe rejected that same snag and accepted a paired bilateral grasp. The subsequent snag retry still failed. See `student/visual_retries/campaign_audit.json` and `student/visual_retries/camera_evidence.png`.

## Transfer limits

All results are simulated. The brick has a rendered hollow LDraw underside and an exterior collision approximation with solid studs. The nominal mass is 3 g. The wrist contour and inspection-color checks were calibrated for red plastic and a yellow arm. The optical tests use known camera calibration, a fixed tabletop work area and synchronized packets. An unmarked square brick exposes its orientation up to quarter-turn symmetry. Absolute side identity requires a known initial orientation or a visible distinguishing mark. The reported face criteria evaluate visibility of the cavity opening and exterior walls. No result measures defect-classifier accuracy, real grasp forces or real sensor errors.
