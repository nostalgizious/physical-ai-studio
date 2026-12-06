# Vision student simulation footage

| Video | What drove the arm | Verified outcome |
| --- | --- | --- |
| [Blue target pickup](pickup/vision_student_successful_pickup.mp4?raw=true) | A recurrent camera policy used camera features and joint encoders to command all six joints directly. Reflection evaluation, seed 104927, case 3. | Both jaws held the target clear of the support from 4.88 to 7.68 s. This rollout qualified for pickup only. [Trial details](pickup/) |
| [Red brick inspection](inspection/six-face-handoff.mp4?raw=true) | The mixed robust vision student applied learned corrections to a reference motion. Severe sensor evaluation, seed 48217, held-out placement 1005, trial 45. | The inspection camera captured all six faces across multiple grasps. The arm held the brick steady and passed the sensor handoff check. [Trial details and face images](inspection/) |

The clean camera replays show recorded MuJoCo states. The top, side and wrist panels in the pickup video can also be downloaded individually. [Top](views/top.mp4?raw=true) · [Side](views/side.mp4?raw=true) · [Wrist](views/wrist.mp4?raw=true)

The originally requested W&B run, `fsandco/so101-duplo-inspection/xxmnca6w`, is a separate two-camera experiment. Its exported `model_0` recorded zero pinches, lifts and completions across four trials of 1,500 decisions each. Its later selected PPO descendant also recorded zero early acquisitions, endpoints and full-task successes on each of the 16-case nominal and offset evaluations. [Original run evaluation](../../../../artifacts/duplo_inspection/twocam/deployment/xxmnca6w/hover_model_0.json) · [Later checkpoint evaluation](../../../../artifacts/duplo_inspection/twocam/vision_student_wide_r2_ppo_from275_dec06/test/recovery_eval_final_seed982451.json)
