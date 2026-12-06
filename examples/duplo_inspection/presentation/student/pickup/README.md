# Direct camera student picks up the blue target

The student uses camera features, measured joint positions and velocities, and its recurrent memory to command all six joints. The video starts 1.60 s into a held-out simulation trial, shows the target rise from the plate and ends at 7.52 s with the blue brick still in the gripper. Both jaws maintained contact without support from 4.88 through 7.68 s. The brick's center reached 13.68 cm above the scene origin. [Pickup video](vision_student_successful_pickup.mp4?raw=true) · [Still image](poster.png?raw=true)

The full 56-second trial qualified for a target pickup only. It recorded zero wrong-brick lifts. Across this reflection evaluation the same checkpoint lifted the target in 6 of 12 trials and completed zero six-face inspections. This video shows case 3, seed 104927, placement 15, layout seed 303589622. [Independent audit](../../../../../artifacts/duplo_inspection/plate/final-direct-reflection/plate_audit.json) · [Source hashes and trial measurements](evidence.json)

Each panel is a clean render of the same saved state. Top and side are observer views. Wrist uses the policy camera's geometry. The original policy received wrist and fixed-camera features with simulated sensor corruption. The H.264 MP4 contains 75 recorded states at their native 12.5 fps and plays for 6.00 s.

To reproduce the clip, run the following in the Studio checkout with the Python environment used for the SO-101 simulation. The checkpoint, rollout archive, scene and audit are included on this branch.

```bash
MUJOCO_GL=egl python examples/duplo_inspection/presentation/student/pickup/render_pickup.py
```
