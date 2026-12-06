# SO-101 inspection media

[Download the slide media ZIP](slide-media.zip?raw=true) for the videos, individual pictures and source notes.

The vision-student clips show what each camera saw on the same simulation step. The six-face clip shows a completed inspection using a separate controller. The anomaly images come from the team's physical brick inspection.

| File | What you can show |
| --- | --- |
| [Original vision student, three views](student/xxmnca6w_case0.mp4?raw=true) | 12 seconds at real time. Checkpoint `xxmnca6w/model_0` approaches the brick. The top, side and wrist views stay synchronized. This episode records no pinch or lift. |
| [Later vision student, three views](student/later_student_case6.mp4?raw=true) | 12 seconds at real time from the later selected checkpoint. The student approaches a different layout and records no pinch or lift in the excerpt. |
| [Completed six-face inspection](six-face-inspection-4x.mp4?raw=true) | 15 seconds at 4× playback. A camera-selected inspection routine with the mixed residual student reorients the brick, captures six faces and reaches handoff in simulation. The right panel fills with actual accepted camera crops. |
| [Physical anomaly, mask and heatmap](anomalies/contact_sheet.png?raw=true) | A slide-ready comparison. The physical red brick has a dark surface mark. The team's slide reports a PatchCore score of 56.3 against a threshold of 46.1. The fourth panel is a simulated unmarked reference. |

For slide layout, the original student's [top](student/views/top.mp4?raw=true), [side](student/views/side.mp4?raw=true) and [wrist](student/views/wrist.mp4?raw=true) panels are also available as separate MP4s with the same timing. The [individual anomaly images](anomalies/) retain their original resolution. The [student notes](student/) include both checkpoint hashes, seeds, measured outcomes and rendering commands.

The accelerated inspection clip uses [the original one-minute replay](../../../artifacts/duplo_inspection/multiview/demo/inspection.mp4?raw=true). The run used seed 64137, held-out placement 1000 and the mixed robust student on a camera-selected motion program. The [session result](../../../artifacts/duplo_inspection/multiview/demo/session_eval.json) and [replay audit](../../../artifacts/duplo_inspection/multiview/demo/replay_audit.json) record five supported regrasps and a validated handoff.

![Camera views from the original vision student](student-views.jpg)

![Physical surface mark with detector outputs and a simulated reference](anomalies/contact_sheet.png)
