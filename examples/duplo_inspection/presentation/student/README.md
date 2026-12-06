# SO-101 vision student simulation footage

Both files are 1280×720, 12.5 fps H.264/yuv420p MP4 with a fast-start index. Each frame combines **the same simulation instant** from the fixed overhead camera (`cam_high`), fixed side camera (`cam_low`), and robot wrist RGB camera (`wrist_rgb`). All six robot joints are driven by the listed vision-student policy. The simulation uses `artifacts/duplo_inspection/twocam/plate_scene.xml` and `bank_wide/references.npz`; no physical robot recording is used.

| File | Controller and source | Episode | Observed outcome in the 12 s excerpt |
| --- | --- | --- | --- |
| `xxmnca6w_case0.mp4` | W&B `fsandco/so101-duplo-inspection/xxmnca6w`, iteration 0, `vision_student_rgb_noref_clock_wide_h100/model_0.pt` (SHA-256 `4ad730b1e628152a314aed7e34f02aa16ff639f0db6e483a0bd1842d299a5534`) | evaluation seed 9671, case 0 | Robot approaches the block. No target pinch, sustained lift, or task completion in the excerpt. |
| `later_student_case6.mp4` | Later selected RGB vision student, `vision_student_wide_r2_ppo_from275_dec06/selected_student.pt` (SHA-256 `ced00608020191f1dfbefe8f65bda35eb17d0e41ea92bf771c23a4cdbc216c37`) | evaluation seed 982451, case 6 | Robot approaches the block. No target pinch, sustained lift, or task completion in the excerpt. |

The matching `.json` files record the exact episode IDs and measured milestone events. `artifacts/duplo_inspection/twocam/deployment/xxmnca6w/selection_0.json` connects the original W&B run to its checkpoint. `artifacts/duplo_inspection/twocam/vision_student_wide_r2_ppo_from275_dec06/result.json` identifies the later selected checkpoint. The [completed six-face inspection](../six-face-inspection-4x.mp4?raw=true) used a separate controller.

To render the clips again, first fetch the wide reference bank and teacher with the `--with-sim-inputs` command in the [deployment guide](../../DEPLOY.md). Run the following from the Studio checkout using the companion mjlab environment on a CUDA device.

```bash
export PYTHONPATH=examples/duplo_inspection:../mjlab/src MUJOCO_GL=egl
PY=${MJLAB_PYTHON:-../mjlab/.venv/bin/python}
$PY examples/duplo_inspection/presentation/student/render_student.py --checkpoint artifacts/duplo_inspection/twocam/vision_student_rgb_noref_clock_wide_h100/model_0.pt --output examples/duplo_inspection/presentation/student/xxmnca6w_case0.mp4 --seed 9671 --case 0 --decisions 150 --label 'W&B xxmnca6w / model_0'
$PY examples/duplo_inspection/presentation/student/render_student.py --checkpoint artifacts/duplo_inspection/twocam/vision_student_wide_r2_ppo_from275_dec06/selected_student.pt --output examples/duplo_inspection/presentation/student/later_student_case6.mp4 --seed 982451 --case 6 --decisions 150 --label 'Later vision student / selected'
```

Checked with FFprobe and a full FFmpeg decode: both have 151 frames, duration 12.08 s, H.264, yuv420p, 1280×720. Representative frames were inspected visually.
