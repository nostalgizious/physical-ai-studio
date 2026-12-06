# Inspection camera rig

These are actual MuJoCo camera frames from the certified contact-executed
reference trajectory. The source scene is
`artifacts/duplo_inspection/multiview/scene.xml`. The derived
`scene_sensors.xml` adds two optical cameras and preserves all physical bodies,
contacts, joints, actuators, mass properties, and solver options. An integration
test checks identical state after every step of a 50-step rollout.

- Primary metric depth uses the original `inspection` camera at
  `[0.34, -0.24, 0.215]` metres, with its original extrinsics and 45 degree field of view.
- Auxiliary metric depth uses `depth_aux` at `[0.11, -0.26, 0.23]`, looking toward
  `[0.235, 0, 0.105]`. Both external cameras are on the robot's right, negative Y.
- `wrist_rgb` is fixed to the existing gripper camera bracket at gripper-local
  `[0.003, -0.065, -0.045]`, looking toward `[0.003, 0, -0.100]`, with a 65 degree field of view.

`sensor_audit.json` contains camera intrinsics and world extrinsics at the final
held grasp, shape confidence, valid depth fractions, sensor usability, and timing.
In this capture the table-plane median error is 2.86 mm for the original camera
and 2.49 mm for the auxiliary camera. The low-resolution renderer has a small
plane-depth bias; this check establishes metre units and camera calibration to
within 5 mm. Capture took 7.8 ms per pose with persistent software EGL contexts
on the second run (26 ms on the first run). Actual hardware accuracy and latency
have not been measured.

`clean_views.png`, `reflection_views.png`, `severe_views.png`, and
`blackout_views.png` have six rows: pregrasp, lift, top, underside, side, handoff.
The four columns are wrist RGB, its detected outer contour, primary depth, and
auxiliary depth. Depth is a false-color display of the original metric array;
black means unavailable/out of the configured 0.025–1.2 m range. Raw capture
retains the renderer's far-plane values. `camera_samples.npz` contains only depth,
RGB, and display phase names; it does not contain qpos or brick state.

The wrist detector is calibrated for **red plastic**. It joins neutral highlights
to red chroma seeds, fills internal holes, and measures outer shape confidence.
Yellow/orange robot pixels are excluded. Other brick colors require color
calibration and revalidation. This does not estimate an oracle object pose or use
geometry IDs. Severe glare or complete sensor loss deliberately lowers confidence.

The native observation contract is `depth: float32[...,2,48,64]` metres and
`wrist_rgb: uint8[...,64,64,3]` in RGB order. `encode(raw)` returns
`float32[...,272]`: 256 pooled depth/validity features and 16 wrist contour features.
It accepts saved camera arrays and has no MuJoCo dependency. `quality(raw)` reports
camera transport quality separately from brick shape confidence. Both lost depth
views and lost wrist input yield `usable=False` and zero features.

`augment(raw, profile, seed, step)` copies the raw arrays. Profiles are `clean`,
`reflection`, `severe`, and `blackout`. Reflection adds exposure, neutral glare,
noise, quantization, rectangular depth holes, and missing depth at discontinuities.
Severe adds larger holes, independent losses, and eight-capture common outages.
Advance `step` per capture and keep `seed` fixed within an episode for repeatable
temporal bursts. Blackout explicitly removes every sensor for fail-closed tests.

Reproduce from the repository root with a Python environment containing NumPy,
SciPy, MuJoCo, and Pillow:

```bash
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 uv run --no-project --python /tmp/duplo-test-env/bin/python python examples/duplo_inspection/inspection_sensors.py
PYTHONPATH=. MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 uv run --no-project --python /tmp/duplo-test-env/bin/python python -m pytest --import-mode=importlib -q tests/unit/duplo_inspection/test_inspection_sensors.py tests/integration/duplo_inspection/test_inspection_sensors.py
```
