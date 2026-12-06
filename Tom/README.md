# SO-101 DUPLO anomaly inspection

**Double-click [Inspect Held DUPLO.cmd](Inspect%20Held%20DUPLO.cmd) for the final program.** This Windows app inspects the DUPLO being carried by the gripper. It shows the wrist and side feeds, the selected brick in each view, its color, the anomaly heatmaps and a joint verdict. It also has SO-101 teleoperation and can record a complete pick, rotate and place run. The launcher uses the `hackathon` Conda environment on the rig PC. [Open an example inspection report](../data/inspection_runs/analysis_20261206_071807_526493/report.html)

## Run a test

1. **Try it with a recording.** Click **Play example** for a quick preview. For a complete review of your own footage, choose **Analyze two videos**, select wrist first and side second, and keep the matching timestamp CSVs beside the videos.
2. **Prepare the rig for a live test.** If Physical AI Studio in WSL owns the devices, end any active Studio session and run the following in PowerShell from the repository root. To switch back to WSL later, double-click the same two launchers without arguments.

   ```powershell
   & ".\Tom\Connect Studio Arms.cmd" Windows
   & ".\Tom\Connect Studio Cameras.cmd" Windows
   ```

3. **Move and record.** Open **Arm controls**, align the leader and follower, then click **Start teleop**. The saved setup uses the leader on **COM10** and the follower on **COM11**, each with its own calibration file. Click **Record live run**, wait for the timer, then pick up, rotate and place the brick. **Stop teleop** or **Esc** in the inspector or arm window stops arm control.
4. **Review the run.** Click **Finish & analyze**, then **Open results**. The app checks the saved timeline at 10 samples per second. The report has a playable annotated video, clickable alert intervals, peak heatmaps and a CSV of both camera scores. Gaps in synchronized coverage are marked. [Saved runs](../data/inspection_runs/) · [Full operator guide](held_inspection/README.md)

## How we built the dataset

We collected **500 poses across two sessions** using the SO-101 leader and follower. A pose is one press of **Space** in the capture desk. Each press saved three RGB photos together and aligned 16-bit depth from the two fixed RealSense cameras. That produced **1,500 RGB photos and 1,000 depth images**. The final model uses the **1,000 wrist and side RGB views**. The top view and depth images remain available for other experiments. [Capture guide](CAPTURE.md) · [Raw captures](../data/teleop_capture/captures/)

| Guided capture condition | Poses |
| --- | ---: |
| Healthy brick (90 each in red, blue, white and yellow) | 360 |
| Defective brick (30 each in the same four colors) | 120 |
| Empty gripper and empty plate | 10 |
| Empty gripper with a brick left on the plate | 10 |
| **Total** | **500** |

1. **Follow the shot list.** We worked through red, blue, white and yellow in order. For each five-pose set, the operator started with the brick studs-up on the plate, then lifted and turned it to show its front, right, back and left faces. Pickup locations and starting angles varied. The two empty-gripper conditions let us check whether the detector would select a brick resting on the plate. [Guided sequence](src/perception/datasets/shot_list.py)
2. **Review what each camera could see.** In **Classify DUPLO Photos**, we labeled the wrist and side images independently as `visible_defect`, `no_visible_defect`, `no_target` or `uncertain`. A mark could face one camera while the other saw clean plastic. The counts above come from the capture instructions. During review, the side camera showed a defect in four poses scheduled as empty scenes. Each pose folder contains its images and `capture.json` with session, condition, color and timing. Per-view decisions are in the [review database](../data/teleop_capture/view_labels.sqlite3).
3. **Split by capture group.** We kept both cameras and neighboring poses from the same guided set together, yielding **289 training, 82 validation and 129 test poses**. A physical brick could appear in multiple sets. We used validation to choose models and cutoffs. The saved manifest identifies every pose, both view labels, the source files and its split. [Split code](held_inspection/dataset.py) · [Frozen manifest](../data/teleop_capture/held_inspection_v1/manifest.json)

## How the final inspector makes a decision

1. **Locate the carried brick.** YOLO11n detects one class, `held_duplo`, in each camera. We trained it with box proposals from the earlier detector, hand-annotated side views and background examples. Its output is a rectangular crop. Gripper or background pixels inside the rectangle can still influence the result.
2. **Score the surface.** Anomalib PatchCore learned healthy appearance from **220 wrist crops and 205 side crops**. A separate classifier for each camera learned from **34 wrist and 36 side training points** placed on visible marks. It combines distance to healthy patches, local contrast and image features. The five strongest interior heatmap cells determine the view score. [Marked training points](held_inspection/mark_points.txt)
3. **Combine the views.** **Red** means either camera reached its cutoff. **Green** requires both cameras to find the held brick and score it below cutoff. **Amber** means another view is needed, including an empty grasp. The heatmap shows where the model found evidence. A score of zero is the alert boundary. [See a white brick flagged by the side camera](../data/teleop_capture/held_inspection_v1/surface_v2/side-alert.png)

On the 129-pose test split, the final inspector **caught 40/40 defective poses** and **flagged 8/80 healthy poses**. It cleared 69 healthy poses, requested another view for three, and abstained on all nine empty grasps. The previous two-camera inspector caught 38/40 and flagged 23/80. These are repeated poses from the recorded rig. In a separate experiment that excluded the entire red session from training and calibration, the model caught **18/30** red defects and flagged **27/90** healthy red poses. Fresh bricks and recording sessions are the next test of reliability. [Four-color test results](../data/teleop_capture/held_inspection_v1/surface_v2/test_standardized.json) · [Withheld-session results](../data/teleop_capture/held_inspection_v1/surface_v2/red_session/test_standardized.json)

## Main files

| What you want to do | Start here |
| --- | --- |
| **Run or change the final anomaly tester** | **[Inspect Held DUPLO.cmd](Inspect%20Held%20DUPLO.cmd)** opens [viewer.py](held_inspection/viewer.py). [model.py](held_inspection/model.py) exposes `HeldInspector.inspect(wrist_bgr, side_bgr)`. [process_run.py](held_inspection/process_run.py) scores recordings and writes the report. |
| Collect and label another set | [Capture DUPLO Dataset.cmd](Capture%20DUPLO%20Dataset.cmd) opens the [capture desk](src/perception/datasets/rig_capture_app.py). [Classify DUPLO Photos.cmd](Classify%20DUPLO%20Photos.cmd) opens the [per-view reviewer](src/perception/datasets/review_views.py). |
| Reproduce the models | [train_detector.py](held_inspection/train_detector.py) trains YOLO, [experiment.py](held_inspection/experiment.py) fits the healthy PatchCore memories, [train_surface.py](held_inspection/train_surface.py) fits the surface classifiers and [compare_surface.py](held_inspection/compare_surface.py) evaluates and activates them. [Training commands](held_inspection/README.md#files-and-reproduction) |
| Find the weights used by the GUI | [deployment.json](../data/teleop_capture/held_inspection_v1/deployment.json) selects the detector, per-camera PatchCore folders and released surface classifiers. Keep the [experiment folder](../data/teleop_capture/held_inspection_v1/) with the project on the rig PC. |
| Work on teleoperation | [teleop_panel.py](src/motion/teleop_panel.py) handles setup and Start/Stop. [so101_worker.py](src/motion/so101_worker.py) checks calibration and starting poses, then drives the follower. [Leader calibration](my_awesome_leader_arm.json) · [Follower calibration](my_awesome_follower_arm.json) |

For the broader robot-learning approach, see [DUPLO sorting pipeline](DUPLO%20sorting%20pipeline.pptx) and [How the SO-101 learns to sort DUPLO](How%20the%20SO-101%20learns%20to%20sort%20DUPLO.pptx). The earlier [Inspect DUPLO.cmd](Inspect%20DUPLO.cmd) has its own [inspection guide](INSPECTION.md). Camera calibration and the first single-camera anomaly experiments are in the [earlier perception guide](PERCEPTION_BASELINES.md).
