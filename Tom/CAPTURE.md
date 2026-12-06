# Collect a DUPLO dataset with the teleoperation arm

Open **Capture DUPLO Dataset.cmd** in Windows. The desk automatically opens the Innomaker wrist camera and both D415s. Keep the desk focused for the Space shortcut. Check the previews before collecting. **Swap side / top** corrects the two fixed view names if the mounts have changed.

Click **Record** to start a time-lapse of the desk, including the three previews, instructions and progress. Press **Space** as usual to collect dataset photos. Click **Stop recording** to save an MP4 in the selected dataset's `timelapses` folder. Two frames per second play back at 20 fps, so one minute becomes six seconds. Minimizing the desk pauses sampling. Closing the desk finishes the video.

## Start manual SO-101 teleoperation

1. Power the arms and connect their USB controllers to Windows. Open **Arm setup…**. With just the leader plugged in, click **Refresh ports** and select its COM port. Connect the follower, refresh again, and select its different port.
2. The leader file defaults to `Tom/my_awesome_leader_arm.json`. Browse for the follower's own calibration. If it has no file, choose **Calibrate follower…**, choose a new filename and follow the prompts in the console. Support the follower during calibration and when stopping because the joints release torque. Finish with **Save setup** if the setup dialog is still open.
3. Place the arms in similar starting poses, including their grippers. Click **Start teleop** and wait for **Teleop active**. The leader now drives the follower. Click **Stop teleop** or press **Esc** in the capture window to stop the arm loop. The cameras keep streaming.
4. With a brick held still, press **Space** as usual. When a recent joint sample is available, `capture.json` also contains the leader positions, measured follower positions, applied follower targets, and the sample's timing relative to the cameras. An unavailable sample is saved as `null`. This records individual poses for inspection. The GUI does not create continuous VLA demonstration episodes.

The arm worker runs LeRobot 0.4.4 with its Feetech driver in a separate Windows environment under `%LOCALAPPDATA%\DuploCapture\lerobot`. To recreate that environment on another PC, run the following in PowerShell.

```powershell
$runtime = Join-Path $env:LOCALAPPDATA 'DuploCapture\lerobot'
& "$env:USERPROFILE\anaconda3\envs\hackathon\python.exe" -m venv $runtime
& "$runtime\Scripts\python.exe" -m pip install "lerobot[feetech]==0.4.4"
```

## How much to collect

**Guided capture** starts with 90 healthy red poses. Read the instruction above the previews, hold the requested pose and press **Space** once. The desk saves Wrist, Side and Top together and then shows the next action. The header gives your stage, pose count and next group. Reopening the same dataset resumes at its first unfinished pose, including work saved with an earlier shot order. Turn off Guided capture for extra photos.

| Order | Healthy poses | Defective poses |
| --- | --- | --- |
| Red | 1–90 | 91–120 |
| Blue | 121–210 | 211–240 |
| White | 241–330 | 331–360 |
| Yellow | 361–450 | 451–480 |

**Your first five presses.** Use one healthy red brick. Take one pose at each step.

1. Put the brick in the center of the yellow plate, studs up, square to Side. Open the jaws above it so Top sees the studs. Hold still and press **Space**.
2. Grip that brick and lift it 12 cm above the plate center. Face one side toward Side. This is the front for this set. Hold still and press **Space**.
3. Turn the brick a quarter-turn to show its right face to Side. Hold still and press **Space**.
4. Turn another quarter-turn in the same direction to show the back. Hold still and press **Space**.
5. Turn again to show the left face. Hold still and press **Space**.

At shot 6 the desk asks you to start a new set on the left half of the plate. Use another healthy red brick if available. Each color has 18 five-view healthy sets followed by 6 five-view defective sets. For a side defect, face it toward Side for the front view. Set the brick down and regrasp whenever the jaws hide the requested face.

**Shots 481–490.** Empty the gripper and clear every brick from the previews. The desk asks for five empty-jaw poses around the center of the yellow plate, then five over its left half.

**Shots 491–500.** Keep the gripper empty and leave exactly one brick on the plate. Use red in the center (491–492), blue on the left (493–494), white on the right (495–496), yellow on the far half (497–498), then red near the front edge (499–500). For each pair, press **Space** with the jaws open beside the brick, then close them on air and press **Space** again.

| Kind | Per color | Across red, blue, white and yellow |
| --- | ---: | ---: |
| Poses of healthy target bricks | 90 | 360 |
| Poses of physically defective target bricks | 30 | 120 |
| Empty gripper, bare plates | — | 10 |
| Empty gripper, one brick on plate | — | 10 |
| **Total** | | **500 presses, 1,500 RGB images and 1,000 depth maps** |

One pose yields three related views. A different physical brick, orientation or acquisition session adds more evidence than repeated presses with the arm stationary. The goals count saved poses, not unique bricks or verified visible defects. Progress resumes from the dataset folder, and extra red photos cannot fill the quota for blue.

## At the station

1. Choose a **Dataset folder** or use the default repository folder `data/teleop_capture`. Use the brick shown in the prompt and keep it for the full set of views. Switch bricks between sets when you have others of the requested color and condition.
2. Before lifting, take a clear studded-top view. Use teleoperation to bring the brick to the inspection station. Change the grip or turn the brick to expose all four sides. Pause briefly for focus, then press **Space** once. Wait for the saved confirmation. Keep some realistic variations of distance, background, gripper occlusion and lighting, including reflections on white and yellow. Include equally varied good bricks.
3. For a defective brick, take both a view where the flaw is clearly resolved and a realistic angle where it is harder to see. The desk records the intended physical condition once per pose. Review the visible condition separately in each wrist and side RGB photo.
4. For either empty-gripper setup, verify the jaws are empty before pressing Space. When preparing YOLO polygons, outline every visible brick in the wrist and side images. Leave the annotation empty on a view showing zero bricks, even if another camera sees one.
5. For evaluation, set aside a few bricks and photograph them in a separate session. Reopening the app starts a new session automatically.

## What a keypress saves

Each completed pose gets its own folder under `captures/` with `wrist_rgb.png`, `side_rgb.png`, `top_rgb.png`, `side_depth.png`, `top_depth.png` and `capture.json`. The wrist U20 supplies color only. Each D415 supplies 16-bit depth aligned to its own color image. Multiply valid depth values by the camera's recorded `depth_unit_m` to get meters. Zero denotes missing depth. These maps can help check silhouettes and depth discontinuities. Flat marks and color changes can be visible only in RGB.

The desk streams full-resolution pictures where supported and scales previews to fit the window. It requests 1080p RGB on the D415s with a lower-resolution fallback and records the actual dimensions. The fixed cameras acquire depth at 640 × 480. Alignment maps those measurements onto the RGB grid. Space groups fresh frames by host receipt time, with at most 120 ms between the three receipts. These cameras run independently. Hold the pose until the save confirmation. If a camera is missing, too stale, or the write fails, the pose does not count.

## Classify wrist and side photos

Open **Classify DUPLO Photos.cmd**. The reviewer opens `data/teleop_capture` and starts with the wrist photos from the defective captures, followed by their side views. The 500-pose checklist produces 1,000 reviewable RGB photos. Click a brick to see it at full resolution.

Press **1** for a visible defect, **2** when the target is clear and its visible surface looks good, **3** when the target is absent from this view, or **4** when blur, occlusion or ambiguity prevents a decision. A clear back face of a damaged brick can receive **2**. A view labeled **3** may still contain other bricks. Each choice saves to `view_labels.sqlite3` in the dataset folder and advances. Use **Back** to change a choice or **Skip** to leave it for later. Reopening resumes at the first unanswered photo.

## Earlier plan for instance segmentation

The final held-brick inspector uses rectangular YOLO boxes and a grouped 289/82/129 pose split. See the [project README](README.md#how-we-built-the-dataset) for the dataset and training approach we used. The polygon-labeling workflow below describes the earlier segmentation experiment.

- **YOLO instance segmentation.** Outline each visible brick with one polygon, using the single class `duplo` for every color and condition. Include genuine empty images with no polygons. Use the wrist and side RGB images and keep both views of a pose together in the split. Use sessions with set-aside bricks for evaluation. Check the predicted masks around jaws and damaged edges. [Ultralytics segmentation format](https://docs.ultralytics.com/datasets/segment/)
- **Anomalib PatchCore.** Fit the memory bank only on confirmed healthy, usable masked RGB crops. Use the same crop and mask preprocessing at training and inference. For each color, one allocation of the 90 healthy poses is 60 for fitting, 12 for validation and 18 for testing. Allocate the 30 defective poses across validation and testing, for example 12 and 18. Prioritize keeping whole bricks and sessions together over exact counts. Set the threshold on validation data, then report missed visible defects, false alarms on normal crops, misses from YOLO, and unusable views on the held-out test set. [Anomalib PatchCore](https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/models/image/patchcore.html)

Decide which physical bricks and recording sessions belong to the final test before fitting either model. Use the same held-out groups for the entire pipeline. If there is only one damaged brick of a color, repeated poses still represent one defect example; obtain another physical example before claiming generalization. Raw capture folders still require annotation and crop preparation before training.

