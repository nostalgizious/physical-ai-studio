# Held DUPLO inspector

Double-click **Tom / Inspect Held DUPLO.cmd** in File Explorer. The launcher uses the Windows `hackathon` Conda environment. The first screen runs the trained models on a held-out wrist/side photo pair.

- **Next defect** jumps to a photo pair you labeled defective. **Previous** and **Next** step through the test set. The text below the images shows your labels in wrist, side order.
- **Play example** opens the paired recording in this PC's Downloads folder. **Open two videos** asks for your wrist recording first and your side recording second. Keep the recorder's matching timestamp CSVs beside the video files. The viewer matches the nearest frames by host time, including across different frame rates. For ordinary constant-frame-rate videos without timestamps, trim both to the same starting instant. Use **Pause video** to inspect a heatmap. Playback ends with the shorter recording.
- **Live cameras** opens the Innomaker wrist camera and the D415 side camera chosen by the capture desk's saved side/top assignment. Close other software that holds the cameras. The viewer waits for fresh RGB frames with at most 150 ms between them. **Stop** releases the feeds. You can use the viewer without starting teleoperation.
- **Avg** is the recent paired score used for the video banner. Each fresh pair contributes its strongest valid camera score to a time-weighted average with a 0.7-second half-life. The first valid pair sets the initial verdict. A change across zero must last 0.35 seconds to switch it. **Frame**, the two view scores and the heatmaps show the current images. Still-photo review uses a single frame. Losing the brick, changing its identified color, a synchronization gap or a new source resets the history. An incomplete pair can never give a green verdict.
- **Record GUI** saves the inspector window, including the two feeds, heatmaps and verdict, at normal playback speed. Click **Stop GUI recording**, then **Open saved GUI video** to play the MP4. Files go to `data/inspection_runs/gui_recordings/`. Minimized time is skipped. You can record the GUI during live inspection, playback or raw camera recording.

## Test a complete pick, rotate and place

1. Connect the wrist and side cameras. Close the dataset capture desk or other apps using them. Open **Tom / Inspect Held DUPLO.cmd**. If you are moving the arm by hand through teleoperation, choose **Arm controls** to use the existing SO-101 ports and calibration. Align the arms and click **Start teleop** when ready. **Esc** in the inspector or arm window stops teleoperation.
2. Click **Record live run**. Wait until **Recording** and the elapsed time appear with both camera views. Start with the gripper empty, pick up the brick, turn it to show each face, then put it down. The raw wrist and side RGB recordings use separate camera timestamps. Live predictions update as fast as inference permits.
3. Click **Finish & analyze** after the placement. You can stop the arm using **Stop teleop**. The inspector releases the cameras and reviews the saved footage at ten time points per second, showing progress. Let it finish for a complete report. **Stop analysis** saves a partial review.
4. Click **Open results**. Scrub the annotated video or select an alert interval to jump to its start. **Peak heatmap** shows the strongest frame in the interval. The scores CSV includes both view scores, the instantaneous `paired_margin` and `frame_state`, and the `smoothed_margin` and `state` used for the video verdict. A **sync gap** marks a time without fresh overlapping camera evidence. Consecutive red samples form one alert interval. Several intervals can belong to one brick.

For footage recorded elsewhere, use **Analyze two videos** and pick wrist first, then side. Keep each camera's matching timestamp CSV beside its video. Without a pair of timestamp files, align the starts before importing. Analysis covers the time from the first frame of either recording to the last frame of either recording. It checks at 0.1-second intervals, so very brief appearances can fall between samples. Live recordings are in `data/inspection_runs/run_…/` with their reports in a dated analysis subfolder. Imported footage gets its own dated analysis folder under `data/inspection_runs/`.

For your first accuracy check, write down the order of the bricks and which ones you know are defective before watching the predictions. Include a healthy brick, a marked brick held so only the **side** camera sees the mark, and an empty gripper passing over a brick on the plate. Compare by pickup and time interval. The saved score is a margin above or below the model's cutoff. Positive values trigger an alert.

## Reading the result

The green box shows the brick YOLO associates with the gripper. Compare its color crop with its heatmap. Orange and yellow show where the model found evidence resembling a surface defect. The five strongest interior cells determine the camera score. Each camera uses a fixed display scale. The heatmap gives an approximate location. Edges, fingers, or lighting inside a box can also produce a hot spot. The training annotations include points on visible marks. Pixel-level localization accuracy still needs a separate evaluation.

The GUI scores synchronized wrist and side frames. **Red** means either camera reached its own anomaly cutoff. The verdict names the camera or cameras that raised the alert. **Green** requires both cameras to find the held brick and both to score it below cutoff. **Amber** asks for another view when a camera cannot score the target and the other camera has no alarm. A disconnected or stale feed pauses inspection. The paired score is the larger of the available threshold-relative camera scores. Zero is the alert boundary.

**Held brick** shows Red, Blue, White, or Yellow. Each camera measures the central part of its detected brick in the original color image. Camera-specific reference colors come from labeled training crops. One confident color estimate is sufficient. Disagreement or insufficient color evidence shows **Uncertain**. An empty grasp clears the color label. Rotate the brick to expose other faces.

In the example, both boxes follow the carried yellow brick while a red brick sits on the plate. The hottest wrist patch covers the dark curved mark. [See the inspector on pose 453](../../data/teleop_capture/held_inspection_v1/viewer-example.png)

On white-brick pose 351, the wrist scored below its cutoff and the side correctly raised the alarm. [See both camera scores and heatmaps](../../data/teleop_capture/held_inspection_v1/surface_v2/side-alert.png)

The paired viewer processed 159 synchronized pairs over 21.4 seconds of recorded playback on this PC. Median processing time was 94 ms per pair. Playback checks synchronization and rendering. The recording has no per-frame defect labels.

## What was trained

1. **Find the carried brick.** A YOLO11n detector learns one class, `held_duplo`. The previous DUPLO segmenter supplied starting feature weights and box proposals. The new detector trained on 434 development images, including manually boxed side views, wrist proposals checked against the jaw position, and negative plate regions. Bricks resting on plates remain background. The wrist also checks the target center and size against the recorded jaw position. Similar-confidence competing boxes cause the pipeline to abstain.
2. **Learn healthy surfaces.** Anomalib PatchCore fits separate memories from 220 healthy wrist crops and 205 healthy side crops. Both use Wide ResNet features from a 128 × 128 crop. The wrist backbone uses brightness-normalized grayscale and the side backbone uses RGB.
3. **Learn where a surface mark is visible.** On training photos, 34 wrist marks and 36 side marks were annotated with one point each. Each camera learns a small classifier over a 32 × 32 grid covering the held brick. It combines distance to healthy PatchCore patches, local color and brightness contrasts, and frozen CNN features. A second training pass includes the strongest responses on normal surfaces. Validation compared this combination against contrast plus PatchCore alone and frozen CNN features alone, using both standardized and original images. The combined model won for both cameras. Each camera has its own cutoff. [Training points](mark_points.txt)
4. **Combine the evidence.** Both scores are compared with their respective cutoffs on every synchronized pair. A single above-cutoff view is enough to flag an anomaly even if the other camera sees a clean face or cannot locate the brick. This also applies when using the launcher with an alternative model folder.

### Current two-camera results

The 500 reviewed wrist/side pairs are grouped by capture block into 289 training, 82 validation and 129 test poses. Both camera views and both image resolutions of each pose stay together. Model and cutoff selection used development data. On validation, the selected pair caught 20/20 defects and flagged 2/60 healthy poses. The same test poses were used to evaluate earlier inspectors, so this is a comparison on an existing benchmark.

| Two-camera strategy on test | Defective alerted / 40 | Healthy alerted / 80 | Healthy cleared / 80 | Healthy needing another view / 80 |
| --- | ---: | ---: | ---: | ---: |
| Previous inspector | 38 | 23 | 55 | 2 |
| Previous inspector with recalibrated cutoffs | 39 | 23 | 55 | 2 |
| **Current inspector** | **40** | **8** | **69** | **3** |

The current inspector abstained on all nine empty grasps. Color was correct on 119/120 held-brick poses. One blue pose returned **Uncertain**. The side camera raised an alarm on 29/32 poses labeled as showing a defect from that angle, including two white-brick poses that the wrist scored below cutoff. The paired inspector caught all eight wrist-visible, side-hidden defects. The test set includes no examples labeled side-visible and wrist-hidden, and the 40 defective poses come from eight capture groups. [Full paired comparison by pose](../../data/teleop_capture/held_inspection_v1/surface_v2/test_standardized.json)

On the original lossless photos, the current inspector again caught 40/40 and flagged 8/80 healthy poses. Darkening the image (gamma 1.25) gave 40/40 and 5/80. Seven-pixel horizontal blur gave 40/40 and 9/80. These simulated variations use the same recorded poses. [Lossless](../../data/teleop_capture/held_inspection_v1/surface_v2/test_native.json) · [Darker](../../data/teleop_capture/held_inspection_v1/surface_v2/test_dim.json) · [Blurred](../../data/teleop_capture/held_inspection_v1/surface_v2/test_blur.json)

A separate model was trained and calibrated with the entire red recording session withheld. On 30 defective red poses, it alerted on 18, cleared five, and requested another view on seven. It falsely alerted on 27/90 healthy red poses. This challenge changes both the session and the color available in training. The deployed model includes all four colors. Its next independent check should use a fresh recording with different physical bricks and examples where only the side camera can see the defect. [Withheld-session evaluation](../../data/teleop_capture/held_inspection_v1/surface_v2/red_session/test_standardized.json)

### Earlier camera-rule comparison

The following tables document the previous camera-selection experiment and its operating points. The current inspector uses the paired results above.

| Strategy on validation | Defects caught / 20 | Healthy poses flagged / 60 |
| --- | ---: | ---: |
| RGB fixed wrist rectangle, hybrid score | 18 | 7 |
| RGB YOLO wrist crop, PatchCore upper-surface score | 20 | 5 |
| RGB YOLO wrist crop, PatchCore plus surface cues | 20 | 3 |
| RGB wrist and side, 80/20 weighting | 20 | 5 |
| RGB wrist and side, 60/40 weighting | 20 | 8 |
| RGB alarm if either camera exceeds the joint cutoff | 20 | 9 |
| Brightness-normalized YOLO wrist crop, PatchCore upper surface (earlier wrist-only rule) | 20 | 2 |

### Earlier held-out evaluation

All 500 paired poses and 1,000 reviewed color views were accounted for. The seeded split assigns whole capture blocks and both cameras together. It contains 289 poses for training, 82 for validation and 129 for the final test. Test groups never contributed to fitting or cutoff selection. The split reserves ten defective test poses per color. Four early poses from the nominal empty-scene sequence visibly contain a held yellow brick and were handled using image evidence. The top camera and depth data play no part in this model.

| Four-color model, standardized photos | Visible defects caught / 40 | Healthy poses flagged / 80 | Empty poses scored / 9 |
| --- | ---: | ---: | ---: |
| Brightness-normalized PatchCore (earlier wrist-only rule) | 38 | 8 | 0 |
| RGB hybrid comparison | 40 | 6 | 0 |

The earlier wrist-only model reached **95% sensitivity**, **90% specificity**, **91.7% accuracy** and **0.9825 AUROC**. Both misses were white bricks. Four of eight false alarms were red, two were blue, and two were yellow. The two models were chosen and calibrated using validation results. The grayscale follow-up was developed after the first RGB experiment, so this comparison reuses the same held-out poses.

| Stress check on original lossless files | Wrist-only defects caught / 40 | Wrist-only healthy flagged / 80 | RGB defects caught / 40 | RGB healthy flagged / 80 |
| --- | ---: | ---: | ---: | ---: |
| Original files through the runtime | 38 | 8 | 40 | 7 |
| Darker exposure, gamma 1.25 | 40 | 9 | 40 | 7 |
| Seven-pixel horizontal blur | 40 | 14 | 40 | 9 |

All nine empty poses remained unscored under every perturbation. Holding the brick still for a clear view reduces the blur-related false-alarm risk.

The RGB comparison reached 95.0% accuracy, 92.5% specificity and 0.983 AUROC on 120 held-brick poses. Of six false alarms, four were red, one blue and one white. On the half of the test crops least similar to their nearest same-color training crop, the RGB model caught 20/20 defects and flagged 4/40 healthy poses. There were zero byte-identical test frames in training or validation.

A separate hand-boxed location audit covered 27 held-out pose pairs. YOLO achieved at least 0.5 intersection-over-union on 24/24 visible wrist targets and 23/23 visible side targets. Median overlap was 0.89 and 0.76 respectively. All seven camera views judged empty or out of frame in this audit produced no target.

These are pose-level measurements from two capture sessions. Multiple views can show the same physical brick, and a remounted wrist camera can move the jaw outside its learned region. A stronger deployment check is to freeze these files and run an entirely new session with fresh physical bricks, all four colors, new damage, and empty grasps over occupied plates. Record outcomes by physical brick and by face, as well as per frame.

### Earlier experiments transferring to a different session and color

As a separate challenge, the complete red recording session was withheld. The new held-brick detector trained on the other session, and both appearance fitting and validation used only blue, white and yellow carried bricks. The older generic localization checkpoint had previously seen red bricks. The challenge changes the collection session and the carried color together, so the two effects cannot be disentangled.

| Model fitted without red held bricks | Red defects caught / 30 | Healthy red poses flagged / 90 | AUROC |
| --- | ---: | ---: | ---: |
| RGB | 30 | 90 | 0.784 |
| Brightness-normalized grayscale | 29 | 11 | 0.976 |

The grayscale experiment was motivated by the RGB failure. It reused the same detector, converted each crop to luminance and scaled its brightness using that crop's 10th and 90th percentiles. Its threshold was chosen solely on non-red validation poses. These red results are exploratory evidence for handling a shift in appearance. They cannot establish performance on a third recording session.

## Use from Python

Run from the repository root with the `hackathon` interpreter. Initialize once, then call the inspector for each synchronized BGR pair.

```python
from Tom.held_inspection.brick_color import held_color
from Tom.held_inspection.model import HeldInspector

inspector = HeldInspector()
views, score = inspector.inspect(wrist_bgr, side_bgr)
color = held_color(views)
if score is None:
    verdict = "Insufficient views"
else:
    verdict = "Anomaly" if score >= inspector.settings["threshold"] else "No visible anomaly"

if views["wrist"] is not None:
    crop = views["wrist"]["patch"]  # BGR image
    heatmap = views["wrist"]["heat"]  # local defect evidence
```

## Files and reproduction

The experiment root is `data/teleop_capture/held_inspection_v1`. Its `deployment.json` points to each camera's PatchCore weights and the released pair of surface classifiers. The wrist loads from `four_color_luminance/` and the side loads from the RGB experiment root. The GUI uses the wrist detector and the root `manifest.json` and `frames/` for photo review. Current reports are under `surface_v2/`. The previous paired inspector's report is `paired_inspection.json`. The four-color reference calibration is in `Tom/held_inspection/rig_colors.json`. Regenerate it from the training crops with `python -m Tom.held_inspection.brick_color`.

To refit the current surface classifiers against the existing detector and healthy memories, run these commands in PowerShell from the repository root. Validation selects the release, and the two test commands report its performance on standardized photos and original captures. Activation switches both cameras together when the validated files match.

```powershell
$py = "$env:USERPROFILE\anaconda3\envs\hackathon\python.exe"
$env:PYTHONPATH = (Resolve-Path Tom/src).Path + ";" + (Get-Location).Path
& $py -m Tom.held_inspection.train_surface wrist
& $py -m Tom.held_inspection.train_surface side
& $py -m Tom.held_inspection.compare_surface validation
& $py -m Tom.held_inspection.compare_surface test
& $py -m Tom.held_inspection.compare_surface test --native
& $py -m Tom.held_inspection.compare_surface activate
```

To open the RGB comparison explicitly, run this from the repository root:

```powershell
& ".\Tom\Inspect Held DUPLO.cmd" --model-folder ".\data\teleop_capture\held_inspection_v1"
```

To repeat training in a fresh experiment folder on this PC, use PowerShell from the repository root. Set the output override only for the new run. The models use Anomalib 2.8.0, Ultralytics 8.3.231 and CPU PyTorch 2.15.0 in the existing environment.

```powershell
$py = "$env:USERPROFILE\anaconda3\envs\hackathon\python.exe"
$env:PYTHONPATH = (Resolve-Path Tom/src).Path + ";" + (Get-Location).Path
$env:DUPLO_INSPECTION_OUTPUT = Join-Path (Get-Location) "data/teleop_capture/held_inspection_repeat"
New-Item -ItemType Directory -Path $env:DUPLO_INSPECTION_OUTPUT
Copy-Item data/teleop_capture/held_inspection_v1/manifest.json $env:DUPLO_INSPECTION_OUTPUT
& $py -m Tom.held_inspection.teacher
& $py -m Tom.held_inspection.train_detector
& $py -m Tom.held_inspection.experiment fit
& $py -m Tom.held_inspection.experiment test
& $py -m Tom.held_inspection.audit
Remove-Item Env:DUPLO_INSPECTION_OUTPUT
```

The original-guided-collection preprocessing and immutable split are in `dataset.py`. The repeat command uses the same split and prepared RGB frames. For comparison across runs, keep the annotated boxes, labels and previous segmentation checkpoint with the dataset.

To repeat the luminance variant, copy the same manifest into another empty output directory and run `experiment fit --luminance --detector PATH_TO_HELD_YOLO_PT`, followed by `experiment test`. Use a detector trained on the matching training partition. The session experiment setup is in `session_check.py`, and `select_model.py` selects the wrist and side models independently using their validation metrics. To open a particular saved alternative, pass `--model-folder` and its directory to the Windows launcher. Both the RGB and luminance models can display heatmaps over the original color crops.
