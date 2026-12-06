# Automatic DUPLO inspector

Open **Open DUPLO Inspector.cmd** in this folder. On this PC it starts the trained models in the `hackathon` environment and inspects one of your original labeled photos. **Rig recording** plays the wrist camera example. **Open file** accepts a photo or color video. For a live webcam or Windows phone camera, choose its camera index and click **Start camera**. For a RealSense color stream you can enter `D415/SERIAL` in the camera field.

The count is the number of visible brick instances found in the current frame. The outline and numbered cards correspond left to right. Each card shows the isolated RGB image and its anomaly heatmap. Brighter orange and yellow indicate higher local anomaly scores, using one scale across images. Red flags a brick over the calibrated threshold. Green means all detected bricks in this frame scored below it. Amber asks for a closer view. An empty scene has its own neutral state. Numbers identify bricks within a frame.

## What runs on a frame

1. A fine-tuned **YOLO11n-seg** model predicts a separate mask for each DUPLO. Red, yellow, and blue are examples of the same class. This stage determines the count. Ultralytics supports custom training from one polygon per instance. [Instance segmentation](https://docs.ultralytics.com/tasks/segment/) · [Polygon dataset format](https://docs.ultralytics.com/datasets/segment/)
2. Each mask is applied to the original RGB pixels. The pipeline preserves the brick's aspect ratio, centers it on neutral gray, and adds a small margin. The same function prepares PatchCore's training and inference inputs. An identifiable brick at the image edge or with a shortest dimension below 48 source pixels still counts and gets a request for another view. Very narrow fragments touching the frame boundary are excluded from the count. The 48-pixel cutoff is a practical starting setting. Focus and occlusion still matter above that size.
3. **Anomalib PatchCore** compares local features with a memory bank fitted on known-good, isolated bricks. The 99th percentile of heat values inside the mask is the object's score. The GUI projects the map back onto that instance. A fixed threshold selected on labeled validation photos supplies the verdict. A raw distance such as 45 is a model score, with no percentage interpretation. [Anomalib PatchCore](https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/models/image/patchcore.html)

This is an established strategy for cluttered inspection scenes. Foreground masking can reduce alarms caused by background features. It also puts a ceiling on recall. A missed brick never reaches PatchCore, and a mask cutting across a chipped edge can remove the evidence. This is why the count, original view, and isolated RGB sit beside the heatmap. A single RGB view can assess only the visible surface. [AnomalyDINO masking study](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf)

## Call it from the robot or a video script

Run from the repository root in the existing `hackathon` environment. Load the two models once per process.

```python
import cv2
from Tom.duplo_auto.pipeline import DuploInspector

inspector = DuploInspector()
cap = cv2.VideoCapture(0)
try:
    for frame, result in inspector.inspect_feed(cap):
        print(result.count, result.status)
        for brick in result.bricks:
            print(brick.box, brick.status, brick.score)
        break  # Remove this to keep inspecting.
finally:
    cap.release()
```

If the robot already supplies frames, call `result = inspector.inspect(frame_bgr)` directly with a uint8 BGR array. For an RGB array use `cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)`. Each brick exposes its confidence, exclusive-corner xyxy box, boolean mask, score, and raw heatmap. Both arrays use coordinates inside the brick's box. Unscored instances have `score=None` and `heat=None`. The GUI processes the newest available frame so playback stays current. The iterator above reads sequentially for offline evaluation.

## How this version was trained

- **Object masks.** The first dataset has photo-level labels. On its plain background, saturation and connected outlines supplied initial polygon labels for normal training photos. Eight manually selected frames from the three rig recordings added small bricks, plates, a gripper, and a brick-free view. Pasting isolated bricks into scenes supplied examples with zero to four objects. The learned segmenter runs on live images. Its validation set uses other source photos and composites. The ten hand-checked video frames come from the same recording session as the rig training examples.
- **Anomaly model.** The existing split supplied 73 normal training photos, 18 reserved normal photos, and 63 reserved defect photos. The latter two groups were divided deterministically into validation and test. Training accepts exactly one sufficiently resolved detection per labeled photo. Skipped photos remain in the report. The threshold is the highest validation score cutoff retaining at least 95% of the scorable labeled defects. Test labels are used only for reporting. The original split is by photo, so related views of the same physical brick can appear on both sides.
- **Inspect the inputs.** Open `data/anomaly/dataset1/duplo_auto/anomaly/filtered` to see the actual masked crops by split and class. `anomaly/photos.json` records every photo, its detection count, and its score or reason for skipping. `anomaly/model.json` contains the threshold and test metrics. `count_check.json` contains the camera-frame counts and matched boxes. The trained segmenter is in `segmenter/weights/best.pt` and the trained anomaly model in `anomaly/patchcore.pt`.

## Results with the supplied weights

| Check | Result |
| --- | --- |
| PatchCore fitting | 66 scorable known-good photos |
| Operating threshold | 46.12, set on 40 validation photos |
| Reserved test photos | 29 of 31 scorable defect photos flagged. All 8 scorable good photos passed. One further good and one further defective input lacked an eligible single-brick crop. |
| Counting multiple bricks | Correct count on 29 of 32 generated validation scenes, including both four-brick scenes |
| Counting on the rig | Correct count on 9 of 10 development frames. On 12 additional frames labeled before checking the final counter, 10 counts were correct. It missed a partly covered brick in the overhead view and counted an extra object in a side view. All frames came from one session. |

The recording has no verified defect labels or pixel-level damage masks. The photo results measure image classification. The recording checks measure counting. Accuracy on defects filmed by the robot and accuracy of pixel-level localization still need labeled recordings. The tested environment uses Python 3.11, Ultralytics 8.3.231, Anomalib 2.8.0, and CPU PyTorch.

## Refit on better camera data

1. Record separate sessions with known-good and defective physical bricks. Include each color, face, lighting condition, plate, and gripper pose. Include empty plates, colored distractors and touching bricks. Capture close, in-focus views of the smallest defect you need to find. Keep all views of a physical brick and all neighboring video frames in one split.
2. For the segmenter, outline **every visible brick**, including damaged bricks, one polygon per instance. Retain empty images with empty label files. Use separate capture sessions for training and validation. You can supply a standard one-class Ultralytics YAML to the command below. The bundled preparation script is specific to the original single-object tabletop dataset and its rig reference frames.
3. For PatchCore, put one-brick photos into `train/good`, `test/good`, and `test/defect` under a dataset directory. The fitting script divides the two evaluation directories into validation and final test. For grouped splits prepared by physical ID/session, use the optional split manifest described below. An optional normal-only video can add live-domain crops to the memory bank. Use a recording where **every** brick is confirmed good. Do not use that recording or those physical bricks for the final evaluation.
4. Review the count and masks on new, labeled rig recordings. Measure missed and extra bricks separately, then missed defects, false alarms and unscored views per physical brick. For edge damage, compare the original silhouette with the mask. A high score on tabletop photos does not establish recall under a gripper or on touching bricks.

Run these PowerShell commands from the repo root in the existing environment. New run names preserve the supplied models.

```powershell
$py = "$env:USERPROFILE\anaconda3\envs\hackathon\python.exe"
$runs = "data/anomaly/dataset1/duplo_auto"
& $py -m Tom.duplo_auto.prepare_detector --output "$runs/detector_data_v2"
& $py -m Tom.duplo_auto.train_detector --data "$runs/detector_data_v2/duplo.yaml" --run "$runs/segmenter_v2"
& $py -m Tom.duplo_auto.train_anomaly --detector "$runs/segmenter_v2/weights/best.pt" --output "$runs/anomaly_v2"
& $py -m Tom.duplo_auto.gui --detector "$runs/segmenter_v2/weights/best.pt" --model "$runs/anomaly_v2"
```

To add confirmed-good video examples, add `--normal-video "C:\captures\healthy-session.mp4" --stride-seconds 1` to the anomaly fitting command. To rerun the supplied count check, run `python -m Tom.duplo_auto.check` from the root.

For a grouped evaluation, pass `--dataset "C:\captures\duplo" --manifest "C:\captures\splits.json"`. Supply a JSON array with one row per single-brick photo, for example `{"file":"session3/a.jpg","group":"brick07","split":"test","defect":true}`. Allowed splits are `train`, `validation`, and `test`. Each group must belong to one split. Include good and defective images in each evaluation split. Assign the groups before fitting either model and keep final-test subjects out of detector training as well.
