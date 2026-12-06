# Camera calibration and early brick-inspection tools

For the final wrist-and-side inspector and the dataset used to train it, see the [SO-101 project README](README.md).

For three-camera teleoperation photos on Windows, double-click **Capture DUPLO Dataset.cmd**.
The [capture guide](CAPTURE.md) covers the pose targets, labels and train/test split.

For onboard anomaly inspection, double-click **Inspect DUPLO.cmd** in this folder.
The [inspection guide](INSPECTION.md) covers camera selection, replay, face coverage,
model results, dataset collection and the integration with the sorting supervisor.

Start by calibrating the two fixed RealSense cameras. The desktop calibration app uses librealsense for camera discovery and streaming, and OpenCV for target detection, RGB intrinsics, stereo calibration, and workspace registration.

```text
src/perception/
    cameras/       RealSense acquisition and RGB-depth viewer
    calibration/   Stereo calibration, board detection and calibration app
    datasets/      Capture crops and label existing photos
    anomaly/       Train PatchCore and preview it on a webcam
    inspection/    Crop bricks, score held views, inspect live or replay recordings
```

## Launch the calibration GUI

Use a desktop session on the computer connected to the cameras. On Ubuntu, Tkinter comes from the `python3-tk` package if your Python distribution does not already provide it.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/brick-calibrate
```

If your Python environment already has OpenCV, NumPy, Tkinter and `pyrealsense2`, you can launch directly from the project root with that Python:

```bash
PYTHONPATH=src python -m perception.calibration.app
```

On Windows, launch the standalone depth preview from an Anaconda Prompt so the
intended environment is used:

```text
conda activate hackathon
cd /d C:\Users\tomra\Documents\Tom\Hackathon\Git\physical-ai-studio\Tom
python -m pip install -e .
brick-depth-camera
```

If it prints `No RealSense camera connected`, connect the camera and run the
command again. Use a USB 3 port and close RealSense Viewer before launching the
preview.

### Save RGB and depth datasets

1. Connect the RealSense camera and start `brick-depth-camera` as above. Wait
   until both views show a live image.
2. Position the camera and object, then enter a name such as `dataset 1` in
   **Dataset folder**. This is a folder name, not a path.
3. Click **Save RGB + depth** for each image pair. Use **Pause** to freeze a
   particular frame before saving; **Resume** returns to the live feed.
4. Find your captures in `Tom/data/dataset 1/`. Change the folder name in the
   GUI whenever you want to start or continue another dataset. Repeated saves
   create new files and do not overwrite earlier captures.

Each save produces four files with the same timestamp and unique suffix:

- `_rgb.png`: full-resolution RGB image, aligned with the depth image.
- `_depth.png`: 16-bit raw depth units, with zero meaning no valid measurement.
- `_depth_preview.png`: the colorized view with legend and center marker; its
  colors depend on the chosen near/far display range.
- `.json`: camera serial, capture time, filenames, and depth scale in metres
  per raw unit. Multiply a nonzero raw pixel by `depth_scale_meters_per_unit`
  to get its depth in metres. Keep this metadata alongside the images.

For a reliable dataset, keep the camera and lighting consistent, capture
different physical objects and realistic orientations, and avoid nearly
identical consecutive images. Keep separate capture sessions or physical
objects for training, validation and final testing.

These full-frame pairs are a general RGB-depth dataset. The current Anomalib
trainer uses RGB crops in its `train/good`, `test/good`, and `test/defect`
folders; it does not read the saved depth images or automatically crop or split
these captures. Use the anomaly capture tool below for that existing workflow,
or prepare consistent RGB crops and splits from the `_rgb.png` files before
training. Do not put depth previews or metadata in the training image folders.

## Build the first anomaly-detection baseline

### Label existing photos

Run the labeler in the `hackathon` environment:

```powershell
python -m perception.datasets.label_images
```

Your `data/anomaly/dataset1/Projet` folder opens automatically when present.
Use **Open image folder** to select another folder. Press **G** for a good
block, **A** for an anomaly, or **S** to skip an uncertain photo. Use the
arrow buttons or arrow keys to revisit an image and change its label. Progress
is saved after each decision in `anomaly_labels.json` in the image folder, and
the app resumes at the first unlabeled photo. The original photos are not moved
or modified. This labels file is not yet a train/test dataset: the existing
trainer expects separate `train/good`, `test/good`, and `test/defect` folders.

Activate the project environment and install the project plus the CPU Anomalib
backend:

```text
conda activate hackathon
cd /d C:\Users\tomra\Documents\Tom\Hackathon\Git\physical-ai-studio\Tom
python -m pip install -e .
python -m pip install "anomalib[cpu]"
```

Start the controlled data collector:

```text
brick-capture-anomaly
```

Place one block at a time inside the yellow inspection region. Press `G` to
save a healthy training crop, `T` to save an independent healthy test crop,
`D` to save a defective test crop, and `Q` to quit. Change the dataset name or
crop size when required:

```text
brick-capture-anomaly --output data/anomaly/brick_2x2_blue --crop-width 220 --crop-height 220
```

Keep consecutive frames out of different splits. Capture different physical
blocks, positions, rotations, and acceptable lighting variation. Start with at
least 200 healthy training crops, 50 healthy test crops, and representative
real defects.

Train and test the PatchCore baseline:

```text
brick-train-anomaly
```

To start and monitor a training run in a window, run:

```powershell
python -m perception.anomaly.training_app
```

Choose the prepared dataset and results folders, then click **Start training**.
The window displays live output and elapsed time. **Stop** interrupts the run;
partial output may remain in the results folder. Closing the window during a
run asks whether to stop it. The first run may download pretrained weights.
The application monitors runs started from its own window; it does not attach to
an already-running command. Anomalib splits the evaluation folders between
validation and test; keep a further independent test set for final evaluation.

The first baseline uses image-level labels because pixel masks are not yet
required. It answers whether a normalized block crop is unusual. The next
stage connects the trained checkpoint to automatically detected block crops
from the RGB-depth stream.

### Inspect a live webcam with the trained model

Connect the phone as a Windows camera and close other apps using the camera.
Launch the live inspection window from the `hackathon` environment:

```powershell
python -m perception.anomaly.webcam_preview
```

The trained dataset1 checkpoint is selected by default; use **Browse** to
choose another trusted PatchCore checkpoint. Choose the camera index and click
**Start inspection**. If you see your laptop camera instead of the phone, stop
and try the next index. If a camera does not open, try the Media Foundation or
DirectShow backend. The left panel shows the live feed; the right panel shows
the particular frame analyzed and its heatmap. The displayed score is the
model's normalized anomaly score, not a probability. **Stop** ends inspection.

The program applies the checkpoint's preprocessing and learned image threshold
to the whole camera frame. Match the training photos' framing, camera, lighting,
and background. The model was trained on image labels, not defect masks, so the
heatmap is a qualitative indication, not a verified segmentation. CPU inference
may be slower than the live feed, and results must be checked on new blocks.

The GUI expects two RealSense devices with an RGB profile they can both stream. Close other camera viewers first. If a device is missing or fails to start, try each camera separately in RealSense Viewer, then check the USB connection and try a smaller RGB profile in the GUI. Linux device permissions and setup are covered in the [librealsense installation guide](https://github.com/realsenseai/librealsense/blob/master/doc/installation.md).

While the cameras are running, select **Show depth** to view both depth maps. The fixed scale spans 0.3–1.5 m, with warm colors for nearby surfaces and black for missing depth. Select **Show RGB** to resume calibration capture.

## Enter the board geometry

| Printed target | GUI selection | What to measure |
| --- | --- | --- |
| Rows of ArUco codes with white gaps | **GridBoard** | Count the columns and rows of **markers**. Measure one marker from its outside black border to the opposite black border, then measure the edge-to-edge gap between markers. Enter the first ID for a board with sequential, row-major IDs. |
| Checkerboard with full black squares and codes inside alternating squares | **ChArUco** | Count the columns and rows of **checkerboard squares**. Measure the side of one full square and the outside black border of one embedded marker separately. Use the **Legacy ChArUco pattern** option if the target was printed with the older layout. |

If **50 mm spans two adjacent equal checkerboard squares** (one solid black and one containing a code), each square is **25 mm**. If you measured **one full checkerboard square** at 50 mm, enter **50 mm** for the square side. In either case, measure the code's outside black border independently for the marker side. Measure the actual print and choose the dictionary from the target generator, for example `DICT_4X4_50`. The dictionary's `50` refers to the number of available IDs. [OpenCV GridBoard](https://legacy-docs.opencv.org/4.x/db/da9/tutorial_aruco_board_detection.html) · [OpenCV ChArUco](https://legacy-docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html)

## Calibrate both cameras

1. Fix both cameras in their final mounts with overlapping views of the table. Choose the devices by serial number and select **Start cameras** to preview RGB. The app starts with the project’s 7 × 10 ChArUco board, `DICT_4X4_50`, and 25 mm squares. Measure and enter **Marker side (mm)**, then click **Calibrate** to start detecting board corners.
2. Hold the board still in both views and click **Capture pair**. Move it between captures so the samples cover the left, right, top and bottom of the images. Vary tilt and distance while keeping shared corners visible. Aim for 20 well-distributed pairs.
3. Click **Calibrate** again to fit the cameras. Compare the reported baseline in millimeters against the physical setup. Incorrect print dimensions can produce a low pixel error and still give the wrong metric scale.
4. Move the board to a pose you did not capture and click **Validate new pose**. The app estimates the board pose in camera A and projects the corners into camera B. Check the displayed pixel error and repeat at a few positions around the active workspace. The JSON records the most recent validation.
5. To register the table, place the board flat at the desired workspace origin and click **Set table origin**. Its printed plane becomes the workspace plane. Keep the cameras fixed after calibration. Click **Save JSON**.

The JSON stores serials, the RGB stream profile, camera intrinsics, reprojection error and both directions of the rigid transform. `T_camera_b_from_camera_a` multiplies a homogeneous point expressed in camera A's RGB optical frame to express it in camera B's RGB optical frame. If you set the table origin, the file also stores `T_board_from_camera_a` and `T_board_from_camera_b`. Translations are in meters. The board frame follows the OpenCV target convention. Verify the normal direction for your target and account for any mounting-board thickness when measuring height above the table. The application estimates RGB intrinsics and the transform between RGB optical frames. RealSense depth intrinsics and the depth-to-color extrinsics come from the device SDK. [OpenCV stereo calibration](https://legacy-docs.opencv.org/4.x/d9/d0c/group__calib3d.html) · [RealSense projection and deprojection](https://github.com/realsenseai/librealsense/blob/master/examples/measure/readme.md)

## Proposed perception pipeline

1. **Capture an empty-table depth reference.** Fix the primary camera above the work area, crop to the pick zone, and take the median of several empty-table depth frames. In each live frame, mark valid pixels that are closer than the reference by a margin above the measured depth noise and below the shortest brick height. Recapture the reference if the camera or tabletop moves.
2. **Find blobs and estimate the grasp point.** Use OpenCV connected components to find separated bricks and filter by expected size. Deproject valid pixels inside each blob, transform them to the tabletop frame, and estimate the top center and height. Fit the footprint in tabletop XY for yaw when a brick is clearly rectangular. Label color from aligned RGB if the task needs color-based instructions. [OpenCV connected components](https://legacy-docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html) · [RealSense deprojection](https://github.com/realsenseai/librealsense/blob/master/examples/measure/readme.md)
3. **Check repeatability before adding a second view.** Test separated bricks across the pickup area, including glossy pieces, and log missed detections and position error against measured locations. Compare the error to gripper clearance. Use the second camera as a fallback for occluded bricks or sparse depth, with its coordinates transformed into the same tabletop frame.
4. **Add language-conditioned picking.** Calibrate the tabletop frame to the robot base and use the measured poses for a scripted picking baseline. Fine-tune SmolVLA with LeRobot demonstrations and test whether different instructions select different bricks in the same scene. [LeRobot SmolVLA](https://huggingface.co/docs/lerobot/smolvla)
