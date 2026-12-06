# DUPLO anomaly images for slides

`contact_sheet.png` compares one documented physical surface-mark example with its YOLO mask and PatchCore heatmap. The fourth panel is a simulated unmarked inspection view for visual context. Individual images are supplied at their original resolution.

| File | What it shows | Provenance |
| --- | --- | --- |
| `01_marked_brick_photo.jpg` | Red DUPLO with a dark diagonal surface mark. | Physical camera photo embedded as `ppt/media/image5.jpeg` in slide 5 of `Tom/DUPLO sorting pipeline.pptx` on `origin/TheRat` at `d062f80194562981384f71405a241d4454bacf8c`. The slide calls it a marked brick from the labeled photo set. 515 × 515 pixels. |
| `02_yolo_instance_mask.jpg` | Background-isolated view of that same brick. | Detector output embedded as `ppt/media/image6.jpeg` on the same slide. 512 × 460 pixels. |
| `03_patchcore_heatmap.jpg` | Heatmap on the same marked brick, bright at the dark mark. | Detector output embedded as `ppt/media/image7.jpeg` on the same slide. Slide 5 reports anomaly score **56.3** versus threshold **46.1**; `data/anomaly/dataset1/duplo_auto/anomaly/model.json` on the same branch records threshold **46.12193298339844**. 512 × 460 pixels. |
| `04_accepted_sim_inspection.png` | Full camera exposure of an unmarked brick underside during a simulated six-face inspection. | Byte-for-byte copy of `artifacts/duplo_inspection/multiview/demo/full_-z.png`. The paired `demo/session_eval.json` and `demo/replay_audit.json` record the `-z` photo as accepted. 640 × 480 pixels. This is an inspection-geometry reference, not a labeled healthy real brick. |

`contact_sheet.png` arranges the source images with captions. It changes only their display size within the sheet.

**Limit:** The saved branch has binary model artifacts, JSON labels and scores, but no committed dataset JPG/PNG files under `data/anomaly/dataset1`. The deck embeds one marked-brick example; its original dataset filename and a separate per-image score log are unavailable. These files do not establish multiple physical defect classes, other measured defect photos, or real-arm defect-detection performance. Do not represent the simulated reference as a physical healthy sample.
