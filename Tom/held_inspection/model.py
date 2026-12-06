"""Held-target localization and camera-specific appearance models for RGB inspection."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from ultralytics import YOLO

from .brick_color import PROFILE, detect_color
from .dataset import OUT, ROLES
from .surface_model import evidence_grid, feature_grids, surface_score

Box = tuple[float, float, float, float]


def proxy(frame: np.ndarray) -> np.ndarray:
    """Match the RGB frame scale used during collection preprocessing."""
    h, w = frame.shape[:2]
    return cv.resize(frame, (768, round(768 * h / w)), interpolation=cv.INTER_AREA) if w != 768 else frame


def held_box(detections: list[list[float]], role: str) -> Box | None:
    """Prefer the calibrated wrist grasp zone; the moving side gripper is learned by YOLO."""
    choices = []
    for x, y, r, b, conf in detections:
        cx, cy = (x + r) / 2, (y + b) / 2
        if conf < 0.25 or min(r - x, b - y) < 0.025:
            continue
        if role == "wrist" and not (0.38 < cx < 0.67 and 0.44 < cy < 0.98 and 0.10 < r - x < 0.40):
            continue
        choices.append((conf, (x, y, r, b)))
    choices.sort(reverse=True)
    if not choices:
        return None
    if len(choices) > 1 and choices[1][0] > 0.80 * choices[0][0]:
        return None
    return choices[0][1]


def detections(model: YOLO, images: list[np.ndarray]) -> list[list[list[float]]]:
    """Return normalized candidate boxes and confidences for each frame."""
    results = model.predict(images, imgsz=384, conf=0.12, iou=0.45, device="cpu", verbose=False)
    return [
        [[*map(float, b), float(conf)] for b, conf in zip(r.boxes.xyxyn, r.boxes.conf, strict=True)] for r in results
    ]


def crop_box(frame: np.ndarray, box: Box) -> np.ndarray:
    """Produce the square appearance-model input from normalized corners."""
    h, w = frame.shape[:2]
    x, y, r, b = box
    x, y = max(0, round(x * w)), max(0, round(y * h))
    r, b = min(w, round(r * w)), min(h, round(b * h))
    return cv.resize(frame[y:b, x:r], (128, 128), interpolation=cv.INTER_AREA if r - x > 128 else cv.INTER_LINEAR)


WRIST_ROI = (0.415, 0.49, 0.65, 0.97)


def appearance_input(patch: np.ndarray, luminance: bool) -> np.ndarray:
    """Optionally suppress color and normalize the crop's luminance for the transfer experiment."""
    if not luminance:
        return patch
    gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
    low, high = np.percentile(gray, (10, 90))
    normalized = np.clip(40 + (gray.astype(np.float32) - low) * 170 / max(24, high - low), 0, 255).astype(np.uint8)
    return cv.cvtColor(normalized, cv.COLOR_GRAY2BGR)


def core(pretrained: bool) -> PatchcoreModel:
    """Construct the same feature extractor for fitting and deployment."""
    return PatchcoreModel(
        layers=("layer1", "layer2"),
        backbone="wide_resnet50_2",
        pre_trained=pretrained,
        num_neighbors=1,
    )


def inputs(patches: list[np.ndarray]) -> torch.Tensor:
    """Convert BGR crops to ImageNet-normalized RGB tensors."""
    x = torch.from_numpy(np.stack(patches)[:, :, :, ::-1].copy()).permute(0, 3, 1, 2).float() / 255
    return (x - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / torch.tensor([0.229, 0.224, 0.225])[
        None,
        :,
        None,
        None,
    ]


@torch.inference_mode()
def fit_core(patches: list[np.ndarray], path: Path) -> PatchcoreModel:
    """Per-camera normal memory, bounded per image before Anomalib's k-center sampling."""
    if not patches:
        raise ValueError("No healthy localized training crops for this camera. Check held-target detections.")
    torch.manual_seed(307)
    model = core(True)
    model.train()
    model.feature_extractor.eval()
    for i in range(0, len(patches), 8):
        batch = patches[i : i + 8]
        embeddings = model(inputs(batch))
        per = embeddings.reshape(len(batch), -1, embeddings.shape[-1])
        sampled = torch.stack([p[torch.randperm(len(p))[:48]] for p in per]).flatten(0, 1)
        model.embedding_store[-1] = sampled
    model.subsample_embedding(sampling_ratio=min(1, 900 / sum(len(v) for v in model.embedding_store)))
    torch.save(model.state_dict(), path)
    return model.eval()


def load_core(path: Path) -> PatchcoreModel:
    """Restore feature weights and the camera's normal patch memory."""
    model = core(False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def patch_distances(heat: np.ndarray) -> list[float]:
    """Summarize both the interior and the upper face on the camera-aligned crop."""
    deep = []
    for area in (heat[6:-6, 6:-6], heat[5:65, 8:-8]):
        deep.extend(np.percentile(area, [90, 98, 99.7]))
    return deep


def appearance(patch: np.ndarray, heat: np.ndarray) -> np.ndarray:
    """Summarize deep novelty and local dark strokes at multiple scales on the surface."""
    lab = cv.cvtColor(patch, cv.COLOR_BGR2LAB).astype(np.float32)
    cues = []
    for size in (5, 11, 21):
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
        dark = cv.morphologyEx(lab[:, :, 0], cv.MORPH_BLACKHAT, kernel)
        for area in (dark[5:60, 6:-6], dark[8:-8, 8:-8]):
            cues.extend(np.percentile(area, [95, 99, 99.8]))
            cues.extend((float((area > 12).mean()), float((area > 25).mean())))
    return np.asarray([*patch_distances(heat), *cues], dtype=np.float64)


def value(features: np.ndarray | list[float], settings: dict) -> float:
    """Score local patch distances and, for the hybrid rule, surface features."""
    if settings["kind"] == "patchcore":
        return float(features[settings["index"]])
    x = (features - np.array(settings["mean"])) / np.array(settings["scale"])
    return float(np.clip(x, -8, 8) @ settings["coef"] + settings["bias"])


def combine(scores: dict[str, float]) -> float | None:
    """Either view can flag the target. Both views must score it to clear the pair."""
    margins = [scores[c] for c in ROLES if c in scores and np.isfinite(scores[c])]
    if not margins:
        return None
    strongest = max(margins)
    return strongest if strongest >= 0 or len(margins) == len(ROLES) else None


def paired_settings(folder: Path) -> dict:
    """Use the saved per-camera cutoffs with the two-view policy, including for older weights."""
    settings = json.loads((folder / "operating_point.json").read_text())
    settings.update(fusion={"mode": "either_view"}, threshold=0.0)
    return settings


class HeldInspector:
    """Load the frozen detector, memory banks and decision rule once per process."""

    def __init__(self, folder: Path | None = None, *, surface_folder: Path | None = None) -> None:
        torch.set_num_threads(4)
        role_folders = {}
        selection = OUT / "deployment.json" if folder is None else folder
        if selection.is_file():
            root = selection.parent
            deployment = json.loads(selection.read_text())
            role_folders = {c: root / path for c, path in deployment.get("camera_model_folders", {}).items()}
            if surface_folder is None and deployment.get("surface_folder"):
                surface_folder = root / deployment["surface_folder"]
            folder = root / deployment["model_folder"]
        elif folder is None:
            folder = OUT
        self.settings = paired_settings(folder)
        self.colors = json.loads(PROFILE.read_text())
        self.yolo = YOLO(folder / "held_yolo.pt")
        self.models = {}
        self.surface_heads = {}
        for role in ROLES:
            source = role_folders.get(role, folder)
            settings = self.settings if source == folder else paired_settings(source)
            self.settings[role] = dict(settings[role], luminance=settings.get("luminance", False))
            self.models[role] = load_core(source / f"patchcore_{self.settings[role]['crop']}.pt")
            if surface_folder is not None:
                head = json.loads((surface_folder / f"{role}.json").read_text())
                self.surface_heads[role] = head
                self.settings[role].update(heat_low=head["heat_low"], heat_high=head["heat_high"])

    @torch.inference_mode()
    def inspect(self, wrist: np.ndarray, side: np.ndarray) -> tuple[dict, float | None]:
        """Score a synchronized pair of uint8 BGR frames and return crop-local heatmaps.

        Compare the returned score with settings["threshold"]. A missing score
        means that neither view raised an alert and at least one lacked a scored target.
        """
        frames = [proxy(wrist), proxy(side)]
        preds = detections(self.yolo, frames)
        views, scores = {}, {}
        for role, im, original, det in zip(ROLES, frames, (wrist, side), preds, strict=True):
            box = held_box(det, role)
            if box is None:
                views[role] = None
                continue
            cfg = self.settings[role]
            region = WRIST_ROI if cfg["crop"] == "fixed" else box
            color_crop = crop_box(im, box)
            if role in self.surface_heads:
                patch = crop_box(original, box)
                x = inputs([appearance_input(patch, cfg["luminance"])])
                grid, _ = feature_grids(self.models[role], [patch], x)
                head = self.surface_heads[role]
                heat = evidence_grid(grid[0], head)
                raw = float(surface_score(heat))
                margin = (raw - head["center"]) / head["spread"]
                region = box
            else:
                patch = color_crop if region == box else crop_box(im, region)
                prepared = appearance_input(patch, cfg["luminance"])
                heat = self.models[role](inputs([prepared])).anomaly_map[0, 0].numpy()
                features = patch_distances(heat) if cfg["kind"] == "patchcore" else appearance(prepared, heat)
                raw = value(features, cfg)
                margin = (raw - cfg["center"]) / cfg["spread"]
            if not np.isfinite(raw):
                views[role] = None
                continue
            scores[role] = margin
            views[role] = {
                "box": box,
                "region": region,
                "patch": patch,
                "heat": heat,
                "raw": raw,
                "margin": scores[role],
                "color": detect_color(color_crop, self.colors[role]),
            }
        fused = combine(scores)
        return views, fused
