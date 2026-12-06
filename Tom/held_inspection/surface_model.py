"""Local surface evidence for held-brick inspection, using the fitted Anomalib backbone."""

from functools import lru_cache

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

GRID = 32


def surface_channels(patch: np.ndarray) -> np.ndarray:
    """Measure local color changes and dark narrow strokes against the surrounding plastic."""
    lab = cv.cvtColor(patch, cv.COLOR_BGR2LAB).astype(np.float32)
    smoothed = cv.GaussianBlur(lab, (0, 0), 1)
    local = []
    for radius in (3, 7, 15):
        surrounding = cv.GaussianBlur(lab, (0, 0), radius)
        diff = smoothed - surrounding
        local.extend(cv.split(diff))
        local.append(np.linalg.norm(diff[:, :, 1:], axis=2))
        local.append(-diff[:, :, 0] / (surrounding[:, :, 0] + 30))
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        local.extend(cv.split(cv.morphologyEx(smoothed, cv.MORPH_BLACKHAT, kernel)))
    center = np.median(lab[24:104:3, 24:104:3], axis=(0, 1))
    local.extend(cv.split(smoothed - center))
    local.extend(cv.split(smoothed))
    # Preserve both an average and a peak: small ink strokes can be only a few pixels wide.
    arr = np.stack(local, axis=-1)
    tiles = arr.reshape(GRID, 4, GRID, 4, -1)
    return np.concatenate((tiles.mean(axis=(1, 3)), tiles.max(axis=(1, 3))), axis=-1)


@lru_cache(maxsize=2)
def projection(channels: int) -> torch.Tensor:
    """A fixed low-dimensional projection bounds storage and the number of fitted parameters."""
    generator = torch.Generator().manual_seed(4301 + channels)
    return torch.randn((48, channels, 1, 1), generator=generator) / np.sqrt(channels)


@torch.inference_mode()
def feature_grids(bank: torch.nn.Module, patches: list[np.ndarray], inputs: torch.Tensor) -> tuple[np.ndarray, int]:
    """Compute Anomalib nearest-normal distance, local contrast and frozen CNN descriptors once."""
    layers = bank.feature_extractor(inputs)
    embedding = bank.generate_embedding({k: bank.feature_pooler(v) for k, v in layers.items()})
    distances, _ = bank.nearest_neighbors(bank.reshape_embedding(embedding), n_neighbors=1)
    dist = distances.reshape(len(patches), 1, *embedding.shape[-2:])
    local = np.stack([surface_channels(p) for p in patches])
    projected = [
        F.interpolate(
            F.conv2d(layer, projection(layer.shape[1])), size=(GRID, GRID), mode="bilinear", align_corners=False
        )
        for layer in layers.values()
    ]
    deep = torch.cat(projected, dim=1).permute(0, 2, 3, 1).numpy()
    fields = np.concatenate((dist.permute(0, 2, 3, 1).numpy(), local, deep), axis=-1)
    return fields, local.shape[-1] + 1


def evidence_grid(features: np.ndarray, head: dict) -> np.ndarray:
    """Compute the learned local evidence using the exported linear classifier."""
    f = features[..., head["start"] : head["end"]]
    z = (f - np.asarray(head["mean"], dtype=np.float32)) / np.asarray(head["scale"], dtype=np.float32)
    return np.clip(z, -6, 6) @ np.asarray(head["coef"], dtype=np.float32) + head["bias"]


def surface_score(evidence: np.ndarray) -> np.ndarray:
    """Average the five strongest interior cells in the detector box."""
    interior = evidence[..., 1:-1, 1:-1].reshape(*evidence.shape[:-2], -1)
    return np.partition(interior, -5, axis=-1)[..., -5:].mean(axis=-1)
