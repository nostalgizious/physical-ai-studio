"""OpenCV board detection, two-camera calibration, and workspace registration."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2 as cv
import numpy as np


DICTIONARIES = tuple(
    name for name in dir(cv.aruco)
    if name.startswith("DICT_") and name == name.upper()
)
MIN_COMMON_CORNERS = 12
MIN_PAIRS = 8
TARGET_PAIRS = 20


@dataclass(frozen=True)
class BoardSpec:
    kind: str
    dictionary: str
    columns: int
    rows: int
    marker_mm: float
    spacing_mm: float
    first_id: int = 0
    legacy: bool = False

    def __post_init__(self):
        if self.kind not in ("GridBoard", "ChArUco"):
            raise ValueError("Select GridBoard or ChArUco.")
        if self.dictionary not in DICTIONARIES:
            raise ValueError("Select the dictionary used to print the board.")
        if not (2 <= self.columns <= 100 and 2 <= self.rows <= 100):
            raise ValueError("Enter a board with 2–100 rows and columns.")
        if not all(math.isfinite(value) and value > 0
                   for value in (self.marker_mm, self.spacing_mm)):
            raise ValueError("Enter positive, measured lengths in millimeters.")
        if self.kind == "ChArUco":
            if self.spacing_mm <= self.marker_mm:
                raise ValueError("The checkerboard square must be larger than the marker.")
            if (self.columns - 1) * (self.rows - 1) < MIN_COMMON_CORNERS:
                raise ValueError("This ChArUco layout has fewer than 12 internal corners.")


@dataclass(frozen=True)
class Observation:
    points: dict
    marker_count: int
    preview: np.ndarray


class BoardDetector:
    def __init__(self, spec):
        self.spec = spec
        dictionary = cv.aruco.getPredefinedDictionary(getattr(cv.aruco, spec.dictionary))
        size = (spec.columns, spec.rows)
        marker_m = spec.marker_mm / 1000
        spacing_m = spec.spacing_mm / 1000
        params = cv.aruco.DetectorParameters()
        if spec.kind == "ChArUco":
            if spec.rows * spec.columns // 2 > len(dictionary.bytesList):
                raise ValueError("The board has more markers than the selected dictionary.")
            self.board = cv.aruco.CharucoBoard(size, spacing_m, marker_m, dictionary)
            self.board.setLegacyPattern(spec.legacy)
            self.detector = cv.aruco.CharucoDetector(
                self.board, cv.aruco.CharucoParameters(), params
            )
            self.object_points = dict(enumerate(self.board.getChessboardCorners()))
        else:
            count = spec.rows * spec.columns
            if spec.first_id < 0 or spec.first_id + count > len(dictionary.bytesList):
                raise ValueError("The GridBoard IDs exceed the selected dictionary.")
            ids = np.arange(spec.first_id, spec.first_id + count, dtype=np.int32)
            self.board = cv.aruco.GridBoard(size, marker_m, spacing_m, dictionary, ids)
            params.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
            self.detector = cv.aruco.ArucoDetector(dictionary, params)
            self.object_points = {
                (int(marker_id), corner): point
                for marker_id, corners in zip(self.board.getIds().ravel(), self.board.getObjPoints())
                for corner, point in enumerate(corners)
            }

    def detect(self, bgr, *, draw=True):
        gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
        preview = bgr.copy() if draw else bgr
        points = {}
        if self.spec.kind == "ChArUco":
            corners, ids, marker_corners, marker_ids = self.detector.detectBoard(gray)
            if marker_ids is not None and draw:
                cv.aruco.drawDetectedMarkers(preview, marker_corners, marker_ids)
            if ids is not None:
                if draw:
                    cv.aruco.drawDetectedCornersCharuco(
                        preview, corners.reshape(-1, 1, 2), ids.reshape(-1, 1)
                    )
                points = dict(zip(map(int, ids.ravel()), corners.reshape(-1, 2)))
        else:
            marker_corners, marker_ids, _ = self.detector.detectMarkers(gray)
            if marker_ids is not None:
                if draw:
                    cv.aruco.drawDetectedMarkers(preview, marker_corners, marker_ids)
                for marker_id, corners in zip(marker_ids.ravel(), marker_corners):
                    for index, point in enumerate(corners.reshape(-1, 2)):
                        key = (int(marker_id), index)
                        if key in self.object_points:
                            points[key] = point
        return Observation(points, 0 if marker_ids is None else len(marker_ids), preview)

    def pair(self, first, second):
        ids = sorted(first.points.keys() & second.points.keys())
        if len(ids) < MIN_COMMON_CORNERS:
            raise ValueError(f"Both views need at least {MIN_COMMON_CORNERS} shared board corners.")
        objects = np.asarray([self.object_points[key] for key in ids], dtype=np.float32)
        if np.linalg.matrix_rank(objects[:, :2] - objects[:, :2].mean(axis=0)) != 2:
            raise ValueError("The shared corners must span the board in two directions.")
        return StereoPair(
            objects,
            np.asarray([first.points[key] for key in ids], dtype=np.float32),
            np.asarray([second.points[key] for key in ids], dtype=np.float32),
        )


@dataclass(frozen=True)
class StereoPair:
    objects: np.ndarray
    first: np.ndarray
    second: np.ndarray


@dataclass(frozen=True)
class CameraFit:
    matrix: np.ndarray
    distortion: np.ndarray
    rms_px: float


@dataclass(frozen=True)
class StereoFit:
    first: CameraFit
    second: CameraFit
    second_from_first: np.ndarray
    rms_px: float
    pair_count: int


@dataclass(frozen=True)
class WorkspaceFit:
    first_from_board: np.ndarray
    left_rms_px: float
    right_rms_px: float


def similar_view(first, second, image_size):
    # Compare translation, size and shape after bringing the board positions
    # onto the same planar coordinates. The sets of visible corners may differ.
    homographies = []
    for pair in (first, second):
        homography, _ = cv.findHomography(pair.objects[:, :2].copy(), pair.first)
        if homography is None:
            return False
        homographies.append(homography)
    reference = first.objects[:, :2].reshape(-1, 1, 2).copy()
    projected = [cv.perspectiveTransform(reference, matrix) for matrix in homographies]
    distances = np.linalg.norm(projected[0] - projected[1], axis=2)
    return float(np.median(distances)) < 0.015 * min(image_size)


def transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = translation.ravel()
    return result


def fit_stereo(pairs, image_size):
    if len(pairs) < MIN_PAIRS:
        raise ValueError(f"Capture at least {MIN_PAIRS} different board poses first.")
    objects = [pair.objects for pair in pairs]
    first = [pair.first for pair in pairs]
    second = [pair.second for pair in pairs]
    rms_a, matrix_a, distortion_a, *_ = cv.calibrateCamera(objects, first, image_size, None, None)
    rms_b, matrix_b, distortion_b, *_ = cv.calibrateCamera(objects, second, image_size, None, None)
    rms, _, _, _, _, rotation, translation, _, _ = cv.stereoCalibrate(
        objects, first, second, matrix_a, distortion_a, matrix_b, distortion_b, image_size,
        flags=cv.CALIB_FIX_INTRINSIC,
        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 100, 1e-8),
    )
    if not all(np.isfinite(value).all() for value in (
        rms_a, rms_b, rms, matrix_a, matrix_b, distortion_a, distortion_b, rotation, translation
    )):
        raise ValueError("Calibration did not converge. Try more varied board angles and positions.")
    return StereoFit(
        CameraFit(matrix_a, distortion_a, rms_a),
        CameraFit(matrix_b, distortion_b, rms_b),
        transform(rotation, translation),
        rms,
        len(pairs),
    )


def board_pose(fit, pair):
    ok, rvec, tvec = cv.solvePnP(
        pair.objects, pair.first, fit.first.matrix, fit.first.distortion,
        flags=cv.SOLVEPNP_ITERATIVE,
    )
    if not ok or tvec[2, 0] <= 0:
        raise ValueError("Could not estimate a board pose in front of camera A.")
    first_from_board = transform(cv.Rodrigues(rvec)[0], tvec)
    second_from_board = fit.second_from_first @ first_from_board

    def reprojection_rms(camera, camera_from_board, measured):
        projected, _ = cv.projectPoints(
            pair.objects, cv.Rodrigues(camera_from_board[:3, :3])[0],
            camera_from_board[:3, 3], camera.matrix, camera.distortion,
        )
        errors = projected.reshape(-1, 2) - measured
        return float(np.sqrt(np.mean(np.sum(errors ** 2, axis=1))))

    return WorkspaceFit(
        first_from_board,
        reprojection_rms(fit.first, first_from_board, pair.first),
        reprojection_rms(fit.second, second_from_board, pair.second),
    )


def save_calibration(path, spec, serials, image_size, fps, fit, validation_px, workspace):
    first, second = serials
    payload = {
        "schema_version": 1,
        "units": {"translation": "meter", "reprojection_error": "pixel"},
        "board": asdict(spec),
        "stream": {"width": image_size[0], "height": image_size[1], "fps": fps, "format": "bgr8"},
        "camera_order": list(serials),
        "cameras": {
            serial: {
                "rgb_camera_matrix": camera.matrix.tolist(),
                "rgb_distortion_coefficients": camera.distortion.ravel().tolist(),
                "intrinsic_rms_px": camera.rms_px,
            }
            for serial, camera in zip(serials, (fit.first, fit.second))
        },
        "stereo": {
            "camera_a_serial": first,
            "camera_b_serial": second,
            "T_camera_b_from_camera_a": fit.second_from_first.tolist(),
            "T_camera_a_from_camera_b": np.linalg.inv(fit.second_from_first).tolist(),
            "reprojection_rms_px": fit.rms_px,
            "capture_pairs": fit.pair_count,
            "holdout_camera_b_rms_px": validation_px,
        },
    }
    if workspace is not None:
        first_from_board = workspace.first_from_board
        second_from_board = fit.second_from_first @ first_from_board
        payload["workspace"] = {
            "frame": "calibration_board",
            "T_board_from_camera_a": np.linalg.inv(first_from_board).tolist(),
            "T_board_from_camera_b": np.linalg.inv(second_from_board).tolist(),
            "camera_a_rms_px": workspace.left_rms_px,
            "camera_b_rms_px": workspace.right_rms_px,
        }

    path = Path(path)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as output:
        temporary = Path(output.name)
        try:
            json.dump(payload, output, indent=2, allow_nan=False)
            output.write("\n")
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
