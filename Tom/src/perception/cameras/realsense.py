"""RGB and depth acquisition through the RealSense SDK."""

from dataclasses import dataclass
from time import monotonic

import numpy as np
import pyrealsense2 as rs


@dataclass(frozen=True)
class CameraFrame:
    image: np.ndarray
    number: int
    received_at: float
    meters_per_unit: float | None = None


class RealSenseCameras:
    def __init__(self):
        self.context = rs.context()
        self.pipelines = {}
        self.depth = False

    def devices(self):
        return {
            device.get_info(rs.camera_info.serial_number): device.get_info(rs.camera_info.name)
            for device in self.context.query_devices()
        }

    def start(self, serials, width, height, fps, *, depth=False):
        if len(serials) != 2 or len(set(serials)) != 2:
            raise ValueError("Choose two different RealSense cameras.")
        self.stop()
        self.depth = depth
        stream, pixel_format = (rs.stream.depth, rs.format.z16) if depth else (rs.stream.color, rs.format.bgr8)
        starting_serial = None
        try:
            for serial in serials:
                starting_serial = serial
                pipeline = rs.pipeline(self.context)
                config = rs.config()
                config.enable_device(serial)
                config.enable_stream(stream, width, height, pixel_format, fps)
                pipeline.start(config)
                self.pipelines[serial] = pipeline
        except RuntimeError as exc:
            self.stop()
            raise RuntimeError(
                f"Camera {starting_serial} could not start {stream} at {width}×{height} @ {fps} fps. "
                f"Try another profile or check the USB connection.\n{exc}"
            ) from exc

    def poll(self):
        for serial, pipeline in self.pipelines.items():
            frames = pipeline.poll_for_frames()
            if frames:
                frame = frames.get_depth_frame() if self.depth else frames.get_color_frame()
                if frame:
                    yield serial, CameraFrame(
                        np.asanyarray(frame.get_data()).copy(),
                        frame.get_frame_number(),
                        monotonic(),
                        frame.get_units() if self.depth else None,
                    )

    def stop(self):
        pipelines, self.pipelines = self.pipelines, {}
        for pipeline in pipelines.values():
            try:
                pipeline.stop()
            except RuntimeError:
                # A disconnected device may already have stopped its pipeline.
                continue


class RealSenseRGB:
    """Open a D415 RGB sensor by serial; use the best available station profile."""

    def __init__(self, serial: str):
        self.pipeline = rs.pipeline()
        errors = []
        for width, height, fps in ((1920, 1080, 30), (1920, 1080, 15), (1280, 720, 15), (640, 480, 15)):
            config = rs.config()
            config.enable_device(serial)
            config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
            try:
                self.pipeline.start(config)
                self.fps = fps
                break
            except RuntimeError as exc:
                errors.append(str(exc))
        else:
            raise OSError(f"Could not start D415 {serial}. Close other viewers and check USB. {errors[-1]}")

    def read(self):
        color = self.pipeline.wait_for_frames(2500).get_color_frame()
        return (True, np.asanyarray(color.get_data()).copy()) if color else (False, None)

    def release(self):
        self.pipeline.stop()
