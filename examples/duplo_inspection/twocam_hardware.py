# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run the RGB inspection actor on calibrated SO-101 hardware, in shadow by default.

The serial connection in shadow performs pings and position reads only. Runtime's
normal ``SO101.connect`` configures servos and changes torque even for leaders;
``guarded_so101`` deliberately suppresses both operations. Execution starts only
after fresh cameras/joints and a verified, arm-specific radians mapping pass
validation. It writes the measured position before enabling torque.

One thread owns all serial reads/writes at 100 Hz. Inference runs separately at
80 ms intervals, so a slow prediction cannot block interpolation. Watchdogs latch
on stale input, prediction timeout, tracking error or bus failure. Shutdown uses
Runtime's measured-position hold for an activated arm; shadow disconnect writes
nothing. This is a software guard, not a replacement for a physical stop.

The example JSON intentionally contains null calibration measurements. Complete
Studio's motor setup first, save its LeRobot calibration JSON, then:

* Copy twocam_hardware.example.json and enter the arm port, calibration path and
  three camera identities (top/side D415 serials and wrist UVC device).
* Support the arm; at each of two independently measured fixture poses run
  ``--config arm.json --calibration-sample``. Pair the reported normalized values
  with each joint's angle in the simulation convention, in radians. Enter these
  as normalized_points/radian_points. They determine sign, scale and zero; motor
  drive_mode/homing_offset are already handled by the hardware and Runtime.
  Stop other serial clients first; sampling preserves the existing torque state.
* Enter smaller, verified safe_rad intervals and max_velocity_rad_s per joint.
  Validate several intermediate poses and gripper opening/closing direction in
  shadow before setting calibration_verified=true. No URDF limits are presumed
  to be measurements of this arm. Do not copy another arm's values.
* Run ``--validate-config`` without devices, then live shadow with ``--actor``.
  Add ``--execute`` only for a supervised run after inspecting the shadow trace.

Camera timestamps are host acquisition timestamps. The skew check bounds local
pairing; it does not prove exposure or hardware synchronization. Runtime's D415
backend starts RGB+depth streams, but this runner reads and uses RGB only.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from .twocam_deploy_contract import CTRL_HIGH, CTRL_LOW, JOINT_NAMES
else:
    from twocam_deploy_contract import CTRL_HIGH, CTRL_LOW, JOINT_NAMES

LOG = logging.getLogger(__name__)
CAMERA_NAMES = ("top", "side", "wrist")
POLICY_PERIOD_S = 0.080
SERVO_PERIOD_S = 0.010
REVIEWED_SO101_PLUGIN_VERSION = "0.3.0"  # Private read-only connection hooks belong to the plugin.


class HardwareFault(RuntimeError):
    """A latched input, inference or command fault requiring a new run."""


def _vector(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (6,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain six finite numbers in {tuple(JOINT_NAMES)} order")
    return result.copy()


def _pair(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, (list, tuple)) or len(value) != 2 or any(v is None for v in value):
        raise ValueError(f"{name} needs two measured finite numbers; null placeholders cannot run")
    result = np.asarray(value, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class JointCalibration:
    """Invertible measured mapping between Runtime normalized units and policy radians.

    Body normalized units span [-100, 100]; the gripper spans [0, 100]. They are
    not degrees. ``radian_points`` can increase or decrease, encoding direction.
    EEPROM homing offsets/drive_mode must not be applied again here.
    """

    normalized_origin: np.ndarray
    radian_origin: np.ndarray
    radians_per_normalized: np.ndarray
    lower_rad: np.ndarray
    upper_rad: np.ndarray
    max_velocity_rad_s: np.ndarray

    @classmethod
    def from_dict(cls, mapping: dict[str, Any]) -> JointCalibration:
        """Validate six measured joint mappings and intersect safety/model limits."""
        if not isinstance(mapping, dict) or set(mapping) != set(JOINT_NAMES):
            raise ValueError(f"joint_calibration must contain exactly {tuple(JOINT_NAMES)}")
        origins, rad_origins, slopes, lowers, uppers, velocities = [], [], [], [], [], []
        for i, name in enumerate(JOINT_NAMES):
            joint = mapping[name]
            n = _pair(joint["normalized_points"], f"{name}.normalized_points")
            r = _pair(joint["radian_points"], f"{name}.radian_points")
            safe = _pair(joint["safe_rad"], f"{name}.safe_rad")
            velocity = joint.get("max_velocity_rad_s")
            nlow, nhigh = (0.0, 100.0) if name == "gripper" else (-100.0, 100.0)
            if np.any(n < nlow) or np.any(n > nhigh) or abs(n[1] - n[0]) < 1e-6:
                raise ValueError(f"{name}: normalized_points must differ and lie in [{nlow}, {nhigh}]")
            slope = (r[1] - r[0]) / (n[1] - n[0])
            if abs(slope) < 1e-9:
                raise ValueError(f"{name}: radian_points must differ")
            if safe[0] >= safe[1]:
                raise ValueError(f"{name}: safe_rad must increase")
            if velocity is None or not np.isfinite(float(velocity)) or float(velocity) <= 0:
                raise ValueError(f"{name}: max_velocity_rad_s must be a measured/verified positive limit")
            representable = np.sort(r[0] + (np.array([nlow, nhigh]) - n[0]) * slope)
            lower = max(float(safe[0]), float(CTRL_LOW[i]), float(representable[0]))
            upper = min(float(safe[1]), float(CTRL_HIGH[i]), float(representable[1]))
            if lower >= upper:
                raise ValueError(f"{name}: safe, policy and calibrated hardware intervals do not overlap")
            origins.append(n[0])
            rad_origins.append(r[0])
            slopes.append(slope)
            lowers.append(lower)
            uppers.append(upper)
            velocities.append(float(velocity))
        arrays = [np.asarray(v, dtype=np.float64) for v in (origins, rad_origins, slopes, lowers, uppers, velocities)]
        for array in arrays:
            array.setflags(write=False)
        return cls(*arrays)

    @classmethod
    def from_path(cls, path: str | Path) -> JointCalibration:
        """Read a mapping JSON or a hardware config containing joint_calibration."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data.get("joint_calibration", data))

    def normalized_to_radians(self, values: Any) -> np.ndarray:
        """Convert a canonical six-joint state without concealing out-of-range input."""
        normalized = _vector(values, "normalized state")
        lower = np.array([-100.0] * 5 + [0.0])
        if np.any(normalized < lower - 1e-5) or np.any(normalized > 100.0 + 1e-5):
            raise ValueError("Normalized state exceeds Runtime's calibrated body/gripper ranges")
        return self.radian_origin + (normalized - self.normalized_origin) * self.radians_per_normalized

    def radians_to_normalized(self, q_rad: Any, *, clip: bool = False) -> np.ndarray:
        """Invert the measured mapping; reject unsafe commands unless clip is explicit."""
        q = _vector(q_rad, "radian target")
        if clip:
            q = self.clamp_radians(q)
        elif np.any(q < self.lower_rad - 1e-8) or np.any(q > self.upper_rad + 1e-8):
            raise ValueError("Radian command exceeds calibrated safe/model limits")
        normalized = self.normalized_origin + (q - self.radian_origin) / self.radians_per_normalized
        return np.clip(normalized, np.array([-100.0] * 5 + [0.0]), 100.0)

    def clamp_radians(self, q_rad: Any) -> np.ndarray:
        """Clip a finite six-joint target to the usable calibrated interval."""
        return np.clip(_vector(q_rad, "radian target"), self.lower_rad, self.upper_rad)

    def require_safe(self, q_rad: Any) -> np.ndarray:
        """Reject an observed pose outside the calibrated/model safety interval."""
        q = _vector(q_rad, "observed radians")
        outside = np.flatnonzero((q < self.lower_rad - 1e-5) | (q > self.upper_rad + 1e-5))
        if outside.size:
            readings = ", ".join(
                f"{JOINT_NAMES[i].replace('_', ' ')} {math.degrees(q[i]):.1f}° "
                f"(range {math.degrees(self.lower_rad[i]):.1f}° to {math.degrees(self.upper_rad[i]):.1f}°)"
                for i in outside
            )
            raise HardwareFault(f"Observed pose is outside safe/model limits. Reposition these joints: {readings}")
        return q


def guarded_so101(driver_class: type, **kwargs: Any) -> Any:
    """Construct Runtime's SO101 with a read-only connection and explicit activation.

    Private connection hooks are intentionally overridden because the Runtime
    public connect API has no read-only option. Unit tests exercise both hooks.
    Pin the tested Runtime/plugin versions and review these hooks on upgrades.
    Studio must have configured and calibrated the motor EEPROM beforehand.
    """

    class GuardedSO101(driver_class):
        def __init__(self, **arguments: Any) -> None:
            super().__init__(role="leader", unit="normalized", **arguments)
            self._inspection_activated = False
            self._inspection_torque_enabled = False

        def _configure_servos(self) -> None:
            # Even leader connect normally writes EEPROM/PID registers.
            return

        def _set_torque(self, *, enabled: bool) -> None:
            if self._inspection_activated:
                super()._set_torque(enabled=enabled)
                self._inspection_torque_enabled = enabled

        def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
            if not self._inspection_activated:
                raise HardwareFault("Shadow connection cannot write servo targets")
            super().send_action(action, goal_time=goal_time)

        def activate(self, measured_normalized: np.ndarray) -> None:
            if self._inspection_activated:
                raise HardwareFault("Arm is already activated")
            self.role = "follower"
            self.torque_on_disconnect = True
            self._inspection_activated = True
            # Runtime 0.4.0 sends only the goal; newer drivers also enable torque.
            # Both variants must write the measured goal before the first enable.
            self.send_action(_vector(measured_normalized, "activation pose"))
            if not self._inspection_torque_enabled:
                self._set_torque(enabled=True)

    return GuardedSO101(**kwargs)


def make_arm(config: dict[str, Any]) -> Any:
    """Create, but do not connect, the optional Runtime SO101 plugin."""
    installed = metadata.version("physicalai-so101-plugin")
    if installed != REVIEWED_SO101_PLUGIN_VERSION:
        raise HardwareFault(
            f"Read-only connection hooks were reviewed for physicalai-so101-plugin=={REVIEWED_SO101_PLUGIN_VERSION}; "
            f"found {installed}. "
            "Review the hooks and run the fake-SDK connection test before updating this guard."
        )
    from physicalai.robot.so101 import SO101

    if tuple(SO101.JOINT_ORDER) != tuple(JOINT_NAMES):
        raise HardwareFault("Runtime SO101 joint order differs from the deployed actor contract")
    return guarded_so101(
        SO101,
        port=config["port"],
        calibration=config["motor_calibration"],
        baudrate=int(config.get("baudrate", 1_000_000)),
    )


def make_camera(config: dict[str, Any]) -> Any:
    """Create an RGB Runtime RealSense or UVC camera without opening it."""
    from physicalai.capture import RealSenseCamera, UVCCamera

    arguments = {key: config[key] for key in ("width", "height", "fps")}
    if config["type"] == "realsense":
        # D415 color supports 1920x1080; its mandatory Runtime depth stream does not.
        return RealSenseCamera(
            serial_number=config["serial_number"], color_mode="rgb", depth_width=640, depth_height=480, **arguments
        )
    return UVCCamera(device=config["device"], backend=config.get("backend", "v4l2"), color_mode="rgb", **arguments)


def load_config(path: str | Path, *, require_joint_mapping: bool = True, require_16x9: bool = True) -> dict[str, Any]:
    """Validate JSON and resolve the motor calibration path relative to this config.

    ``require_16x9=False`` admits other camera modes for controllers that adapt the
    frames themselves (the sort supervisor feeds a VLA recorded at 640x480).
    """
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    arm = config["arm"]
    if not isinstance(arm.get("port"), str) or not arm["port"]:
        raise ValueError("arm.port must name this arm's serial device")
    calibration = arm.get("motor_calibration")
    if not isinstance(calibration, str) or not calibration:
        raise ValueError("arm.motor_calibration must name this arm's Studio calibration JSON")
    arm["motor_calibration"] = str((path.parent / calibration).resolve())
    motor_mapping = json.loads(Path(arm["motor_calibration"]).read_text(encoding="utf-8"))
    ids = []
    for name in JOINT_NAMES:
        joint = motor_mapping[name]
        if not 0 <= joint["range_min"] < joint["range_max"] <= 4095:
            raise ValueError(f"{name}: invalid Studio motor calibration range")
        if joint["drive_mode"] not in (0, 1) or "homing_offset" not in joint or int(joint["id"]) <= 0:
            raise ValueError(f"{name}: incomplete Studio motor calibration")
        ids.append(joint["id"])
    if len(set(ids)) != 6:
        raise ValueError("Studio calibration must use six distinct motor IDs")
    if require_joint_mapping:
        JointCalibration.from_dict(config["joint_calibration"])
        cameras = config["cameras"]
        if set(cameras) != set(CAMERA_NAMES):
            raise ValueError("cameras must contain top, side and wrist")
        identities = []
        for name in CAMERA_NAMES:
            camera = cameras[name]
            kind = camera["type"]
            if kind not in ("realsense", "uvc"):
                raise ValueError(f"{name}: camera type must be realsense or uvc")
            identity = camera.get("serial_number" if kind == "realsense" else "device")
            if identity is None or identity == "":
                raise ValueError(f"{name}: specify a stable camera serial/device")
            identities.append((kind, str(identity)))
            if any(int(camera[key]) <= 0 for key in ("width", "height", "fps")):
                raise ValueError(f"{name}: width, height and fps must be positive")
            if require_16x9 and int(camera["width"]) * 9 != int(camera["height"]) * 16:
                raise ValueError(f"{name}: the trained camera profile requires uncropped 16:9 RGB")
        if len(set(identities)) != 3:
            raise ValueError("Each camera role must identify a different physical device")
        Timing.from_dict(config.get("timing", {}))
    return config


@dataclass(frozen=True)
class Timing:
    """Local input/command watchdog limits in monotonic seconds."""

    max_frame_age_s: float = 0.150
    max_camera_skew_s: float = 0.050
    max_joint_age_s: float = 0.050
    max_joint_camera_skew_s: float = 0.150
    policy_timeout_s: float = 0.240
    max_servo_gap_s: float = 0.050
    max_tracking_error_rad: float = 0.250
    startup_timeout_s: float = 8.0
    camera_read_timeout_s: float = 0.150

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> Timing:
        """Reject unknown, nonfinite and nonpositive timing/safety settings."""
        result = cls(**values)
        for name, value in vars(result).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"timing.{name} must be positive and finite")
        if result.policy_timeout_s <= POLICY_PERIOD_S or result.max_servo_gap_s <= SERVO_PERIOD_S:
            raise ValueError("Policy/servo watchdogs must exceed their scheduling periods")
        return result


@dataclass(frozen=True)
class RGBSample:
    """A copied RGB buffer and Runtime's host acquisition metadata."""

    data: np.ndarray
    timestamp: float
    sequence: int


def validate_rgb_bundle(
    frames: dict[str, RGBSample],
    *,
    now: float,
    joint_timestamp: float,
    timing: Timing,
    previous_sequences: dict[str, int] | None = None,
    require_16x9: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reject stale, repeated, future or skewed frames before inference."""
    if set(frames) != set(CAMERA_NAMES):
        raise HardwareFault("Waiting for all three RGB camera streams")
    timestamps = []
    for name in CAMERA_NAMES:
        frame = frames[name]
        if frame.data.dtype != np.uint8 or frame.data.ndim != 3 or frame.data.shape[-1] != 3:
            raise HardwareFault(f"{name}: expected uint8 RGB HxWx3")
        if frame.data.size == 0 or (require_16x9 and frame.data.shape[1] * 9 != frame.data.shape[0] * 16):
            raise HardwareFault(f"{name}: camera profile requires uncropped 16:9 RGB")
        age = now - frame.timestamp
        if not np.isfinite(frame.timestamp) or age < -0.001 or age > timing.max_frame_age_s:
            raise HardwareFault(f"{name}: RGB frame is stale or has an invalid timestamp (age={age:.4f}s)")
        if previous_sequences is not None and frame.sequence <= previous_sequences[name]:
            raise HardwareFault(f"{name}: no new camera frame since the last policy decision")
        timestamps.append(frame.timestamp)
    if max(timestamps) - min(timestamps) > timing.max_camera_skew_s:
        raise HardwareFault("Camera timestamp skew exceeds the configured local pairing limit")
    if max(abs(stamp - joint_timestamp) for stamp in timestamps) > timing.max_joint_camera_skew_s:
        raise HardwareFault("Camera/joint timestamp skew exceeds the configured limit")
    return tuple(frames[name].data for name in CAMERA_NAMES)


class CameraRig:
    """Give each Runtime camera one reader thread and retain only its latest frame."""

    def __init__(
        self, cameras: dict[str, Any], timing: Timing, expected_shapes: dict[str, tuple[int, int, int]]
    ) -> None:
        self.cameras = cameras
        self.timing = timing
        self.expected_shapes = expected_shapes
        self._frames: dict[str, RGBSample] = {}
        self._error: HardwareFault | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._owned_names: set[str] = set()

    def start(self) -> None:
        """Connect cameras before arming; cleanup also covers partial startup failures."""
        for name, camera in self.cameras.items():
            camera.connect(timeout=self.timing.startup_timeout_s)
            thread = threading.Thread(target=self._read, args=(name, camera), name=f"rgb-{name}", daemon=True)
            self._threads.append(thread)
            thread.start()
            self._owned_names.add(name)

    def _read(self, name: str, camera: Any) -> None:
        try:
            while not self._stop.is_set():
                frame = camera.read(timeout=self.timing.camera_read_timeout_s)
                sample = RGBSample(np.asarray(frame.data).copy(), float(frame.timestamp), int(frame.sequence))
                if sample.data.shape != self.expected_shapes[name]:
                    raise HardwareFault(
                        f"{name}: delivered RGB dimensions {sample.data.shape} differ from configured "
                        f"{self.expected_shapes[name]}; recalibrate the camera profile before deployment"
                    )
                with self._lock:
                    previous = self._frames.get(name)
                    if previous is not None and (
                        sample.sequence <= previous.sequence or sample.timestamp <= previous.timestamp
                    ):
                        raise HardwareFault(f"{name}: camera sequence/timestamp did not advance")
                    self._frames[name] = sample
        except Exception as error:
            if not self._stop.is_set():
                with self._lock:
                    self._error = HardwareFault(f"{name} camera failed: {error}")
        finally:
            try:
                camera.disconnect()
            except Exception:
                LOG.exception("Failed to disconnect %s camera", name)

    def snapshot(self) -> dict[str, RGBSample]:
        """Return immutable references; buffers are copied when captured."""
        with self._lock:
            if self._error is not None:
                raise self._error
            return self._frames.copy()

    @property
    def faulted(self) -> bool:
        """Whether acquisition has latched an error, including during startup."""
        with self._lock:
            return self._error is not None

    def close(self) -> None:
        """Finish bounded reads before disconnecting each camera on the same device."""
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=self.timing.camera_read_timeout_s + 1.0)
        for name, camera in self.cameras.items():
            if name in self._owned_names:
                continue
            try:
                camera.disconnect()
            except Exception:
                LOG.exception("Failed to disconnect %s camera", name)
        if any(thread.is_alive() for thread in self._threads):
            raise HardwareFault("Camera worker did not stop within its bounded read timeout")


@dataclass(frozen=True)
class JointSample:
    """Most recent position/finite-difference velocity in policy radians."""

    q_rad: np.ndarray
    qdot_rad_s: np.ndarray
    normalized: np.ndarray
    timestamp: float


class ServoLoop:
    """Own serial I/O and velocity-limited interpolation independently of inference."""

    def __init__(
        self,
        arm: Any,
        calibration: JointCalibration,
        timing: Timing,
        *,
        execute: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.arm, self.calibration, self.timing = arm, calibration, timing
        self.execute, self.clock = execute, clock
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sample: JointSample | None = None
        self._fault: HardwareFault | None = None
        self._last_tick: float | None = None
        self._last_command: np.ndarray | None = None
        self._ramp_start: np.ndarray | None = None
        self._ramp_target: np.ndarray | None = None
        self._ramp_time: float | None = None
        self._prediction_deadline: float | None = None
        self._activated = False
        self._activation_requested = False
        self._last_command_time: float | None = None

    def start(self) -> None:
        """Start one serial owner thread; activation waits for a submitted endpoint."""
        self._thread = threading.Thread(target=self._run, name="so101-servo", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        deadline = self.clock()
        try:
            while not self._stop.is_set():
                self.tick()
                deadline += SERVO_PERIOD_S
                self._stop.wait(max(0.0, deadline - self.clock()))
                if self.clock() > deadline + SERVO_PERIOD_S:
                    deadline = self.clock()
        except Exception as error:
            self.fail(error)
        finally:
            # Runtime disconnect holds a measured position only after activation.
            try:
                self.arm.disconnect()
            except Exception as error:
                self.fail(HardwareFault(f"Serial disconnect/hold failed: {error}"))

    def fail(self, error: Exception) -> None:
        """Latch a fault and prevent any later policy endpoint from being submitted."""
        with self._lock:
            if self._fault is None:
                self._fault = error if isinstance(error, HardwareFault) else HardwareFault(str(error))
            self._stop.set()

    @property
    def faulted(self) -> bool:
        """Whether the serial owner has latched an error."""
        with self._lock:
            return self._fault is not None

    @property
    def started(self) -> bool:
        """Whether the dedicated thread owns serial disconnection."""
        return self._thread is not None

    def raise_if_faulted(self) -> None:
        """Surface failures that happened during the final hold or final loop sleep."""
        with self._lock:
            if self._fault is not None:
                raise self._fault

    def tick(self) -> None:
        """Perform one read and optional command; exposed for fake-clock tests."""
        now = self.clock()
        with self._lock:
            if self._fault is not None or self._stop.is_set():
                raise self._fault or HardwareFault("Servo loop stopped")
            if self._last_tick is not None and now - self._last_tick > self.timing.max_servo_gap_s:
                raise HardwareFault("Serial scheduler missed its watchdog deadline")
            self._last_tick = now
            if self._prediction_deadline is not None and now > self._prediction_deadline:
                raise HardwareFault("Policy prediction watchdog expired")
        observation = self.arm.get_observation()
        stamp = float(observation.timestamp)
        received = self.clock()
        if received - now > self.timing.max_servo_gap_s:
            raise HardwareFault("Serial observation blocked beyond the scheduler watchdog")
        if not np.isfinite(stamp) or not -0.001 <= received - stamp <= self.timing.max_joint_age_s:
            raise HardwareFault("Joint observation is stale or has an invalid timestamp")
        normalized = _vector(observation.joint_positions, "Runtime normalized observation")
        q = self.calibration.require_safe(self.calibration.normalized_to_radians(normalized))
        with self._lock:
            if self._stop.is_set():
                return
            previous = self._sample
            if previous is not None and stamp <= previous.timestamp:
                raise HardwareFault("Joint observation timestamp did not advance")
            velocity = np.zeros(6) if previous is None else (q - previous.q_rad) / (stamp - previous.timestamp)
            self._sample = JointSample(q, velocity, normalized, stamp)
            if self._last_command is None:
                self._last_command = q.copy()
                self._last_command_time = received
            if self.execute and self._activation_requested and not self._activated:
                # The same owner thread reads and activates, with a fresh observed pose.
                self.arm.activate(normalized)
                self._activated = True
                self._last_command = q.copy()
                self._last_command_time = received
                self._prediction_deadline = received + self.timing.policy_timeout_s
                return
            if self._ramp_time is None:
                return
            if self.execute and np.max(np.abs(q - self._last_command)) > self.timing.max_tracking_error_rad:
                raise HardwareFault("Observed joint tracking error exceeds the configured limit")
            alpha = np.clip((received - self._ramp_time) / POLICY_PERIOD_S, 0.0, 1.0)
            desired = self._ramp_start + alpha * (self._ramp_target - self._ramp_start)
            # Training interpolates toward the raw actor endpoint before clipping.
            desired = self.calibration.clamp_radians(desired)
            # Do not catch up with a large jump after serial jitter.
            command_dt = max(0.0, min(received - self._last_command_time, SERVO_PERIOD_S))
            max_step = self.calibration.max_velocity_rad_s * command_dt
            command = self._last_command + np.clip(desired - self._last_command, -max_step, max_step)
            command = self.calibration.clamp_radians(command)
            if self.execute:
                self.arm.send_action(self.calibration.radians_to_normalized(command), goal_time=SERVO_PERIOD_S)
            self._last_command = command.copy()
            self._last_command_time = received

    def request_activation(self) -> None:
        """Ask the serial owner to write its next measured pose before enabling torque."""
        with self._lock:
            self.snapshot()
            if not self.execute:
                raise HardwareFault("Shadow sessions cannot activate the arm")
            self._activation_requested = True

    @property
    def activated(self) -> bool:
        """Whether the serial owner has completed explicit torque activation."""
        with self._lock:
            return self._activated

    def applied_target(self) -> np.ndarray:
        """Return the latest sent (or shadow-interpolated) command for actor feedback."""
        with self._lock:
            self.snapshot()
            return self._last_command.copy()

    def snapshot(self) -> JointSample:
        """Read fresh joint state without sharing the serial connection."""
        with self._lock:
            if self._fault is not None:
                raise self._fault
            if self._sample is None:
                raise HardwareFault("Waiting for the first joint observation")
            sample = self._sample
            if self.clock() - sample.timestamp > self.timing.max_joint_age_s:
                raise HardwareFault("Joint state watchdog expired")
            return JointSample(
                sample.q_rad.copy(), sample.qdot_rad_s.copy(), sample.normalized.copy(), sample.timestamp
            )

    def submit(self, target_rad: Any) -> np.ndarray:
        """Schedule a safe endpoint and return the endpoint the controller should record."""
        with self._lock:
            self.snapshot()
            if self._stop.is_set():
                raise HardwareFault("Cannot submit to a stopped servo loop")
            if self.execute and not self._activated:
                raise HardwareFault("Cannot submit execution targets before measured-pose activation")
            raw_target = _vector(target_rad, "raw radian endpoint")
            target = self.calibration.clamp_radians(raw_target)
            limit = self.calibration.max_velocity_rad_s * POLICY_PERIOD_S
            endpoint = self._last_command + np.clip(target - self._last_command, -limit, limit)
            self._ramp_start, self._ramp_target = self._last_command.copy(), raw_target
            self._ramp_time = self.clock()
            self._prediction_deadline = self._ramp_time + self.timing.policy_timeout_s
            return endpoint.copy()

    def close(self) -> None:
        """Stop the serial owner and wait for its measured-position hold/disconnect."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                raise HardwareFault("Serial worker did not stop; use the physical stop and inspect the bus")


def paired_observation(servo, rig, timing, deadline, previous_sequences=None, require_16x9=True):
    """Wait for a fresh joint/RGB pair within this decision's time budget."""
    while True:
        try:
            sample, frames = servo.snapshot(), rig.snapshot()
            images = validate_rgb_bundle(
                frames,
                now=time.monotonic(),
                joint_timestamp=sample.timestamp,
                timing=timing,
                previous_sequences=previous_sequences,
                require_16x9=require_16x9,
            )
            return sample, frames, images
        except HardwareFault:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or servo.faulted or rig.faulted:
                raise
            # Independent camera workers can briefly straddle two frames.
            time.sleep(min(SERVO_PERIOD_S, remaining))


def run_live(
    controller: Any,
    config: dict[str, Any],
    *,
    execute: bool = False,
    seconds: float = 30.0,
    arm_factory: Callable[[dict[str, Any]], Any] = make_arm,
    camera_factory: Callable[[dict[str, Any]], Any] = make_camera,
    require_16x9: bool = True,
) -> dict[str, Any]:
    """Run a bounded live session; factories allow device-free integration tests."""
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be positive and finite")
    if execute and config.get("calibration_verified") is not True:
        raise ValueError("--execute requires calibration_verified=true after independent pose/direction checks")
    calibration = JointCalibration.from_dict(config["joint_calibration"])
    timing = Timing.from_dict(config.get("timing", {}))
    arm = arm_factory(config["arm"])
    cameras = {name: camera_factory(config["cameras"][name]) for name in CAMERA_NAMES}
    expected_shapes = {
        name: (int(config["cameras"][name]["height"]), int(config["cameras"][name]["width"]), 3)
        for name in CAMERA_NAMES
    }
    rig = CameraRig(cameras, timing, expected_shapes)
    servo = ServoLoop(arm, calibration, timing, execute=execute)
    decisions, inference_ms, deadline_misses = 0, [], 0
    started = time.monotonic()
    connected = False
    try:
        arm.connect()
        connected = True
        rig.start()
        # Native camera startup can block the serial thread before the first pose.
        servo.start()
        sample, _, warm_images = paired_observation(servo, rig, timing, time.monotonic() + timing.startup_timeout_s,
                                                    require_16x9=require_16x9)
        # Warm the actual preprocessing/model on synchronized real input while still read-only.
        controller.reset(sample.q_rad)
        warm_started = time.monotonic()
        _vector(controller.step(*warm_images, sample.q_rad, sample.qdot_rad_s), "warmup actor target")
        warmup_ms = (time.monotonic() - warm_started) * 1000
        sample, _, _ = paired_observation(servo, rig, timing, time.monotonic() + timing.startup_timeout_s,
                                          require_16x9=require_16x9)
        if execute:
            servo.request_activation()
            deadline = time.monotonic() + timing.policy_timeout_s
            while not servo.activated:
                servo.snapshot()
                if time.monotonic() >= deadline:
                    raise HardwareFault("Serial activation did not complete before its deadline")
                time.sleep(SERVO_PERIOD_S)
            sample = servo.snapshot()
        controller.reset(sample.q_rad)
        previous_sequences = None
        next_decision = time.monotonic()
        end = next_decision + seconds
        while time.monotonic() < end:
            sample, frames, images = paired_observation(
                servo, rig, timing, next_decision + POLICY_PERIOD_S, previous_sequences, require_16x9
            )
            begin = time.monotonic()
            if begin >= end:
                break
            controller.set_applied(servo.applied_target())
            target = controller.step(*images, sample.q_rad, sample.qdot_rad_s)
            finished = time.monotonic()
            if finished - begin > timing.policy_timeout_s:
                raise HardwareFault("Inference exceeded the prediction watchdog; target discarded")
            # Inputs can age while inference runs. Discard the result if acquisition failed.
            rig.snapshot()  # Surface capture faults that occurred during inference.
            validate_rgb_bundle(frames, now=finished, joint_timestamp=sample.timestamp, timing=timing,
                                require_16x9=require_16x9)
            if finished >= end:
                break
            applied = servo.submit(getattr(controller, "raw_target", target))
            controller.set_applied(applied)
            previous_sequences = {name: frames[name].sequence for name in CAMERA_NAMES}
            inference_ms.append((finished - begin) * 1000)
            decisions += 1
            if decisions == 1 or decisions % 12 == 0:
                LOG.info(
                    "%s decision=%d inference_ms=%.2f target_rad=%s",
                    "execute" if execute else "shadow",
                    decisions,
                    inference_ms[-1],
                    np.round(applied, 4).tolist(),
                )
            next_decision += POLICY_PERIOD_S
            now = time.monotonic()
            if next_decision < now:
                skipped = math.ceil((now - next_decision) / POLICY_PERIOD_S)
                deadline_misses += skipped
                next_decision += skipped * POLICY_PERIOD_S
            time.sleep(max(0.0, min(next_decision, end) - now))
    except BaseException as error:
        servo.fail(HardwareFault(str(error)))
        raise
    finally:
        try:
            servo.close()
        finally:
            if connected and not servo.started:
                arm.disconnect()
            rig.close()
    servo.raise_if_faulted()
    rig.snapshot()
    return {
        "mode": "execute" if execute else "shadow",
        "decisions": decisions,
        "duration_s": time.monotonic() - started,
        "policy_period_s": POLICY_PERIOD_S,
        "servo_period_s": SERVO_PERIOD_S,
        "policy_deadline_misses": deadline_misses,
        "warmup_ms": warmup_ms,
        "inference_ms_p50": float(np.median(inference_ms)) if inference_ms else None,
        "inference_ms_p95": float(np.percentile(inference_ms, 95)) if inference_ms else None,
        "timestamp_basis": "host_monotonic_acquisition; not exposure synchronization",
    }


def main() -> None:
    """Validate, sample a supported arm, or run the actor in live shadow/execute mode."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--actor", type=Path, help="Exported actor artifact accepted by twocam_export.load_actor")
    parser.add_argument("--backend", choices=("openvino", "torch"), default="openvino")
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--execute", action="store_true", help="Explicitly enable position commands and torque")
    parser.add_argument("--seconds", type=float, default=30.0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validate-config", action="store_true", help="Offline validation; no devices are opened")
    modes.add_argument(
        "--calibration-sample", action="store_true", help="Read one normalized pose, without motor writes"
    )
    args = parser.parse_args()
    if args.execute and (args.validate_config or args.calibration_sample):
        parser.error("--execute cannot be combined with validation or read-only calibration sampling")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config, require_joint_mapping=not args.calibration_sample)
    if args.validate_config:
        calibration = JointCalibration.from_dict(config["joint_calibration"])
        print(
            json.dumps(
                {
                    "valid": True,
                    "joint_names": list(JOINT_NAMES),
                    "safe_low_rad": calibration.lower_rad.tolist(),
                    "safe_high_rad": calibration.upper_rad.tolist(),
                    "execution_calibration_verified": config.get("calibration_verified") is True,
                },
                indent=2,
            )
        )
        return
    if args.calibration_sample:
        arm = make_arm(config["arm"])
        try:
            arm.connect()
            observation = arm.get_observation()
            print(
                json.dumps(
                    {
                        "joint_names": list(JOINT_NAMES),
                        "unit": "normalized",
                        "pose": _vector(observation.joint_positions, "calibration sample").tolist(),
                        "timestamp": float(observation.timestamp),
                        "servo_writes": False,
                    },
                    indent=2,
                )
            )
        finally:
            arm.disconnect()
        return
    if args.actor is None:
        parser.error("--actor is required for a live shadow or execute run")
    if __package__:
        from .twocam_deploy import Controller
        from .twocam_export import load_actor
    else:
        from twocam_deploy import Controller
        from twocam_export import load_actor
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    actor = load_actor(args.actor, args.backend, device=args.device)
    print(json.dumps(run_live(Controller(actor), config, execute=args.execute, seconds=args.seconds), indent=2))


if __name__ == "__main__":
    main()
