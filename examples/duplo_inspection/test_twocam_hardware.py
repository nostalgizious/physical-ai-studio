# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Device-free guards for normalized calibration and concurrent SO-101 deployment."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
import twocam_hardware
from twocam_hardware import (
    CAMERA_NAMES,
    JOINT_NAMES,
    HardwareFault,
    JointCalibration,
    RGBSample,
    ServoLoop,
    Timing,
    guarded_so101,
    run_live,
    validate_rgb_bundle,
)


def measured_mapping(*, velocity: float = 1.0) -> dict:
    """Synthetic fixture measurements, never calibration values for a real arm."""
    return {
        name: {
            "normalized_points": [0, 100] if name == "gripper" else [-100, 100],
            "radian_points": [0, 1] if name == "gripper" else ([-1, 1] if i % 2 == 0 else [1, -1]),
            "safe_rad": [0.1, 0.7] if name == "gripper" else [-0.5, 0.5],
            "max_velocity_rad_s": velocity,
        }
        for i, name in enumerate(JOINT_NAMES)
    }


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float = 0.01) -> None:
        self.now += dt


class FakeArm:
    def __init__(self, calibration: JointCalibration, clock=time.monotonic) -> None:
        self.calibration, self.clock = calibration, clock
        self.q = np.array([0.0] * 5 + [0.4])
        self.commands: list[tuple[float, np.ndarray]] = []
        self.reads = 0
        self.activations = 0
        self.connected = False
        self.closed = False
        self.observation_delay = 0.0
        self.follow = True

    def connect(self) -> None:
        self.connected = True

    def get_observation(self) -> SimpleNamespace:
        self.reads += 1
        return SimpleNamespace(
            joint_positions=self.calibration.radians_to_normalized(self.q),
            timestamp=self.clock() - self.observation_delay,
        )

    def activate(self, normalized: np.ndarray) -> None:
        self.activations += 1
        self.send_action(normalized)

    def send_action(self, normalized: np.ndarray, **_kwargs) -> None:
        q = self.calibration.normalized_to_radians(normalized)
        self.commands.append((self.clock(), q.copy()))
        if self.follow:
            self.q = q.copy()

    def disconnect(self) -> None:
        self.closed = True


def test_measured_signed_mapping_round_trip_and_clipping() -> None:
    calibration = JointCalibration.from_dict(measured_mapping())
    normalized = np.array([25, 25, -30, -30, 10, 40])
    q = calibration.normalized_to_radians(normalized)
    np.testing.assert_allclose(q, [0.25, -0.25, -0.3, 0.3, 0.1, 0.4])
    np.testing.assert_allclose(calibration.radians_to_normalized(q), normalized)
    # The gripper is a percentage with its own measured mapping, never degrees.
    np.testing.assert_allclose(calibration.radians_to_normalized([0, 0, 0, 0, 0, 0.4])[-1], 40)
    with pytest.raises(ValueError, match="safe/model"):
        calibration.radians_to_normalized([1, 0, 0, 0, 0, 0.4])
    np.testing.assert_allclose(calibration.radians_to_normalized([1, 0, 0, 0, 0, 0.4], clip=True)[0], 50)
    with pytest.raises(ValueError, match="ranges"):
        calibration.normalized_to_radians([0, 0, 0, 0, 0, -1])
    with pytest.raises(ValueError, match="finite"):
        calibration.clamp_radians([0, 0, 0, 0, np.nan, 0.4])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("normalized_points", [0, 0]),
        ("radian_points", [0, 0]),
        ("safe_rad", [0.2, 0.1]),
        ("max_velocity_rad_s", 0),
        ("normalized_points", [None, None]),
    ],
)
def test_invalid_or_unmeasured_calibration_fails(field: str, value) -> None:
    mapping = measured_mapping()
    mapping[JOINT_NAMES[0]][field] = value
    with pytest.raises(ValueError):
        JointCalibration.from_dict(mapping)


def test_mapping_uses_policy_and_representable_hardware_intersection() -> None:
    mapping = measured_mapping()
    mapping["shoulder_pan"]["safe_rad"] = [-10, 10]
    calibration = JointCalibration.from_dict(mapping)
    assert calibration.lower_rad[0] == -1  # Measured hardware span is narrower than the model.
    assert calibration.upper_rad[0] == 1


def test_runtime_shadow_connect_read_disconnect_performs_no_servo_writes(monkeypatch) -> None:
    """Exercise the installed Runtime driver with a fake SDK, not a fake connect method."""
    driver = pytest.importorskip("physicalai_so101_plugin.so101")
    writes = []

    class Port:
        def __init__(self, _port) -> None:
            self.closed = False

        def openPort(self) -> bool:
            return True

        def closePort(self) -> None:
            self.closed = True

        def setBaudRate(self, _baudrate) -> bool:
            return True

        def setPacketTimeoutMillis(self, _timeout) -> None:
            return

    class Packet:
        def __init__(self, *_args) -> None:
            return

        def ping(self, *_args) -> tuple[int, int, int]:
            return 1, 0, 0

        def write1ByteTxRx(self, _port, servo, address, value) -> tuple[int, int]:
            writes.append(("register", servo, address, value))
            return 0, 0

        write2ByteTxRx = write1ByteTxRx

    class ReadGroup:
        def __init__(self, *_args) -> None:
            return

        def addParam(self, _servo) -> bool:
            return True

        def txRxPacket(self) -> int:
            return 0

        def isAvailable(self, *_args) -> bool:
            return True

        def getData(self, *_args) -> int:
            return 2048

    class WriteGroup:
        def __init__(self, _port, _packet, address, _size) -> None:
            self.address = address

        def clearParam(self) -> None:
            return

        def addParam(self, *_args) -> bool:
            return True

        def txPacket(self) -> int:
            writes.append(("sync", self.address))
            return 0

    for name, replacement in (
        ("PortHandler", Port),
        ("PacketHandler", Packet),
        ("GroupSyncRead", ReadGroup),
        ("GroupSyncWrite", WriteGroup),
    ):
        monkeypatch.setattr(driver, name, replacement)
    calibration = {
        name: {"id": i + 1, "drive_mode": i % 2, "homing_offset": 123, "range_min": 100, "range_max": 4000}
        for i, name in enumerate(JOINT_NAMES)
    }
    arm = guarded_so101(driver.SO101, port="FAKE_NO_HARDWARE", calibration=calibration)
    arm.connect()
    observation = arm.get_observation()
    with pytest.raises(HardwareFault, match="Shadow"):
        arm.send_action(observation.joint_positions)
    arm.disconnect()
    assert writes == []
    # Explicit execution must write the current goal before enabling any torque.
    arm.connect()
    arm.activate(arm.get_observation().joint_positions)
    assert writes[0] == ("sync", driver.STS3215Addr.GOAL_POSITION)
    assert any(
        (item[0] == "register" and item[2] == driver.STS3215Addr.TORQUE_ENABLE and item[3] == 1)
        or (item[0] == "sync" and item[1] == driver.STS3215Addr.TORQUE_ENABLE)
        for item in writes[1:]
    )
    arm.disconnect()


def rgb_frames(stamp: float = 100.0, sequence: int = 1) -> dict[str, RGBSample]:
    return {name: RGBSample(np.zeros((9, 16, 3), np.uint8), stamp, sequence) for name in CAMERA_NAMES}


@pytest.mark.parametrize("failure", ["stale", "future", "camera_skew", "joint_skew", "repeat", "bgr_shape"])
def test_camera_pairing_rejects_invalid_input(failure: str) -> None:
    frames = rgb_frames()
    previous = None
    stamp, now = 100.0, 100.01
    if failure == "stale":
        now = 100.3
    elif failure == "future":
        now = 99.9
    elif failure == "camera_skew":
        frames["wrist"] = RGBSample(frames["wrist"].data, 99.94, 1)
    elif failure == "joint_skew":
        stamp = 99.8
    elif failure == "repeat":
        previous = dict.fromkeys(CAMERA_NAMES, 1)
    else:
        frames["wrist"] = RGBSample(np.zeros((2, 3), np.uint8), 100, 1)
    with pytest.raises(HardwareFault):
        validate_rgb_bundle(frames, now=now, joint_timestamp=stamp, timing=Timing(), previous_sequences=previous)


@pytest.mark.parametrize("recovers", [True, False])
def test_policy_pairing_waits_for_all_cameras_within_one_tick(monkeypatch, recovers) -> None:
    clock = FakeClock()
    monkeypatch.setattr(twocam_hardware, "time", SimpleNamespace(monotonic=clock, sleep=clock.advance))
    servo = SimpleNamespace(snapshot=lambda: SimpleNamespace(timestamp=clock()), faulted=False)
    previous = dict.fromkeys(CAMERA_NAMES, 1)

    def snapshot():
        frames = rgb_frames(clock(), sequence=2)
        if not recovers or clock() < 100.02:
            frames["wrist"] = RGBSample(frames["wrist"].data, 100, 1)
        return frames

    rig = SimpleNamespace(snapshot=snapshot, faulted=False)
    deadline = clock() + twocam_hardware.POLICY_PERIOD_S
    if recovers:
        _, frames, _ = twocam_hardware.paired_observation(servo, rig, Timing(), deadline, previous)
        assert frames["wrist"].sequence == 2 and 100.02 <= clock() < deadline
    else:
        with pytest.raises(HardwareFault, match="no new camera frame"):
            twocam_hardware.paired_observation(servo, rig, Timing(), deadline, previous)
        assert clock() == pytest.approx(deadline)


def test_servo_shadow_never_activates_or_sends() -> None:
    clock = FakeClock()
    calibration = JointCalibration.from_dict(measured_mapping())
    arm = FakeArm(calibration, clock)
    servo = ServoLoop(arm, calibration, Timing(), clock=clock)
    servo.tick()
    servo.submit(np.array([0.4] * 5 + [0.6]))
    for _ in range(8):
        clock.advance()
        servo.tick()
    assert arm.activations == 0
    assert arm.commands == []
    np.testing.assert_allclose(servo.applied_target(), [0.08] * 5 + [0.48], atol=1e-10)
    with pytest.raises(HardwareFault, match="Shadow"):
        servo.request_activation()


def test_interpolate_raw_endpoint_before_clipping() -> None:
    clock = FakeClock()
    calibration = JointCalibration.from_dict(measured_mapping(velocity=100))
    arm = FakeArm(calibration, clock)
    servo = ServoLoop(arm, calibration, Timing(), clock=clock)
    servo.tick()
    raw = np.ones(6)
    start = servo.applied_target()
    servo.submit(raw)
    clock.advance()
    servo.tick()
    expected = calibration.clamp_radians(start + (raw - start) / 8)
    np.testing.assert_allclose(servo.applied_target(), expected, atol=1e-10)


def test_servo_execution_activates_at_measured_pose_then_bounds_velocity() -> None:
    clock = FakeClock()
    calibration = JointCalibration.from_dict(measured_mapping(velocity=0.5))
    arm = FakeArm(calibration, clock)
    servo = ServoLoop(arm, calibration, Timing(), execute=True, clock=clock)
    servo.tick()
    with pytest.raises(HardwareFault, match="before measured-pose"):
        servo.submit(arm.q)
    servo.request_activation()
    clock.advance()
    servo.tick()
    assert arm.activations == 1
    np.testing.assert_array_equal(arm.commands[0][1], [0] * 5 + [0.4])
    endpoint = servo.submit([0.5] * 5 + [0.7])
    np.testing.assert_allclose(endpoint, [0.04] * 5 + [0.44])
    for _ in range(8):
        clock.advance()
        servo.tick()
    for (t0, q0), (t1, q1) in zip(arm.commands, arm.commands[1:], strict=False):
        assert np.all(np.abs(q1 - q0) <= calibration.max_velocity_rad_s * (t1 - t0) + 1e-10)


def test_stale_joint_and_policy_watchdog_fail_before_send() -> None:
    clock = FakeClock()
    calibration = JointCalibration.from_dict(measured_mapping())
    arm = FakeArm(calibration, clock)
    servo = ServoLoop(arm, calibration, Timing(max_servo_gap_s=1), clock=clock)
    servo.tick()
    servo.submit(arm.q)
    clock.advance(0.25)
    with pytest.raises(HardwareFault, match="Policy prediction"):
        servo.tick()
    assert arm.commands == []
    other = ServoLoop(arm, calibration, Timing(), clock=clock)
    arm.observation_delay = 0.1
    with pytest.raises(HardwareFault, match="Joint observation is stale"):
        other.tick()


def test_latched_fault_rejects_subsequent_submission() -> None:
    clock = FakeClock()
    calibration = JointCalibration.from_dict(measured_mapping())
    arm = FakeArm(calibration, clock)
    servo = ServoLoop(arm, calibration, Timing(), clock=clock)
    servo.tick()
    servo.fail(HardwareFault("simulated camera failure"))
    with pytest.raises(HardwareFault, match="simulated camera failure"):
        servo.submit(arm.q)
    assert arm.commands == []


class FakeCamera:
    def __init__(self) -> None:
        self.sequence = 0
        self.closed = False

    def connect(self, **_kwargs) -> None:
        return

    def read(self, **_kwargs) -> RGBSample:
        time.sleep(1 / 30)
        self.sequence += 1
        return RGBSample(np.zeros((9, 16, 3), np.uint8), time.monotonic(), self.sequence)

    def disconnect(self) -> None:
        self.closed = True


@pytest.mark.parametrize("execute", [False, True])
def test_live_keeps_serial_reads_running_during_inference_and_cleans_up(execute: bool) -> None:
    calibration = JointCalibration.from_dict(measured_mapping())
    arm = FakeArm(calibration)
    cameras = []
    concurrent_reads = []
    resets = []

    class Controller:
        def reset(self, q) -> None:
            self.q = q
            resets.append(arm.activations)

        def set_applied(self, q) -> None:
            self.applied = q

        def step(self, _top, _side, _wrist, q, _qdot) -> np.ndarray:
            if not concurrent_reads:
                assert arm.commands == [] and arm.activations == 0  # Actual warmup is observe-only.
            before = arm.reads
            time.sleep(0.035)
            concurrent_reads.append(arm.reads - before)
            self.raw_target = q + 0.01
            return self.raw_target

    def camera_factory(_config) -> FakeCamera:
        camera = FakeCamera()
        cameras.append(camera)
        return camera

    config = {
        "joint_calibration": measured_mapping(),
        "calibration_verified": True,
        "arm": {},
        "cameras": {name: {"width": 16, "height": 9} for name in CAMERA_NAMES},
        "timing": {"max_joint_age_s": 0.1, "max_servo_gap_s": 0.1},
    }
    report = run_live(
        Controller(), config, execute=execute, seconds=0.18, arm_factory=lambda _: arm, camera_factory=camera_factory
    )
    assert report["mode"] == ("execute" if execute else "shadow") and report["decisions"] >= 2
    assert min(concurrent_reads) >= 2
    assert report["warmup_ms"] >= 30 and resets == [0, int(execute)]
    assert arm.closed and all(camera.closed for camera in cameras)
    if execute:
        assert arm.commands and arm.activations == 1
    else:
        assert arm.commands == [] and arm.activations == 0


def test_unexpected_camera_dimensions_fail_before_activation_and_clean_up() -> None:
    calibration = JointCalibration.from_dict(measured_mapping())
    arm = FakeArm(calibration)
    cameras = []

    def camera_factory(_config) -> FakeCamera:
        camera = FakeCamera()
        cameras.append(camera)
        return camera

    config = {
        "calibration_verified": True,
        "joint_calibration": measured_mapping(),
        "arm": {},
        "cameras": {name: {"width": 32, "height": 18} for name in CAMERA_NAMES},
        "timing": {"max_joint_age_s": 0.1, "max_servo_gap_s": 0.1},
    }
    with pytest.raises(HardwareFault, match="delivered RGB dimensions"):
        run_live(object(), config, execute=True, arm_factory=lambda _: arm, camera_factory=camera_factory)
    assert arm.commands == [] and arm.activations == 0
    assert arm.closed and all(camera.closed for camera in cameras)


def test_failing_model_warmup_cleans_up_without_enabling_torque() -> None:
    calibration = JointCalibration.from_dict(measured_mapping())
    arm = FakeArm(calibration)
    cameras = []

    class BrokenController:
        def reset(self, _q) -> None:
            return

        def step(self, *_args) -> np.ndarray:
            raise ValueError("invalid warmup output")

    def camera_factory(_config) -> FakeCamera:
        camera = FakeCamera()
        cameras.append(camera)
        return camera

    config = {
        "calibration_verified": True,
        "joint_calibration": measured_mapping(),
        "arm": {},
        "cameras": {name: {"width": 16, "height": 9} for name in CAMERA_NAMES},
        "timing": {"max_joint_age_s": 0.1, "max_servo_gap_s": 0.1},
    }
    with pytest.raises(ValueError, match="invalid warmup output"):
        run_live(BrokenController(), config, execute=True, arm_factory=lambda _: arm, camera_factory=camera_factory)
    assert arm.commands == [] and arm.activations == 0
    assert arm.closed and all(camera.closed for camera in cameras)


def test_execute_requires_verified_calibration_before_constructing_any_devices() -> None:
    def forbidden_factory(_config):
        raise AssertionError("Device factory must not run before execute verification")

    with pytest.raises(ValueError, match="calibration_verified"):
        run_live(object(), {}, execute=True, arm_factory=forbidden_factory, camera_factory=forbidden_factory)


def test_unreviewed_driver_version_is_rejected_before_creating_an_arm(monkeypatch) -> None:
    monkeypatch.setattr(twocam_hardware.metadata, "version", lambda _: "99.0.0")
    with pytest.raises(HardwareFault, match="Read-only connection hooks were reviewed"):
        twocam_hardware.make_arm({})


def test_config_resolves_calibration_path_and_rejects_non_native_camera_profile(tmp_path) -> None:
    motors = {
        name: {"id": i + 1, "drive_mode": 0, "homing_offset": 123, "range_min": 100, "range_max": 4000}
        for i, name in enumerate(JOINT_NAMES)
    }
    (tmp_path / "motors.json").write_text(json.dumps(motors))
    config = {
        "arm": {"port": "FAKE_NO_HARDWARE", "motor_calibration": "motors.json"},
        "joint_calibration": measured_mapping(),
        "cameras": {
            "top": {"type": "realsense", "serial_number": "fake_top", "width": 1920, "height": 1080, "fps": 30},
            "side": {"type": "realsense", "serial_number": "fake_side", "width": 1920, "height": 1080, "fps": 30},
            "wrist": {"type": "uvc", "device": "fake_wrist", "width": 1920, "height": 1080, "fps": 30},
        },
    }
    path = tmp_path / "hardware.json"
    path.write_text(json.dumps(config))
    loaded = twocam_hardware.load_config(path)
    assert loaded["arm"]["motor_calibration"] == str(tmp_path / "motors.json")
    np.testing.assert_allclose(JointCalibration.from_path(path).lower_rad, [-0.5] * 5 + [0.1])
    config["cameras"]["wrist"].update(width=640, height=480)
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="16:9"):
        twocam_hardware.load_config(path)
    # The two-pose sampling command can bootstrap an unfinished joint/camera mapping.
    config["joint_calibration"] = {}
    path.write_text(json.dumps(config))
    twocam_hardware.load_config(path, require_joint_mapping=False)


def test_inference_stall_triggers_independent_serial_watchdog_and_hold_shutdown() -> None:
    calibration = JointCalibration.from_dict(measured_mapping())
    arm = FakeArm(calibration)
    cameras = []
    disconnect_during_inference = []

    class StallingController:
        def __init__(self) -> None:
            self.steps = 0

        def reset(self, _q) -> None:
            return

        def set_applied(self, _q) -> None:
            return

        def step(self, _top, _side, _wrist, q, _qdot) -> np.ndarray:
            self.steps += 1
            if self.steps > 1:  # The first call warms the real path before activation.
                time.sleep(0.3)
                disconnect_during_inference.append(arm.closed)
            self.raw_target = q
            return q

    def camera_factory(_config) -> FakeCamera:
        camera = FakeCamera()
        cameras.append(camera)
        return camera

    config = {
        "calibration_verified": True,
        "joint_calibration": measured_mapping(),
        "arm": {},
        "cameras": {name: {"width": 16, "height": 9} for name in CAMERA_NAMES},
        "timing": {"max_joint_age_s": 0.1, "max_servo_gap_s": 0.1},
    }
    with pytest.raises(HardwareFault, match="Inference exceeded"):
        run_live(StallingController(), config, execute=True, arm_factory=lambda _: arm, camera_factory=camera_factory)
    assert disconnect_during_inference == [True]
    assert arm.activations == 1 and arm.closed and all(camera.closed for camera in cameras)
    assert len(arm.commands) == 1  # Only the measured-position activation, no actor target.
