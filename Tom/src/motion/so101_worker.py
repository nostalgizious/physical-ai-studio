"""Arm-only LeRobot worker. The capture GUI owns all camera streams."""

import argparse
import json
import os
from pathlib import Path
import sys
from threading import Event, Thread
from time import monotonic


def arm(role, port, path):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    settings = dict(port=port, id=path.stem, calibration_dir=path.parent, use_degrees=False)
    if role == "leader":
        return SO101Leader(SO101LeaderConfig(**settings))
    return SO101Follower(SO101FollowerConfig(**settings, cameras={}, max_relative_target=4.0))


def emit(kind, **data):
    print(json.dumps(dict(event=kind, **data), allow_nan=False), flush=True)


def follow(leader, follower, stop, report):
    """Validate both buses before configuration or the first motion command."""
    configured = set()
    try:
        for role, device in (("leader", leader), ("follower", follower)):
            if stop.is_set():
                return
            report("status", message=f"Checking {role} on {device.bus.port}…")
            device.bus.connect()
            if not device.is_calibrated:
                raise ValueError(f"{role.capitalize()} motor calibration differs from the selected file. Check the port and calibration.")
        report("status", message="Comparing the starting poses…")
        target = leader.get_action()
        measured = follower.get_observation()
        misaligned = [joint.removesuffix(".pos").replace("_", " ") for joint in target
                      if abs(target[joint] - measured[joint]) > 20]
        if misaligned:
            joints = ", ".join(misaligned)
            raise ValueError(f"Match the leader's {joints} to the follower's starting pose, then click Start teleop again.")
        if stop.is_set():
            return
        report("status", message="Preparing the arms for teleop…")
        configured.add(leader)
        leader.configure()
        if stop.is_set():
            return
        configured.add(follower)
        # Seed position mode with the actual joint positions before enabling torque.
        follower.bus.sync_write("Goal_Position", follower.bus.sync_read("Present_Position", normalize=False),
                                normalize=False)
        follower.configure()
        while not stop.is_set():
            tick = monotonic()
            target = leader.get_action()
            measured = follower.get_observation()
            observed = monotonic()
            if stop.is_set():
                break
            command = follower.send_action(target)
            report("sample", measured_at=observed, leader=target, follower=measured, command=command)
            stop.wait(max(0, 1 / 30 - (monotonic() - tick)))
    finally:
        # Attempt both disconnects even when one adapter was unplugged.
        errors = []
        for device in (follower, leader):
            if device.bus.is_connected:
                try:
                    device.bus.disconnect(disable_torque=device in configured)
                except Exception as exc:
                    errors.append(str(exc))
        if errors:
            raise RuntimeError("Arm disconnect error: " + ", ".join(errors))


def watch_stop_pipe(stop: Event) -> None:
    """Stop on a signal or EOF from the capture GUI."""
    try:
        if os.name == "nt":
            import _winapi
            import msvcrt

            # A pending synchronous read on stdin can hang native DLL initialization on Windows.
            handle = msvcrt.get_osfhandle(sys.stdin.fileno())
            while not stop.is_set():
                available, _ = _winapi.PeekNamedPipe(handle, 0)
                if available:
                    break
                stop.wait(0.02)
        else:
            os.read(sys.stdin.fileno(), 1)
    except OSError:
        pass  # Closing the GUI pipe reports EOF as a broken pipe on Windows.
    finally:
        stop.set()


def run(args):
    if args.leader_port.casefold() == args.follower_port.casefold():
        raise ValueError("Choose different COM ports for the two arms")
    if args.leader_file.resolve() == args.follower_file.resolve():
        raise ValueError("Each arm needs its own calibration")
    for path in (args.leader_file, args.follower_file):
        if not path.is_file():
            raise FileNotFoundError(f"Missing calibration: {path}")
    stop = Event()
    Thread(target=watch_stop_pipe, args=(stop,), daemon=True).start()
    try:
        emit("status", message="Loading LeRobot…")
        leader = arm("leader", args.leader_port, args.leader_file)
        follower = arm("follower", args.follower_port, args.follower_file)
        follow(leader, follower, stop, emit)
    finally:
        stop.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    teleop = modes.add_parser("follow")
    for role in ("leader", "follower"):
        teleop.add_argument(f"--{role}-port", required=True)
        teleop.add_argument(f"--{role}-file", type=Path, required=True)
    calibrate = modes.add_parser("calibrate-follower")
    calibrate.add_argument("port")
    calibrate.add_argument("file", type=Path)
    args = parser.parse_args()
    if args.mode == "follow":
        try:
            run(args)
        except Exception as exc:
            emit("error", message=str(exc))
            return 1
        return 0

    try:
        if args.file.exists():
            raise FileExistsError("Choose a new filename to preserve the existing calibration.")
        device = arm("follower", args.port, args.file)
        try:
            device.bus.connect()
            device.calibrate()
        finally:
            if device.bus.is_connected:
                device.bus.disconnect()
        print(f"Saved follower calibration to {args.file}", flush=True)
    except Exception as exc:
        print(exc, flush=True)
        input("Press Enter to close.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

