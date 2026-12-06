"""One-run local handoff from the 500-update H100 distillation to mjlab PPO."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


OUTPUT = Path(__file__).resolve().parent
VOLUME = "duplo-artifacts"
REMOTE = "duplo_inspection/twocam/vision_student_h100b"
MODAL = ["/home/linuxbrew/.linuxbrew/bin/uvx", "--offline", "modal", "volume"]
FINAL_ITERATION = 499
CHECKPOINT = f"model_{FINAL_ITERATION}.pt"
EVALUATION = f"eval/eval_{FINAL_ITERATION:05d}.json"


def status(state, **details):
    data = {"state": state, "volume": VOLUME, "source": REMOTE, "checkpoint": CHECKPOINT, **details}
    tmp = OUTPUT / ".queue-status.tmp"
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(OUTPUT / "status.json")
    print(state, details, flush=True)


def fetch_final():
    listing = subprocess.check_output([*MODAL, "ls", VOLUME, f"{REMOTE}/eval"], text=True, timeout=90)
    if f"{REMOTE}/{EVALUATION}" not in listing.splitlines():
        return None

    import torch

    with tempfile.TemporaryDirectory(dir=OUTPUT, prefix=".download-") as tmp:
        staging = Path(tmp)
        for name in (EVALUATION, CHECKPOINT):
            dest = staging / name
            dest.parent.mkdir(exist_ok=True)
            subprocess.run([*MODAL, "get", VOLUME, f"{REMOTE}/{name}", dest], check=True, timeout=240)
        evaluation = json.loads((staging / EVALUATION).read_text())["student"]
        if evaluation["cases"] != 512 or len(evaluation["per_case"]) != 512:
            raise ValueError("Final H100 evaluation does not contain all 512 cases")
        weights = torch.load(staging / CHECKPOINT, weights_only=True, map_location="cpu")
        if weights["iter"] != FINAL_ITERATION or not weights["student_state_dict"] or "teacher_state_dict" not in weights:
            raise ValueError("Final H100 checkpoint is incomplete or has the wrong iteration")
        inputs = OUTPUT / "distillation"
        (inputs / "eval").mkdir(parents=True, exist_ok=True)
        for name in (EVALUATION, CHECKPOINT):
            (staging / name).replace(inputs / name)
    return inputs / CHECKPOINT


def main():
    status("waiting_for_distillation")
    deadline = time.monotonic() + 24 * 3600
    while time.monotonic() < deadline:
        try:
            final = fetch_final()
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            print(f"Retrying Modal artifact read: {error}", flush=True)
        else:
            if final is not None:
                status("starting_ppo", student=str(final))
                os.execv(sys.executable, [sys.executable, "examples/duplo_inspection/twocam_ppo.py", "train",
                                          "--student-checkpoint", str(final), "--output", str(OUTPUT)])
        time.sleep(180)
    raise TimeoutError("No final checkpoint and evaluation by the H100 job's 24-hour time limit")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        status("failed", error=str(exc))
        raise
