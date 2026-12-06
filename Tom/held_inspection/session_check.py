"""Repeat end-to-end training with the entire red capture session held out."""

import json
import os
import subprocess
import sys

from .dataset import PRIMARY


def main() -> None:
    """Retain non-red development groups and evaluate all poses of the other session."""
    folder = PRIMARY / "session_transfer"
    folder.mkdir(exist_ok=True)
    if (folder / "operating_point.json").exists():
        raise FileExistsError("The session experiment is already frozen.")
    rows = json.loads((PRIMARY / "manifest.json").read_text())
    red_sessions = {r["session"] for r in rows if r["color"] == "Red" and r["condition"] == "Healthy"}
    assert len(red_sessions) == 1
    subset = []
    for row in rows:
        if row["session"] in red_sessions:
            subset.append(dict(row, split="test"))
        elif row["split"] != "test":
            subset.append(row)
    assert all(r["color"] == "Red" for r in subset if r["split"] == "test")
    (folder / "manifest.json").write_text(json.dumps(subset, indent=2))
    candidates = json.loads((PRIMARY / "candidates.json").read_text())
    ids = {r["number"] for r in subset if r["split"] != "test"}
    (folder / "candidates.json").write_text(
        json.dumps({k: v for k, v in candidates.items() if int(k.split("_")[0]) in ids})
    )
    env = dict(os.environ, DUPLO_INSPECTION_OUTPUT=str(folder))
    for module, args in (("train_detector", []), ("experiment", ["fit"]), ("experiment", ["test"])):
        cmd = [sys.executable, "-u", "-m", f"Tom.held_inspection.{module}", *args]
        log = folder / f"{args[0] if args else 'detector'}.log"
        with log.open("w", encoding="utf-8") as file:
            subprocess.run(cmd, env=env, stdout=file, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
