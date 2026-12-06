"""Pick each camera's appearance model using its own visible-defect validation labels."""

import json

from .dataset import PRIMARY, ROLES
from .experiment import evaluate, metrics, rank


def main() -> None:
    """Deploy the best validated camera models with the either-view alarm policy."""
    folders = ("four_color_luminance", ".")
    poses = {name: json.loads((PRIMARY / name / "validation.json").read_text())["poses"] for name in folders}
    compared = {}
    selected = {}
    for camera in ROLES:
        compared[camera] = {}
        for name, rows in poses.items():
            usable = [
                r
                for r in rows
                if camera in r["scores"] and r["labels"][camera] in ("visible_defect", "no_visible_defect")
            ]
            compared[camera][name] = metrics(
                [r["labels"][camera] == "visible_defect" for r in usable], [r["scores"][camera] for r in usable], 0.0
            )
        selected[camera] = max(folders, key=lambda name: rank(compared[camera][name]))
    indexed = {name: {r["number"]: r for r in rows} for name, rows in poses.items()}
    paired = []
    for row in poses[folders[0]]:
        scores = {}
        for camera in ROLES:
            candidate = indexed[selected[camera]][row["number"]]["scores"]
            if camera in candidate:
                scores[camera] = candidate[camera]
        paired.append(dict(row, scores=scores))
    result = {
        "model_folder": selected["wrist"],
        "camera_model_folders": selected,
        "fusion": {"mode": "either_view"},
        "view_validation": compared,
        "paired_validation": evaluate(paired),
    }
    dest = PRIMARY / "deployment.json"
    if dest.is_file():
        previous = json.loads(dest.read_text())
        if previous.get("camera_model_folders") == selected and previous.get("surface_folder"):
            result["surface_folder"] = previous["surface_folder"]
            result["surface_validation"] = previous["surface_validation"]
    pending = dest.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2))
    pending.replace(dest)
    print(selected, result["paired_validation"])


if __name__ == "__main__":
    main()
