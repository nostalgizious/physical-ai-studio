# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Log six-brick training metrics locally and to the configured W&B account."""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ENTITY = "fsandco"
PROJECT = "so101-duplo-inspection"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


class RunMetrics:
    def __init__(self, handle, run) -> None:
        self.handle = handle
        self.run = run

    def log(self, metrics: dict, step: int | None = None, *, media: dict[str, Path] | None = None) -> None:
        values = _jsonable(metrics)
        local = {"step": step, **values}
        if media:
            local["media"] = _jsonable(media)
        self.handle.write(json.dumps(local, allow_nan=False) + "\n")
        self.handle.flush()
        if self.run is not None:
            if media:
                import wandb

                for name, path in media.items():
                    if path.suffix == ".csv":
                        with path.open(newline="") as handle:
                            reader = csv.reader(handle)
                            columns = next(reader)
                            rows = [[_table_value(cell) for cell in row] for row in reader]
                        values[name.removesuffix("_csv")] = wandb.Table(columns=columns, data=rows)
                    else:
                        values[name] = wandb.Image(str(path))
            self.run.log(values, step=step)


def _table_value(text: str) -> str | float:
    try:
        return float(text)
    except ValueError:
        return text


@contextmanager
def track(output: Path, name: str, config: dict, *, stage: str, mode: str = "auto") -> Iterator[RunMetrics]:
    """Use online W&B when available, retaining a syncable offline run when auto login fails."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    requested = os.getenv("WANDB_MODE", "auto") if mode == "auto" else mode
    if requested not in {"auto", "online", "offline", "disabled"}:
        raise ValueError(f"Unknown W&B logging mode {requested!r}")
    active_mode = "online" if requested == "auto" else requested
    project = PROJECT
    group = os.getenv("WANDB_RUN_GROUP", "six-brick-plate")
    run = None
    previous = output / f"{stage}_wandb.json"
    resume_id = os.getenv("WANDB_RUN_ID")
    resume_same = bool(resume_id and previous.exists() and json.loads(previous.read_text()).get("run_id") == resume_id)
    if active_mode != "disabled":
        import wandb

        kwargs = dict(
            project=project,
            entity=ENTITY,
            group=group,
            job_type=stage,
            name=name,
            config=_jsonable(config),
            dir=str(output.resolve()),
            save_code=False,
            settings=wandb.Settings(disable_git=True, disable_code=True, console="off", silent=True, init_timeout=35),
        )
        try:
            if active_mode == "online":
                query = "query($e:String!,$p:String!){project(entityName:$e,name:$p){access entityName}}"
                remote = wandb.Api(timeout=12)._service_api.execute_graphql(query, {"e": ENTITY, "p": project})
                if remote.get("project") != {"access": "PRIVATE", "entityName": ENTITY}:
                    raise RuntimeError(f"Online logging requires a private {ENTITY}/{project} project")
            run = wandb.init(mode=active_mode, **kwargs)
        except wandb.Error as exc:
            if requested != "auto" or active_mode != "online":
                raise
            print(
                f"W&B online initialization failed ({type(exc).__name__}). Recording a syncable offline run.",
                file=sys.stderr,
            )
            active_mode = "offline"
            run = wandb.init(mode=active_mode, **kwargs)
    info = {
        "mode": active_mode,
        "entity": ENTITY,
        "project": project,
        "group": group,
        "stage": stage,
        "name": name,
        "run_id": run.id if run else None,
        "url": run.url if run and active_mode == "online" else None,
        "run_directory": str(Path(run.dir).parent) if run else None,
        "status": "running",
    }
    metadata = output / f"{stage}_wandb.json"

    def write_metadata() -> None:
        temporary = metadata.with_suffix(".tmp")
        temporary.write_text(json.dumps(info, indent=2) + "\n")
        temporary.replace(metadata)

    write_metadata()
    if info["url"]:
        print(f"W&B {stage} {info['url']}", flush=True)
    try:
        with (output / f"{stage}_metrics.jsonl").open("a" if resume_same else "w", encoding="utf-8") as handle:
            yield RunMetrics(handle, run)
    except BaseException:
        info["status"] = "failed"
        raise
    else:
        info["status"] = "finished"
    finally:
        try:
            if run:
                run.finish(exit_code=int(info["status"] != "finished"))
        finally:
            write_metadata()
