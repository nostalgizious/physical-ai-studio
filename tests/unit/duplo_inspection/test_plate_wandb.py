# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Keep the six-brick experiment in its designated private workspace."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from examples.duplo_inspection.plate_wandb import ENTITY, PROJECT, track


@pytest.mark.parametrize("access", ["PRIVATE", "PUBLIC"])
def test_private_destination_is_checked_before_upload(monkeypatch, tmp_path, access):
    sdk = MagicMock()
    sdk.Error = RuntimeError
    sdk.Api.return_value._service_api.execute_graphql.return_value = {"project": {"entityName": ENTITY, "access": access}}
    sdk.init.return_value = SimpleNamespace(id="test", url="https://example.com/test", dir=str(tmp_path / "run"),
                                            finish=MagicMock(), log=MagicMock())
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    monkeypatch.setenv("WANDB_ENTITY", "unrelated-workspace")
    monkeypatch.setenv("WANDB_PROJECT", "unrelated-project")
    if access == "PRIVATE":
        with track(tmp_path, "test", {}, stage="fit", mode="online") as handle:
            handle.log({"loss": 0.5}, step=1)
        assert sdk.init.call_args.kwargs["entity"] == "fsandco"
        assert sdk.init.call_args.kwargs["project"] == PROJECT
        assert json.loads((tmp_path / "fit_wandb.json").read_text())["entity"] == "fsandco"
    else:
        with pytest.raises(RuntimeError, match="private"):
            with track(tmp_path, "test", {}, stage="fit", mode="online"):
                pytest.fail("Logging started in a nonprivate project")
        sdk.init.assert_not_called()
