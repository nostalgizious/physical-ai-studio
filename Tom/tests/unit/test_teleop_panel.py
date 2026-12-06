"""Exercise Start teleop with setup open, without sending motor commands."""

import tempfile
import tkinter as tk
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

from motion import teleop_panel


class TeleopSetupTest(unittest.TestCase):
    def setUp(self) -> None:
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        stack = ExitStack()
        self.addCleanup(stack.close)
        temp = stack.enter_context(tempfile.TemporaryDirectory())
        self.saved = {}
        for role, port in (("leader", "COM10"), ("follower", "COM11")):
            path = Path(temp) / f"{role}.json"
            path.write_text("{}")
            self.saved.update({f"{role}_file": str(path), f"{role}_port": port})
        stack.enter_context(patch.object(teleop_panel, "arm_ports", return_value=["COM10", "COM11", "COM12"]))
        stack.enter_context(patch.object(teleop_panel, "RUNTIME", Path(self.saved["leader_file"])))
        stack.enter_context(patch.object(teleop_panel.subprocess, "CREATE_NO_WINDOW", 0, create=True))
        self.launch = stack.enter_context(patch.object(teleop_panel.subprocess, "Popen"))
        stack.enter_context(patch.object(teleop_panel, "Thread"))
        self.remember = Mock()
        self.panel = teleop_panel.TeleopPanel(self.root, self.saved, self.remember)
        self.panel.setup_btn.invoke()

    def test_unchanged_setup_starts_with_the_saved_files(self) -> None:
        self.panel.start_btn.invoke()
        self.launch.assert_called_once()
        self.assertEqual(
            self.launch.call_args.args[0][4:],
            [
                "--leader-port",
                "COM10",
                "--leader-file",
                self.saved["leader_file"],
                "--follower-port",
                "COM11",
                "--follower-file",
                self.saved["follower_file"],
            ],
        )
        self.remember.assert_not_called()
        self.assertIsNone(self.panel.dialog)

    def test_invalid_edit_can_be_corrected_and_started_from_setup(self) -> None:
        self.panel.setup_fields["follower_port"].set("COM10")
        self.panel.start_btn.invoke()
        self.launch.assert_not_called()
        self.remember.assert_not_called()
        self.assertIn("two connected USB ports", self.panel.setup_hint.get())
        self.panel.setup_fields["follower_port"].set("COM12")
        self.panel.start_btn.invoke()
        self.remember.assert_called_once()
        self.launch.assert_called_once()
        self.assertEqual(self.panel.settings["follower_port"], "COM12")
