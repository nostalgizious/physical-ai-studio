"""Windows controls for the arm-only LeRobot worker and calibration wizard."""

from collections import deque
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Thread
import tkinter as tk
from tkinter import filedialog, ttk


TOM = Path(__file__).resolve().parents[2]
WORKER = Path(__file__).with_name("so101_worker.py")
RUNTIME = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "DuploCapture" / "lerobot" / "Scripts" / "python.exe"


def arm_ports():
    import winreg

    ports = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM") as key:
            for i in range(winreg.QueryInfoKey(key)[1]):
                driver, port, _ = winreg.EnumValue(key, i)
                if "bthmodem" not in driver.lower():
                    ports.append(port)
    except FileNotFoundError:
        pass
    return sorted(ports)


class TeleopPanel(ttk.Frame):
    def __init__(self, parent, saved, remember, *, active_status="Teleop active · Space captures a pose · Esc stops the arms"):
        super().__init__(parent)
        self.remember = remember
        self.active_status = active_status
        self.settings = dict(leader_port="", follower_port="",
                             leader_file=str(TOM / "my_awesome_leader_arm.json"),
                             follower_file=str(TOM / "my_awesome_follower_arm.json"))
        self.settings.update({k: v for k, v in saved.items() if k in self.settings and isinstance(v, str)})
        self.proc = self.wizard = self.dialog = None
        self.setup_fields: dict[str, tk.StringVar] = {}
        self.events = Queue()
        self.samples = deque(maxlen=45)
        self.stopping = False
        self.status = tk.StringVar()
        self.show_readiness()
        ttk.Label(self, text="SO-101", font=("Segoe UI", 11, "bold")).pack(side="left", padx=(0, 10))
        self.setup_btn = ttk.Button(self, text="Arm setup…", command=self.setup)
        self.setup_btn.pack(side="left")
        self.start_btn = ttk.Button(self, text="Start teleop", command=self.start)
        self.start_btn.pack(side="left", padx=5)
        self.stop_btn = ttk.Button(self, text="Stop teleop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left")
        ttk.Label(self, textvariable=self.status, wraplength=560).pack(side="left", padx=10)
        self.after(80, self.poll)

    def setup(self):
        if self.proc or self.wizard:
            return
        if self.dialog and self.dialog.winfo_exists():
            self.dialog.lift()
            return
        dlg = self.dialog = tk.Toplevel(self)
        dlg.title("SO-101 arm setup")
        dlg.transient(self.winfo_toplevel())
        panel = ttk.Frame(dlg, padding=16)
        panel.pack(fill="both", expand=True)
        fields = self.setup_fields = {k: tk.StringVar(value=v) for k, v in self.settings.items()}
        boxes = []
        hint = self.setup_hint = tk.StringVar()
        def refresh():
            ports = arm_ports()
            for box in boxes:
                box.configure(values=ports)
            hint.set("Available: " + ", ".join(ports) if ports else "No USB arm COM ports. Connect the controllers and click Refresh.")
        def apply():
            self.accept_setup(self.draft_settings())
            self.show_readiness()
        def browse(key):
            name = filedialog.askopenfilename(parent=dlg, title="Select " + key.replace("_", " "),
                                              filetypes=[("LeRobot calibration", "*.json")])
            if name:
                fields[key].set(name)
        ttk.Label(panel, text="Connect the leader first to identify its COM port. Then connect the follower.").grid(
            row=0, column=0, columnspan=4, sticky="w", pady=(0,8))
        for row, role in enumerate(("leader", "follower"), start=1):
            ttk.Label(panel, text=role.capitalize()).grid(row=row, column=0, sticky="w", padx=(0,6))
            box = ttk.Combobox(panel, state="readonly", width=9, textvariable=fields[role+"_port"])
            box.grid(row=row, column=1, padx=4, pady=4)
            boxes.append(box)
            ttk.Entry(panel, width=48, textvariable=fields[role+"_file"]).grid(row=row, column=2)
            ttk.Button(panel, text="Browse…", command=lambda k=role+"_file":browse(k)).grid(row=row, column=3, padx=4)
        ttk.Label(panel, textvariable=hint, wraplength=550).grid(row=3,column=0,columnspan=3,sticky="w", pady=8)
        ttk.Button(panel, text="Refresh ports", command=refresh).grid(row=3, column=3)
        def calibrate():
            port = fields["follower_port"].get()
            if not RUNTIME.is_file() or not port or port not in arm_ports() or port==fields["leader_port"].get():
                hint.set("Select the connected follower port separately from the leader and check the LeRobot installation.")
                return
            name = filedialog.asksaveasfilename(parent=dlg, title="New follower calibration",
                                                initialdir=TOM, initialfile="my_awesome_follower_arm.json",
                                                defaultextension=".json", filetypes=[("Calibration", "*.json")])
            if not name:
                return
            if Path(name).exists():
                hint.set("Choose a new filename, or use Browse to select the existing calibration.")
                return
            try:
                self.wizard = subprocess.Popen([str(RUNTIME), "-u", str(WORKER), "calibrate-follower", port, name],
                                               creationflags=subprocess.CREATE_NEW_CONSOLE)
            except OSError as exc:
                hint.set(str(exc))
                return
            fields["follower_file"].set(name)
            apply()
            self.status.set("Follow the prompts in the follower calibration window.")
            self._buttons()
        ttk.Button(panel, text="Calibrate follower…", command=calibrate).grid(row=4, column=1, columnspan=2, sticky="w")
        ttk.Button(panel, text="Save setup", command=apply).grid(row=4, column=3, sticky="e")
        refresh()

    def _buttons(self):
        idle = not self.proc and not self.wizard
        for button in (self.start_btn, self.setup_btn):
            button.configure(state="normal" if idle else "disabled")
        self.stop_btn.configure(state="normal" if self.proc and not self.stopping else "disabled")

    def draft_settings(self) -> dict[str, str]:
        return {key: field.get().strip() for key, field in self.setup_fields.items()}

    def accept_setup(self, settings: dict[str, str]) -> None:
        if self.settings != settings:
            self.settings.update(settings)
            self.remember()
        self.dialog.destroy()
        self.dialog = None
        self.setup_fields.clear()

    def setup_problems(self, settings: dict[str, str] | None = None):
        s = self.settings if settings is None else settings
        ports = arm_ports()
        problems = []
        if not RUNTIME.is_file():
            problems.append("LeRobot runtime missing (see CAPTURE.md)")
        if not ports:
            problems.append("connect both arm USB controllers")
        elif not all(s[r+"_port"] in ports for r in ("leader","follower")) or s["leader_port"] == s["follower_port"]:
            problems.append("select two connected USB ports")
        for role in ("leader","follower"):
            if not Path(s[role+"_file"]).is_file():
                problems.append(f"select the {role} calibration")
        if Path(s["leader_file"]).resolve() == Path(s["follower_file"]).resolve():
            problems.append("select a separate file for each arm")
        return problems

    def show_readiness(self):
        problems = self.setup_problems()
        self.status.set("Arm setup: " + ", ".join(problems) if problems else
                        "Ports and calibration files found. Align the arms, then start teleop.")

    def start(self):
        if self.proc or self.wizard:
            return
        editing = self.dialog is not None and self.dialog.winfo_exists()
        s = self.draft_settings() if editing else self.settings
        problems = self.setup_problems(s)
        if problems:
            message = "Arm setup: " + ", ".join(problems)
            self.status.set(message)
            self.setup()
            self.setup_hint.set(message)
            return
        if editing:
            self.accept_setup(s)
        cmd = [str(RUNTIME), "-u", str(WORKER), "follow"]
        for role in ("leader","follower"):
            cmd.extend([f"--{role}-port", s[role+"_port"], f"--{role}-file", s[role+"_file"]])
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace",
                                    env={**os.environ, "PYTHONIOENCODING":"utf-8"},
                                    creationflags=subprocess.CREATE_NO_WINDOW)
        except OSError as exc:
            self.status.set(str(exc))
            return
        self.proc = proc
        self.stopping = False
        self.samples.clear()
        self.status.set("Starting the teleop worker…")
        self._buttons()
        Thread(target=self._read, args=(proc,), daemon=True).start()

    def _read(self, proc):
        last_line = ""
        with proc.stdout:
            for line in proc.stdout:
                try:
                    msg = json.loads(line)
                except ValueError:
                    last_line = line.strip() or last_line
                    continue
                if isinstance(msg, dict) and "event" in msg:
                    self.events.put(msg)
                    if msg["event"] == "error":
                        last_line = msg["message"]
        self.events.put(dict(event="exit", code=proc.wait(), message=last_line))

    def stop(self):
        if self.proc and not self.stopping:
            self.stopping = True
            self.samples.clear()
            self.status.set("Stopping arm control…")
            self.proc.stdin.close()
            self._buttons()

    def poll(self):
        if self.wizard and self.wizard.poll() is not None:
            success = self.wizard.returncode == 0 and Path(self.settings["follower_file"]).is_file()
            self.status.set("Follower calibration saved." if success else "Follower calibration did not complete.")
            self.wizard = None
            self._buttons()
        while True:
            try:
                msg = self.events.get_nowait()
            except Empty:
                break
            if msg["event"] == "sample" and not self.stopping:
                if not self.samples:
                    self.status.set(self.active_status)
                self.samples.append(msg)
            elif msg["event"] == "status" and not self.stopping:
                self.status.set(msg["message"])
            elif msg["event"] == "error":
                self.status.set("Teleop stopped: " + msg["message"])
            elif msg["event"] == "exit":
                self.proc.stdin.close()
                self.proc = None
                self.samples.clear()
                self.status.set("Arm control stopped." if msg["code"]==0 else
                                "Teleop stopped: " + (msg["message"] or "Worker exited unexpectedly."))
                self._buttons()
        self.after(60, self.poll)

    def sample_for(self, camera_time):
        if not self.samples or self.stopping or self.proc is None or self.proc.poll() is not None:
            return None
        sample = min(self.samples, key=lambda m:abs(m["measured_at"] - camera_time))
        offset = sample["measured_at"] - camera_time
        if abs(offset) > 0.25:
            return None
        return dict(leader_positions=sample["leader"], follower_positions=sample["follower"],
                    follower_command=sample["command"], sample_offset_ms=round(offset*1000,2),
                    units="normalized: body -100..100, gripper 0..100",
                    leader_port=self.settings["leader_port"], follower_port=self.settings["follower_port"])

