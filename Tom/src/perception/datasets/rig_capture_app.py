"""Capture one labeled teleoperation pose from the wrist, side and top cameras."""

from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from threading import Event
from time import monotonic
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2 as cv
from PIL import Image, ImageTk

from motion.teleop_panel import TeleopPanel
from perception.cameras.rig_streams import RigStream, SIDE_SERIAL, TOP_SERIAL, WRIST
from perception.datasets.rig_dataset import (
    BARE_PLATES, COLORS, CONDITIONS, DEFAULT_ROOT, GOALS, PLATE_BRICK, ROLES, check_frames, collection_state, goal_key,
    save_pose,
)
from perception.datasets.shot_list import BLOCKS, PLAN, next_shot
from perception.datasets.timelapse import record_window


PAPER, INK, MUTED = "#f5f4ee", "#1c352f", "#486059"
GREEN, LIGHT, DARK = "#27664c", "#dbe9dc", "#182922"
PREFS = Path.home() / ".duplo-capture.json"


def prefs():
    try:
        settings = json.loads(PREFS.read_text(encoding="utf-8"))
        return settings if isinstance(settings, dict) else {}
    except (OSError, ValueError):
        return {}


class CaptureDesk:
    def __init__(self, root):
        self.root = root
        settings = prefs()
        self.folder = Path(settings.get("folder") or DEFAULT_ROOT)
        self.swapped = bool(settings.get("swapped", False))
        self.session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        self.counts, self.done = collection_state(self.folder)
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.record_job = None
        self.record_stop = Event()
        self.job = self.pending = None
        self.closing = self.space_down = False
        self.cameras = {serial: RigStream(serial) for serial in (WRIST, SIDE_SERIAL, TOP_SERIAL)}
        self.condition = tk.StringVar(value="Healthy")
        self.color = tk.StringVar(value="Red")
        self.guided = tk.BooleanVar(value=True)
        self.shot = self.job_shot = None
        self.status = tk.StringVar(value="Hold the requested pose, then press Space to save all three views.")
        self.previews, self.status_labels, self.last_frame = {}, {}, {}
        root.title("DUPLO capture desk")
        root.geometry("1190x730")
        root.minsize(880, 620)
        root.configure(bg=PAPER)
        self._layout(settings.get("teleop", {}))
        self._show_shot()
        self._bindings(root)
        root.bind_class("PoseCapture", "<KeyPress-space>", self._press)
        root.bind_class("PoseCapture", "<KeyRelease-space>", self._release)
        root.bind("<FocusIn>", self._focus_in, add=True)
        root.bind("<Escape>", lambda event: self.teleop.stop())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()

    def _bindings(self, widget):
        widget.bindtags(("PoseCapture", *widget.bindtags()))
        for child in widget.winfo_children():
            self._bindings(child)

    def _focus_in(self, event):
        if event.widget is self.root:
            self.space_down = False

    def _press(self, event):
        if not self.space_down:
            self.space_down = True
            self.capture()
        return "break"

    def _release(self, event):
        self.space_down = False
        return "break"

    def label(self, parent, text, size=10, bold=False, **kw):
        return tk.Label(parent, text=text, bg=kw.pop("bg", PAPER), fg=kw.pop("fg", INK),
                        font=("Segoe UI", size, "bold" if bold else "normal"), **kw)

    def _layout(self, arm_settings):
        body = tk.Frame(self.root, bg=PAPER, padx=20, pady=14)
        body.pack(fill="both", expand=True)
        header = tk.Frame(body, bg=PAPER)
        header.pack(fill="x")
        self.label(header, "DUPLO capture desk", 23, True).pack(side="left")
        ttk.Button(header, text="Swap side / top", command=self.swap).pack(side="right")
        self.record_button = ttk.Button(header, text="Record", command=self.toggle_recording)
        self.record_button.pack(side="right", padx=8)
        self.teleop = TeleopPanel(body, arm_settings, self._remember)
        self.teleop.pack(fill="x", pady=(0, 8))
        guide = tk.Frame(body, bg=INK, padx=12, pady=6)
        guide.pack(fill="x", pady=(0, 6))
        tools = tk.Frame(guide, bg=INK)
        tools.pack(fill="x")
        self.shot_title = self.label(tools, "", 12, True, bg=INK, fg="white")
        self.shot_title.pack(side="left")
        self.guide_check = ttk.Checkbutton(tools, text="Guided capture", variable=self.guided, command=self._show_shot)
        self.guide_check.pack(side="right", padx=8)
        self.shot_setup = self.label(guide, "", 10, bg=INK, fg="#d7e9bf", wraplength=815, justify="left", anchor="w")
        self.shot_setup.pack(fill="x")
        self.shot_pose = self.label(guide, "", 11, True, bg=INK, fg="white", wraplength=815, justify="left", anchor="w")
        self.shot_pose.pack(fill="x")
        self.shot_next = self.label(guide, "", 10, bg=INK, fg="#d7e9bf", anchor="w")
        self.shot_next.pack(fill="x")
        feeds = tk.Frame(body, bg=PAPER)
        feeds.pack(fill="both", expand=True)
        feeds.rowconfigure(1, weight=1)
        for col, role in enumerate(ROLES):
            feeds.columnconfigure(col, weight=1, uniform="camera")
            margin = (0, 8) if col < 2 else (0, 0)
            bar = tk.Frame(feeds, bg=INK)
            bar.grid(row=0, column=col, sticky="ew", padx=margin)
            self.label(bar, role.capitalize(), 13, True, bg=INK, fg="white").pack(side="left", padx=10, pady=6)
            self.label(bar, "RGB" if role=="wrist" else "RGB + depth", bg=INK, fg="#d7e9bf").pack(side="right", padx=9)
            view = tk.Canvas(feeds, bg=DARK, height=165, width=220, highlightthickness=0)
            view.grid(row=1, column=col, sticky="nsew", padx=margin)
            self.previews[role] = view
            label = self.label(feeds, "Connecting…", 9, fg=MUTED, anchor="w")
            label.grid(row=2, column=col, sticky="ew", padx=margin)
            self.status_labels[role] = label
        controls = tk.Frame(body, bg=PAPER)
        controls.pack(fill="x", pady=(14, 6))
        self.label(controls, "Color", 10, True).grid(row=0, column=0, sticky="w")
        self.label(controls, "Capture label", 10, True).grid(row=0, column=1, sticky="w")
        self.color_box = ttk.Combobox(controls, textvariable=self.color, values=COLORS, width=10, state="readonly")
        self.color_box.grid(row=1, column=0, sticky="w", padx=(0, 12))
        self.condition_box = ttk.Combobox(controls, textvariable=self.condition, values=CONDITIONS, width=15, state="readonly")
        self.condition_box.grid(row=1, column=1, sticky="w")
        self.condition_box.bind("<<ComboboxSelected>>", self._condition_changed)
        controls.columnconfigure(2, weight=1)
        self.save_button = tk.Button(controls, text="Capture all   [Space]", command=self.capture,
                                     font=("Segoe UI", 12, "bold"), bg=GREEN, fg="white", relief="flat",
                                     activebackground=INK, activeforeground="white", padx=18, pady=8)
        self.save_button.grid(row=0, rowspan=2, column=3, sticky="e")
        ledger = tk.Frame(body, bg=LIGHT, padx=12, pady=7)
        ledger.pack(fill="x", pady=(10, 5))
        self.goal_label = self.label(ledger, "", 12, True, bg=LIGHT)
        self.goal_label.pack(anchor="w")
        self.bar = ttk.Progressbar(ledger, maximum=sum(GOALS.values()))
        self.bar.pack(fill="x", pady=3)
        self.breakdown = self.label(ledger, "", 10, bg=LIGHT, justify="left", anchor="w")
        self.breakdown.pack(anchor="w")
        self.label(body, "", 11, True, textvariable=self.status, wraplength=840, anchor="w").pack(anchor="w", pady=(3, 2))
        footer = tk.Frame(body, bg=PAPER)
        footer.pack(fill="x")
        ttk.Button(footer, text="Dataset folder…", command=self.choose_folder).pack(side="left")
        self.path_label = self.label(footer, "", 9, fg=MUTED, anchor="w")
        self.path_label.pack(side="left", padx=8, fill="x", expand=True)

    def toggle_recording(self) -> None:
        if self.closing:
            return
        if self.record_job is not None:
            self.record_stop.set()
            self.record_button.configure(text="Saving video…", state="disabled")
            return
        self.record_stop.clear()
        hwnd = int(self.root.frame(), 16)
        self.record_job = self.pool.submit(record_window, hwnd, self.folder / "timelapses", self.record_stop)
        self.record_button.configure(text="Stop recording")
        self.status.set("Recording the capture desk at 10× playback speed.")

    def _finish_recording(self) -> None:
        try:
            path = self.record_job.result()
            self.status.set(f"Time-lapse saved to {path}" if path else "Recording ended before a frame was available.")
        except Exception as exc:
            self.status.set(f"Time-lapse recording failed: {exc}")
        self.record_job = None
        self.record_button.configure(text="Record", state="normal")

    def _condition_changed(self, event=None):
        has_brick = self.condition.get() != BARE_PLATES
        self.color_box.configure(state="readonly" if has_brick and not self.guided.get() else "disabled")

    def _show_shot(self):
        self.shot = next_shot(self.done) if self.guided.get() else None
        s = self.shot
        self.condition_box.configure(state="disabled" if self.guided.get() else "readonly")
        if s:
            self.color.set(s.color)
            self.condition.set(s.condition)
            stage = [shot for shot in PLAN if shot.block == s.block]
            stage_number = BLOCKS.index(s.block) + 1
            pose_number = s.number - stage[0].number + 1
            self.shot_title.configure(text=f"Stage {stage_number}/{len(BLOCKS)}   ·   {s.block}   ·   Pose {pose_number} of {len(stage)}")
            self.shot_setup.configure(text=s.setup)
            self.shot_pose.configure(text=f"{s.pose} Hold still and press Space once.")
            upcoming = next((shot for shot in PLAN[stage[-1].number:] if shot.key not in self.done), None)
            next_label = f"Next group: {upcoming.block}" if upcoming else "This is your last unfinished group."
            self.shot_next.configure(text=f"Shot {s.number} of {len(PLAN)}   ·   {next_label}")
        else:
            self.shot_title.configure(text="Checklist complete" if self.guided.get() else "Free capture")
            self.shot_setup.configure(text="")
            self.shot_next.configure(text="")
            self.shot_pose.configure(text="All planned shots are saved." if self.guided.get()
                                     else "Choose the physical condition and color for this pose.")
            if not self.guided.get() and not self.color.get():
                self.color.set(COLORS[0])
        self.save_button.configure(state="disabled" if self.guided.get() and not s else "normal")
        self._condition_changed()
        self._counts()

    def _counts(self):
        total = sum(self.counts.values())
        counts = self.counts
        scope = "collection goals"
        if self.guided.get():
            counts = Counter(goal_key(s.color, s.condition) for s in PLAN if s.key in self.done)
            scope = "checklist shots"
        covered = sum(min(counts[k], goal) for k, goal in GOALS.items())
        self.goal_label.configure(text=f"{total} poses saved   ·   {total*3} RGB pictures   ·   {covered} / {sum(GOALS.values())} {scope}")
        self.bar.configure(value=covered)
        columns = [f"{c}: {counts[c,'Healthy']}/{GOALS[c,'Healthy']} healthy, "
                   f"{counts[c,'Defective']}/{GOALS[c,'Defective']} defective" for c in COLORS]
        self.breakdown.configure(text="     •     ".join(columns[:2]) + "\n" + "     •     ".join(columns[2:]) +
                                 f"\nEmpty gripper with bare plates: {counts['', BARE_PLATES]}/{GOALS['', BARE_PLATES]}     •     "
                                 f"Empty gripper with one brick on plate: {counts['', PLATE_BRICK]}/{GOALS['', PLATE_BRICK]}")
        self.path_label.configure(text=str(self.folder))

    def _remember(self):
        try:
            temp = PREFS.with_suffix(f".{os.getpid()}.tmp")
            temp.write_text(json.dumps(dict(folder=str(self.folder), swapped=self.swapped,
                                            teleop=self.teleop.settings)), encoding="utf-8")
            temp.replace(PREFS)
        except OSError as exc:
            self.status.set(f"Settings apply for this session. Could not remember them: {exc}")

    def choose_folder(self):
        if self.pending or self.job:
            return
        name = filedialog.askdirectory(initialdir=self.folder if self.folder.exists() else DEFAULT_ROOT.parent)
        if name:
            try:
                counts, done = collection_state(Path(name))
            except (OSError, ValueError, KeyError) as exc:
                messagebox.showerror("Cannot read dataset", str(exc), parent=self.root)
                return
            self.folder, self.counts = Path(name), counts
            self.done = done
            self.shot = None
            self._show_shot()
            self._remember()

    def swap(self):
        if self.pending or self.job:
            return
        self.swapped = not self.swapped
        self.last_frame.clear()
        self._remember()

    def sources(self):
        side, top = (TOP_SERIAL, SIDE_SERIAL) if self.swapped else (SIDE_SERIAL, TOP_SERIAL)
        return {"wrist": self.cameras[WRIST], "side": self.cameras[side], "top": self.cameras[top]}

    def capture(self):
        if self.pending or self.job or self.closing:
            return
        if self.guided.get() and not self.shot:
            return
        condition = self.condition.get()
        self.pending = (self.shot, condition, self.color.get(),
                        datetime.now(timezone.utc).isoformat(), monotonic())
        self.status.set("Capturing all cameras… hold still.")
        self.save_button.configure(state="disabled")
        self.guide_check.configure(state="disabled")

    def _request(self, frames):
        shot, condition, color, stamp, trigger = self.pending
        try:
            now = monotonic()
            check_frames(frames, now)
            if min(f.received for f in frames.values()) < trigger - 0.12:
                raise ValueError("Waiting for frames near the keypress")
        except ValueError as exc:
            if now - trigger < 1.0:
                return
            self.pending = None
            self.guide_check.configure(state="normal")
            self._show_shot()
            self.status.set(f"No capture saved. {exc}. Check previews and press Space again.")
            return
        self.pending = None
        self.job_key = goal_key(color, condition)
        self.job_shot = shot
        camera_time = sum(frame.received for frame in frames.values()) / len(frames)
        joints = self.teleop.sample_for(camera_time)
        self.job = self.pool.submit(save_pose, self.folder, frames, self.session, color, condition, stamp, trigger, joints, shot)
        self.status.set("Writing the capture…")

    def refresh(self):
        now = monotonic()
        frames = {}
        for role, stream in self.sources().items():
            frame, message = stream.latest()
            frames[role] = frame
            canvas = self.previews[role]
            fresh = frame is not None and now - frame.received < 0.8
            if not fresh:
                self.status_labels[role].configure(text=message if frame is None else "Waiting for fresh frames")
                if role in self.last_frame:
                    canvas.delete("all")
                    self.last_frame.pop(role)
                continue
            h, w = frame.color.shape[:2]
            self.status_labels[role].configure(text=f"{frame.device}   ·   {w} × {h}")
            cw, ch = max(1,canvas.winfo_width()), max(1,canvas.winfo_height())
            key = (frame.received, cw, ch)
            if key != self.last_frame.get(role):
                factor = min(cw/w, ch/h)
                small = cv.resize(frame.color, (max(1,round(w*factor)), max(1, round(h*factor))), interpolation=cv.INTER_AREA)
                canvas.photo = ImageTk.PhotoImage(Image.fromarray(cv.cvtColor(small, cv.COLOR_BGR2RGB)))
                canvas.delete("all")
                canvas.create_image(cw//2, ch//2, image=canvas.photo)
                self.last_frame[role] = key
        if self.pending:
            self._request(frames)
        if self.job and self.job.done():
            try:
                self.job.result()
                self.counts[self.job_key] += 1
                if self.job_shot:
                    self.done.add(self.job_shot.key)
                self.status.set("Saved all three views and both depth maps.")
            except Exception as exc:
                self.status.set(f"Save failed: {exc}")
            self.job = None
            self.guide_check.configure(state="normal")
            self._show_shot()
        if self.record_job is not None and self.record_job.done():
            self._finish_recording()
        self.root.after(65, self.refresh)

    def close(self):
        if self.teleop.wizard and self.teleop.wizard.poll() is None:
            self.status.set("Finish or cancel the follower calibration in its window before closing.")
            return
        self.closing = True
        self.pending = None
        self.record_stop.set()
        if self.teleop.proc:
            self.teleop.stop()
            self.root.after(100, self.close)
            return
        if self.record_job is not None and not self.record_job.done():
            self.root.after(65, self.close)
            return
        for stream in self.cameras.values():
            stream.stop.set()
        self.pool.shutdown(wait=True)
        for stream in self.cameras.values():
            stream.thread.join(timeout=4)
        self.root.destroy()


def main():
    root = tk.Tk()
    CaptureDesk(root)
    root.mainloop()


if __name__ == "__main__":
    main()

