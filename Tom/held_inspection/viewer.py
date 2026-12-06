"""Inspect a pair of RGB feeds or step through the held-out collection."""

import argparse
import json
import os
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from queue import Empty, Queue
from threading import Event
from time import monotonic
from tkinter import filedialog

import cv2 as cv

from Tom.duplo_auto.gui import AMBER, BG, GREEN, LINE, MUTED, RED, WHITE, button, label, photo
from Tom.src.perception.datasets.timelapse import record_window

from .dataset import OUT, ROLES, frame_path, records
from .process_run import RUNS, analyze, inspect_pair, new_folder
from .sources import MAX_SKEW, PairedVideos, live_pairs
from .temporal import VideoScore, decision


class Viewer:
    """Run inference off the Tk thread and display results from the selected source."""

    def __init__(self, root: tk.Tk, videos: list[str] | None = None, model_folder: Path | None = None) -> None:
        self.root = root
        root.title("Held DUPLO Inspector")
        root.configure(bg=BG)
        root.geometry(f"{min(1180, root.winfo_screenwidth() - 60)}x{min(800, root.winfo_screenheight() - 90)}")
        root.minsize(820, 580)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.gui_pool = ThreadPoolExecutor(max_workers=1)
        self.gui_stop = Event()
        self.gui_job = None
        self.gui_path = None
        self.queue = Queue()
        self.finished = Queue()
        self.stop = Event()
        self.pause = Event()
        self.generation = 0
        self.model = None
        self.model_folder = model_folder
        self.panels = {}
        self.photos = []
        self.rows = [r for r in records() if r["split"] == "test"]
        self.index = 0
        self.is_review = True
        self.last = None
        self.last_verdict = None
        self.job = None
        self.mode = "review"
        latest_report = max(RUNS.glob("**/report.html"), key=lambda p: p.stat().st_mtime, default=None)
        self.result_folder = latest_report.parent if latest_report else None
        self.arm_window = self.teleop = None
        self.closing = False
        self._layout()
        root.bind("<Left>", lambda _: self.step(-1) if self.is_review else None)
        root.bind("<Right>", lambda _: self.step(1) if self.is_review else None)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _: self.teleop.stop() if self.teleop else None)
        root.after(50, self.poll)
        root.after_idle(lambda: self.start("videos", videos) if videos else self.review(self.index))

    def _layout(self) -> None:
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=20, pady=(14, 8))
        label(header, "Held DUPLO inspector", 21, bold=True).pack(side="left")
        button(header, "Live cameras", lambda: self.start("live"), True).pack(side="right")
        button(header, "Open two videos", self.choose).pack(side="right", padx=6)
        example = Path.home() / "Downloads/data/20261205_180609"
        clips = (example / "Innomaker_Innomaker-U20CAM-1080p-S1_SN0001.mp4", example / "409522061795_color.mp4")
        if all(path.is_file() for path in clips):
            button(header, "Play example", lambda: self.start("videos", clips)).pack(side="right", padx=(0, 6))
        button(header, "Review photos", lambda: self.review(self.index)).pack(side="right")
        self.inputs = [widget for widget in header.winfo_children() if isinstance(widget, tk.Button)]
        tools = tk.Frame(self.root, bg=BG)
        tools.pack(fill="x", padx=20, pady=(0, 4))
        self.record_btn = button(tools, "Record live run", lambda: self.start("record"), True)
        self.record_btn.pack(side="left")
        self.analyze_btn = button(tools, "Analyze two videos", lambda: self.choose("analysis"))
        self.analyze_btn.pack(side="left", padx=6)
        self.report_btn = button(tools, "Open results", self.open_results)
        self.report_btn.pack(side="left")
        self.gui_btn = button(tools, "Record GUI", self.toggle_gui_recording)
        self.gui_btn.pack(side="left", padx=6)
        button(tools, "Arm controls", self.arm_controls).pack(side="right")
        self.run_status = label(tools, "", 10, color=MUTED)
        self.run_status.pack(side="left", padx=8)
        self.report_btn.config(state="normal" if self.result_folder else "disabled")
        self.gui_status = label(self.root, "", 10, color=MUTED)
        self.gui_status.bind("<Button-1>", lambda _: os.startfile(self.gui_path) if self.gui_path else None)
        bar = tk.Frame(self.root, bg=WHITE, padx=14, pady=8)
        bar.pack(fill="x", padx=20, pady=4)
        self.verdict = label(bar, "Loading inspection", 18, bold=True, bg=WHITE)
        self.verdict.pack(side="left")
        self.brick = label(bar, "", 12, bold=True, bg=WHITE)
        self.brick.pack(side="left", padx=(15, 0))
        self.score = label(bar, "", 12, bg=WHITE, color=MUTED)
        self.score.pack(side="right")
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=6)
        body.rowconfigure(0, weight=1)
        for i, role in enumerate(ROLES):
            body.columnconfigure(i, weight=1, uniform="camera")
            card = tk.Frame(body, bg=WHITE, padx=10, pady=8, highlightbackground=LINE, highlightthickness=1)
            card.grid(row=0, column=i, sticky="nsew", padx=(0, 5) if i == 0 else (5, 0))
            card.columnconfigure((0, 1), weight=1, uniform="patch")
            card.rowconfigure(1, weight=3)
            card.rowconfigure(3, weight=2)
            title = tk.Frame(card, bg=WHITE)
            title.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
            label(title, role.title() + " camera", 14, bold=True, bg=WHITE).pack(side="left")
            number = label(title, "", 10, color=MUTED, bg=WHITE)
            number.pack(side="right")
            scene = self.canvas(card, 1, 0, 2)
            label(card, "Inspected crop", 11, bold=True, bg=WHITE).grid(row=2, column=0, sticky="w", pady=(9, 4))
            label(card, "Anomaly heatmap", 11, bold=True, bg=WHITE).grid(row=2, column=1, sticky="w", pady=(9, 4))
            self.panels[role] = (number, scene, self.canvas(card, 3, 0), self.canvas(card, 3, 1))
        foot = tk.Frame(self.root, bg=BG)
        foot.pack(fill="x", padx=20, pady=(0, 12))
        self.source = label(foot, "", 10, color=MUTED)
        self.next_btn = button(foot, "Next  →", lambda: self.step(1))
        self.prev_btn = button(foot, "←  Previous", lambda: self.step(-1))
        self.defect_btn = button(foot, "Next defect", self.next_defect)
        self.halt_btn = button(foot, "Stop", self.stop_source)
        self.halt_btn.pack(side="right", padx=(5, 0))
        self.next_btn.pack(side="right")
        self.prev_btn.pack(side="right", padx=(0, 5))
        self.defect_btn.pack(side="right", padx=(0, 5))
        self.pause_btn = button(foot, "Pause video", self.toggle_pause)
        self.source.pack(side="left", fill="x", expand=True)

    @staticmethod
    def canvas(parent: tk.Frame, row: int, col: int, span: int = 1) -> tk.Canvas:
        panel = tk.Canvas(parent, bg="#18221f", highlightthickness=0, width=80, height=75)
        panel.grid(row=row, column=col, columnspan=span, sticky="nsew", padx=(0, 2))
        return panel

    def step(self, change: int) -> None:
        self.review((self.index + change) % len(self.rows))

    def next_defect(self) -> None:
        """Jump to the next pose with a reviewed defect in either camera."""
        for step in range(1, len(self.rows) + 1):
            i = (self.index + step) % len(self.rows)
            if "visible_defect" in self.rows[i]["labels"].values():
                self.review(i)
                return

    def review(self, index: int) -> None:
        self.index = index
        self.start("review", self.rows[index])

    def choose(self, mode: str = "videos") -> None:
        args = {"filetypes": [("Video recordings", "*.mp4 *.avi *.mov *.mkv *.m4v *.webm"), ("All files", "*.*")]}
        wrist = filedialog.askopenfilename(title="Select WRIST camera video", **args)
        if wrist:
            side = filedialog.askopenfilename(title="Select SIDE camera video", initialdir=Path(wrist).parent, **args)
            if side:
                self.start(mode, (wrist, side))

    def open_results(self) -> None:
        if self.result_folder:
            report = self.result_folder / "report.html"
            os.startfile(report if report.is_file() else self.result_folder)

    def toggle_gui_recording(self) -> None:
        """Record the displayed inspector independently of inference and raw camera capture."""
        if self.closing:
            return
        if self.gui_job is not None:
            self.gui_stop.set()
            self.gui_btn.config(text="Saving GUI…", state="disabled")
            return
        self.gui_path = None
        self.gui_stop.clear()
        self.gui_started = monotonic()
        self.gui_status.config(text="Recording inspector window…", fg=RED, cursor="")
        self.gui_status.pack(after=self.gui_btn.master, fill="x", padx=20)
        self.gui_btn.config(text="Stop GUI recording")
        self.gui_job = self.gui_pool.submit(
            record_window, int(self.root.frame(), 16), RUNS / "gui_recordings", self.gui_stop, realtime=True
        )

    def poll_gui_recording(self) -> None:
        if self.gui_job is None:
            return
        if not self.gui_job.done():
            seconds = int(monotonic() - self.gui_started)
            self.gui_status.config(text=f"Recording GUI   {seconds // 60}:{seconds % 60:02}")
            return
        try:
            self.gui_path = self.gui_job.result()
            if self.gui_path:
                self.gui_status.config(text=f"Open saved GUI video  ·  {self.gui_path.name}", fg=GREEN, cursor="hand2")
            else:
                self.gui_status.config(text="GUI recording ended before the window could be captured.", fg=AMBER)
        except Exception as exc:
            self.gui_status.config(text=f"GUI recording failed: {exc}", fg=RED)
        self.gui_job = None
        self.gui_btn.config(text="Record GUI", state="normal")

    def arm_controls(self) -> None:
        """Reuse the arm-only worker while the inspector owns the cameras."""
        if self.arm_window:
            self.arm_window.deiconify()
            self.arm_window.lift()
            return
        from motion.teleop_panel import TeleopPanel

        prefs = Path.home() / ".duplo-capture.json"

        def read_prefs() -> dict:
            return json.loads(prefs.read_text()) if prefs.exists() else {}

        def remember() -> None:
            settings = read_prefs()
            settings["teleop"] = self.teleop.settings
            temp = prefs.with_suffix(f".{os.getpid()}.tmp")
            temp.write_text(json.dumps(settings))
            temp.replace(prefs)

        panel = self.arm_window = tk.Toplevel(self.root)
        panel.title("SO-101 arm controls")
        self.teleop = TeleopPanel(
            panel, read_prefs().get("teleop", {}), remember, active_status="Teleop active · Esc stops the arms"
        )
        self.teleop.pack(padx=12, pady=14)
        panel.protocol("WM_DELETE_WINDOW", panel.withdraw)
        panel.bind("<Escape>", lambda _: self.teleop.stop())

    def stop_source(self) -> None:
        if self.mode in ("record", "analysis"):
            self.stop.set()
            self.halt_btn.config(state="disabled")
            self.run_status.config(text="Saving recording…" if self.mode == "record" else "Saving partial results…")
        else:
            self.start("stop")

    def toggle_pause(self) -> None:
        """Freeze the displayed video pair and its verdict until resumed."""
        if self.pause.is_set():
            self.pause.clear()
            self.pause_btn.config(text="Pause video")
        else:
            self.pause.set()
            self.pause_btn.config(text="Resume video")

    def start(self, mode: str, argument: dict | tuple | list | None = None) -> None:
        self.stop.set()
        self.stop = Event()
        self.pause = Event()
        self.generation += 1
        self.mode = mode
        busy = mode in ("analysis", "record")
        for btn in (*self.inputs, self.record_btn, self.analyze_btn):
            btn.config(state="disabled" if busy else "normal")
        self.halt_btn.config(
            text={"record": "Finish & analyze", "analysis": "Stop analysis"}.get(mode, "Stop"), state="normal"
        )
        self.run_status.config(
            text={"record": "Preparing cameras…", "analysis": "Full recording analysis"}.get(mode, "")
        )
        self.is_review = mode == "review"
        for btn in (self.next_btn, self.prev_btn, self.defect_btn):
            btn.config(state="normal" if self.is_review else "disabled")
            if self.is_review and not btn.winfo_manager():
                btn.pack(side="right", before=self.source, padx=(0, 4))
            elif not self.is_review:
                btn.pack_forget()
        if mode == "videos":
            self.pause_btn.config(text="Pause video")
            self.pause_btn.pack(side="right", before=self.source, padx=4)
        else:
            self.pause_btn.pack_forget()
        self.clear("Stopped" if mode == "stop" else "Loading…")
        if mode != "stop":
            self.job = self.pool.submit(self.run, self.generation, self.stop, self.pause, mode, argument)

    def run(self, generation: int, stop: Event, pause: Event, mode: str, argument: dict | tuple | list | None) -> None:
        history = VideoScore()

        def emit(message: str, result: tuple | None = None) -> None:
            if result is None:
                history.reset()
            if not stop.is_set():
                self.queue.put((generation, message, result, history.current))

        def inspect(frames: tuple | list, message: str, timestamp: float | None = None) -> None:
            result = inspect_pair(self.model, frames)
            if timestamp is not None:
                history.update(timestamp, *result[1:4])
            emit(message, result)

        folder = None
        detail = ""
        completed_mode = mode
        try:
            if stop.is_set():
                return
            if self.model is None:
                from .model import HeldInspector

                self.model = HeldInspector(self.model_folder)
            if stop.is_set():
                return
            if mode == "analysis":
                paths = argument[:2]
                folder = new_folder(Path(argument[2]) if len(argument) > 2 else RUNS, "analysis")
                spec = self.model_folder or OUT / "deployment.json"
                source = str(spec.resolve())
                if spec.is_file():
                    source += " / " + str(json.loads(spec.read_text()).get("surface_folder", ""))
                summary = analyze(paths, folder, self.model, stop, emit, source, history=history)
                detail = f"{summary['status'].title()} · {summary['samples']} samples · {len(summary['alerts'])} alert intervals"
            elif mode == "record":
                folder = new_folder()
                first = None
                with closing(live_pairs(stop, record_to=folder)) as pairs:
                    for frames, status in pairs:
                        if frames is None:
                            emit(status)
                        else:
                            if first is None:
                                first = monotonic()
                            elapsed = monotonic() - first
                            inspect(frames, f"Recording · {elapsed:.1f} s", elapsed)
                if not all((folder / f"{c}.mp4").exists() for c in ROLES):
                    completed_mode = "error"
                    detail = "Recording ended before both cameras supplied video."
            elif mode == "review":
                frames = [cv.imread(str(frame_path(argument, c))) for c in ROLES]
                review = " / ".join(argument["labels"][c].replace("_", " ") for c in ROLES)
                inspect(frames, f"Pose {argument['number']:03}   ·   Reviewed wrist / side: {review}")
            elif mode == "videos":
                with closing(PairedVideos(*argument)) as pair:
                    start = monotonic()
                    previous = None
                    while not stop.is_set():
                        if pause.is_set():
                            paused_at = monotonic()
                            while pause.is_set() and not stop.wait(0.03):
                                pass
                            start += monotonic() - paused_at
                            continue
                        elapsed = monotonic() - start
                        if elapsed > pair.duration:
                            emit("Playback complete")
                            return
                        frames, skew = pair.read(elapsed)
                        if skew <= MAX_SKEW and pair.age(elapsed) <= MAX_SKEW:
                            indices = tuple(pair.indices)
                            if indices != previous:
                                inspect(frames, f"{elapsed:.1f} / {pair.duration:.1f} s   ·   {pair.sync}", elapsed)
                                previous = indices
                        else:
                            previous = None
                            emit("Waiting for matching video timestamps")
                        stop.wait(0.025)
            else:
                for frames, status in live_pairs(stop):
                    if frames is None:
                        emit(status)
                    else:
                        inspect(frames, status, monotonic())
        except Exception as exc:
            detail = str(exc) or type(exc).__name__
            completed_mode = "error"
            emit(detail)
        finally:
            if mode in ("record", "analysis"):
                self.finished.put((generation, completed_mode, folder, detail))

    def clear(self, message: str) -> None:
        self.last = None
        self.last_verdict = None
        self.photos.clear()
        self.verdict.config(text="Inspection paused", fg=AMBER)
        self.score.config(text="")
        self.brick.config(text="", bg=WHITE)
        self.source.config(text=message)
        for number, *panels in self.panels.values():
            number.config(text="")
            for panel in panels:
                panel.delete("all")

    def draw(self) -> None:
        images, margins, delta, brick, _ = self.last
        state, word = decision(margins, delta)
        score = "Unscored" if delta is None else f"Frame {delta:+.2f}"
        if self.last_verdict is not None:
            state, word = self.last_verdict.state, self.last_verdict.text
            if self.last_verdict.score is not None:
                score = f"Avg {self.last_verdict.score:+.2f}   ·   {score}"
        color = {"alert": RED, "clear": GREEN}.get(state, AMBER)
        self.verdict.config(text=word, fg=color)
        swatches = {"Red": "#fce3e0", "Blue": "#dfebfb", "White": "#ebedf0", "Yellow": "#fff0ad"}
        self.brick.config(text=f"  Held brick · {brick}  " if brick else "", bg=swatches.get(brick, WHITE))
        self.score.config(text=score if delta is None else f"{score}   /   cutoff 0.00")
        self.photos.clear()
        for role, views, margin in zip(ROLES, images, margins):
            number, *panels = self.panels[role]
            number.config(text="No target" if margin is None else f"View score {margin:+.2f}")
            for panel, im in zip(panels, views):
                panel.delete("all")
                w, h = panel.winfo_width(), panel.winfo_height()
                if im is None:
                    panel.create_text(w / 2, h / 2, text="No target", fill="#b7c4bd", font=("Segoe UI", 10))
                else:
                    pixels = (
                        photo(im, (w, h))
                        if panel is panels[0]
                        else photo(cv.resize(im, (max(1, min(w, h)),) * 2, interpolation=cv.INTER_LINEAR), (w, h))
                    )
                    self.photos.append(pixels)
                    panel.create_image(w / 2, h / 2, image=pixels)

    def poll(self) -> None:
        self.poll_gui_recording()
        latest = None
        try:
            while True:
                event = self.queue.get_nowait()
                if event[0] == self.generation:
                    latest = event
        except Empty:
            pass
        if latest:
            _, message, result, self.last_verdict = latest
            if result is None:
                self.clear(message)
            else:
                self.last = result
                self.source.config(text=f"{message}   ·   {result[-1]:.0f} ms")
            if self.mode == "record" and not self.stop.is_set():
                self.run_status.config(
                    text=message if result else "Waiting for camera pair", fg=RED if result else AMBER
                )
        sizes = tuple((p.winfo_width(), p.winfo_height()) for values in self.panels.values() for p in values[1:])
        if self.last is not None and (latest or sizes != getattr(self, "last_sizes", None)):
            self.draw()
        self.last_sizes = sizes
        try:
            while True:
                generation, mode, folder, detail = self.finished.get_nowait()
                if generation != self.generation or self.closing:
                    continue
                if mode == "record" and folder is not None:
                    self.start("analysis", (*(folder / f"{c}.mp4" for c in ROLES), folder))
                else:
                    if folder:
                        self.result_folder = folder
                        self.report_btn.config(state="normal")
                    self.start("stop")
                    self.source.config(text=detail or "Stopped")
                    self.run_status.config(text="Results saved" if mode == "analysis" and folder else "", fg=MUTED)
        except Empty:
            pass
        self.root.after(40, self.poll)

    def close(self) -> None:
        if self.teleop and self.teleop.wizard and self.teleop.wizard.poll() is None:
            self.source.config(text="Close the arm calibration window before exiting.")
            return
        self.closing = True
        self.stop.set()
        self.gui_stop.set()
        if self.teleop and self.teleop.proc:
            self.teleop.stop()
            self.root.after(100, self.close)
            return
        if any(job is not None and not job.done() for job in (self.job, self.gui_job)):
            self.run_status.config(text="Finishing current run…")
            self.root.after(100, self.close)
            return
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.gui_pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", nargs=2, metavar=("WRIST", "SIDE"))
    parser.add_argument("--model-folder", type=Path, help="Open a trained alternative with its own frozen cutoff")
    args = parser.parse_args()
    root = tk.Tk()
    Viewer(root, args.videos, args.model_folder)
    root.mainloop()


if __name__ == "__main__":
    main()
