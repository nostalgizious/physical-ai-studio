"""Live and recorded multi-view DUPLO inspection using the calibrated Anomalib bundle."""

import argparse
import json
import queue
import threading
import time
import tkinter as tk
from datetime import datetime, timezone
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2 as cv
from PIL import Image, ImageTk

from perception.inspection.brick_crops import Candidate
from perception.inspection.held_views import FACES, OUTPUT, BrickRecord, FrameClock, Inspector

BG, CARD, INK, MUTED, GREEN, RED, AMBER = "#122027", "#203139", "#eef4ed", "#aec1bd", "#75e2a3", "#ff8881", "#ffcd79"
SAMPLE = Path.home() / "Downloads/data/20261205_180609/409522061795_color.mp4"
DEFAULT = Path(__file__).resolve().parents[4] / "data/anomaly/dataset1/inspection_v1"


class Stream:
    """Own the decoder and scorer on one worker, with a bounded queue for display only."""

    def __init__(self, source: str, bundle: Path, live: bool):
        self.source, self.live, self.bundle = source, live, bundle
        self.commands = queue.Queue()
        self.display = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.paused = threading.Event()
        if not live:
            self.paused.set()
        self.done = threading.Event()
        self.status = "Loading Anomalib model…"
        self.name = ""
        self.threshold = 0.
        self.total = 0
        self.generation = 0
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self) -> None:
        capture = None
        try:
            from perception.inspection.model_bundle import load_bundle
            model, report = load_bundle(self.bundle)
            self.name = report["selected"]
            engine = Inspector(model, report["models"][self.name])
            self.threshold = engine.threshold
            path = Path(self.source)
            if not self.live and "_depth" in path.stem.lower():
                raise ValueError("Choose an RGB stream. Depth uses different units.")
            if self.live and self.source.startswith("D415/"):
                from perception.cameras.realsense import RealSenseRGB

                capture = RealSenseRGB(self.source.split("/", 1)[1])
                fps = capture.fps
            else:
                capture = cv.VideoCapture(int(self.source) if self.live else self.source)
                if not capture.isOpened():
                    raise ValueError("Cannot open source. Check the camera index, file or codec.")
                self.total = max(0, int(capture.get(cv.CAP_PROP_FRAME_COUNT)))
                fps = capture.get(cv.CAP_PROP_FPS)
            clock = None if self.live else FrameClock(path, fps)
            interval = 1 / fps if 0.1 < fps < 1000 else 1 / 30
            self.status = "Select the brick in the scene"
            index, frame = -1, None
            OUTPUT.mkdir(parents=True, exist_ok=True)
            log = OUTPUT / datetime.now(timezone.utc).strftime("stream_%Y%m%dT%H%M%S_%fZ.jsonl")
            with log.open("x", encoding="utf8", buffering=1) as audit:
                audit.write(json.dumps(dict(source=self.source, model=self.name, live=self.live,
                                            threshold=self.threshold, declared_frames=self.total))+"\n")
                while not self.stop.is_set():
                    changed = False
                    while not self.commands.empty():
                        kind, value, self.generation = self.commands.get_nowait()
                        if kind == "box":
                            engine.reset(*value)
                        else:
                            engine.reset(value if kind == "select" else None)
                        if kind == "seek":
                            if not capture.set(cv.CAP_PROP_POS_FRAMES, value):
                                raise ValueError("Decoder could not seek in this recording.")
                            index, frame = value-1, None
                        changed = True
                    if frame is not None and self.paused.is_set() and not changed:
                        self.stop.wait(.035)
                        continue
                    started = time.monotonic()
                    if frame is None or not self.paused.is_set():
                        ok, frame = capture.read()
                        if not ok:
                            if self.live:
                                raise OSError("Camera disconnected or stopped delivering images.")
                            self.status = ("Recording ended" if index+1 >= self.total else
                                           f"Decode stopped at frame {index+1} of {self.total}")
                            break
                        index += 1
                    if self.live:
                        stamp = time.time()
                    else:
                        stamp = clock.at(index, capture.get(cv.CAP_PROP_POS_MSEC))
                    obs = engine.observe(frame, index, stamp)
                    audit.write(json.dumps(dict(frame=index, time_s=stamp, box=obs.target.box if obs.target else None,
                                                score=obs.score, state=obs.reason))+"\n")
                    try:
                        self.display.get_nowait()
                    except queue.Empty:
                        pass
                    self.display.put_nowait((self.generation, obs, time.monotonic()))
                    if not self.live:
                        self.stop.wait(max(0., interval - (time.monotonic()-started)))
        except Exception as exc:
            self.status = f"Inspection stopped · {exc}"
        finally:
            if capture is not None:
                capture.release()
            self.done.set()


class Desk:
    def __init__(self, root: tk.Tk, initial: str, bundle: Path):
        self.root, self.bundle = root, bundle
        root.title("DUPLO inspection desk")
        root.configure(bg=BG)
        root.geometry("1190x760")
        root.minsize(790, 550)
        self.stream = self.obs = None
        self.record = BrickRecord()
        self.generation = 0
        self.rendered_at = 0.
        self.source = tk.StringVar(value=initial)
        self.mode = tk.StringVar(value="Recording" if initial else "Camera")
        self.camera = tk.StringVar(value="0")
        self.serial = tk.StringVar(value="409522061795")
        self.face = tk.StringVar(value=FACES[0])
        self.status = tk.StringVar(value="Open a recording or start a camera.")
        self.progress = tk.StringVar(value="No source open")
        self.map = None
        self.drag = None

        bar = tk.Frame(root, bg=BG, padx=16, pady=10)
        bar.pack(fill="x")
        self.text(bar, "DUPLO  /  Inspection desk", 19).pack(side="left")
        self.badge = self.text(bar, "INCOMPLETE", 15, AMBER)
        self.badge.pack(side="right")
        tools = ttk.Frame(root, padding=(12, 7))
        tools.pack(fill="x")
        ttk.Combobox(tools, state="readonly", width=10, values=("Recording", "Camera", "D415"), textvariable=self.mode).pack(side="left")
        self.files = ttk.Combobox(tools, textvariable=self.source, width=35)
        self.files.pack(side="left", expand=True, fill="x", padx=4)
        if initial:
            self.neighbors(Path(initial))
        ttk.Button(tools, text="Browse…", command=self.browse).pack(side="left")
        ttk.Label(tools, text="  Camera").pack(side="left")
        ttk.Spinbox(tools, from_=0, to=20, width=3, textvariable=self.camera).pack(side="left", padx=3)
        ttk.Label(tools, text="Serial").pack(side="left")
        ttk.Combobox(tools, values=("409522061795", "243722064948"), textvariable=self.serial, width=14).pack(side="left", padx=3)
        self.start_btn = ttk.Button(tools, text="Start", command=self.start)
        self.start_btn.pack(side="left", padx=3)
        ttk.Button(tools, text="Stop", command=self.stop).pack(side="left")

        views = tk.Frame(root, bg=BG, padx=12, pady=10)
        views.pack(fill="both", expand=True)
        views.columnconfigure(0, weight=2, uniform="column")
        views.columnconfigure(1, weight=1, uniform="column")
        for row in (1, 3):
            views.rowconfigure(row, weight=1, uniform="row")
        self.panels = []
        for i, (title, row, col, span) in enumerate((("CAMERA   ·   Click a brick or drag a box around it", 0, 0, 3),
                                                   ("INSPECTED CROP", 0, 1, 1), ("ANOMALY HEATMAP", 2, 1, 1))):
            self.text(views, title, 10, MUTED).grid(row=row, column=col, sticky="w", padx=6, pady=3)
            canvas = tk.Canvas(views, bg=CARD, width=1, height=1, highlightthickness=0)
            canvas.grid(row=row+1, column=col, rowspan=span, sticky="nsew", padx=4, pady=2)
            self.panels.append(canvas)
            if i == 0:
                canvas.bind("<ButtonPress-1>", self.begin_pick)
                canvas.bind("<B1-Motion>", self.drag_box)
                canvas.bind("<ButtonRelease-1>", self.finish_pick)
        bottom = tk.Frame(root, bg=BG, padx=16, pady=6)
        bottom.pack(fill="x")
        self.score = self.text(bottom, "WAITING", 14, AMBER)
        self.score.pack(side="left")
        self.text(bottom, "", 10, MUTED, self.progress).pack(side="right")
        self.text(root, "", 11, INK, self.status).pack(anchor="w", padx=16)
        row = ttk.Frame(root, padding=(12, 8))
        row.pack(fill="x")
        self.play = ttk.Button(row, text="Play / pause", command=self.toggle)
        self.play.pack(side="left")
        self.pos = ttk.Scale(row, from_=0, to=100)
        self.pos.pack(side="left", fill="x", expand=True, padx=8)
        self.pos.bind("<ButtonRelease-1>", self.seek)
        ttk.Combobox(row, state="readonly", textvariable=self.face, values=FACES, width=8).pack(side="left")
        ttk.Button(row, text="Confirm visible face", command=self.confirm).pack(side="left", padx=5)
        ttk.Button(row, text="New brick", command=self.new).pack(side="left")
        self.coverage = self.text(root, "", 10, MUTED)
        self.coverage.pack(anchor="w", padx=16, pady=(0, 10))
        self.refresh_record()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(35, self.tick)

    @staticmethod
    def text(parent, value, size, color=INK, variable=None):
        return tk.Label(parent, text=value, textvariable=variable, fg=color, bg=BG, font=("Segoe UI", size))

    def browse(self):
        name = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mkv *.mov *.webm *.m4v"), ("All files", "*")])
        if name:
            self.source.set(name)
            self.mode.set("Recording")
            self.neighbors(Path(name))

    def neighbors(self, path: Path) -> None:
        if path.parent.is_dir():
            self.files["values"] = tuple(str(p) for p in sorted(path.parent.iterdir()) if
                                         p.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}
                                         and "_depth" not in p.stem.lower())

    def start(self):
        if self.stream and not self.stream.done.is_set():
            return
        live = self.mode.get() != "Recording"
        source = self.camera.get() if live else self.source.get()
        if self.mode.get() == "D415":
            source = "D415/" + self.serial.get().strip()
        if not live and not Path(source).is_file():
            self.status.set("Choose an RGB video file.")
            return
        self.invalidate()
        self.generation = 0
        self.stream = Stream(source, self.bundle, live)
        self.stream.thread.start()
        self.start_btn.state(["disabled"])
        self.play.state(["disabled"] if live else ["!disabled"])
        self.pos.state(["disabled"] if live else ["!disabled"])
        self.status.set(self.stream.status)

    def invalidate(self):
        self.obs = self.map = None
        self.drag = None
        for panel in self.panels:
            panel.delete("all")
            panel.photo = None
        self.score.config(text="WAITING", fg=AMBER)

    def command(self, kind, value=None):
        if self.stream and not self.stream.done.is_set():
            self.generation += 1
            self.stream.commands.put((kind, value, self.generation))
            self.invalidate()

    def toggle(self):
        if self.stream and not self.stream.live:
            if self.stream.paused.is_set():
                self.stream.paused.clear()
            else:
                self.stream.paused.set()

    def seek(self, event):
        if self.stream and not self.stream.live and self.stream.total:
            self.stream.paused.set()
            self.command("seek", round(self.pos.get()*(self.stream.total-1)/100))

    def stop(self):
        if self.stream:
            self.stream.stop.set()
            self.stream.status = "Stopped"
        self.invalidate()

    def new(self):
        if self.record.views and not messagebox.askyesno("New brick", "Start a new brick? The previous evidence is saved."):
            return
        self.record = BrickRecord()
        self.command("reset")
        self.invalidate()
        self.face.set(FACES[0])
        self.refresh_record()

    def refresh_record(self):
        state = self.record.verdict
        self.badge.config(text=state, fg={"INCOMPLETE": AMBER, "PASS": GREEN, "REJECT": RED}[state])
        states = {}
        for view in self.record.views:
            if states.get(view["face"]) != "REJECT":
                states[view["face"]] = view["decision"]
        self.coverage.config(text="     ".join(f"{face}  {states.get(face, '—')}" for face in FACES))

    def confirm(self):
        if self.obs is None or self.stream.stop.is_set() or (self.stream.live and time.monotonic()-self.rendered_at > 1.5):
            self.status.set("Acquire a fresh held view first.")
            return
        try:
            self.record.confirm(self.face.get(), self.obs, self.stream.source, self.stream.name, self.stream.threshold)
        except (ValueError, OSError) as exc:
            self.status.set(str(exc))
            return
        self.command("reset")
        self.obs = None
        self.refresh_record()
        self.status.set("View saved. Rotate the same brick, select it again, and choose the next visible face.")

    def pick(self, event):
        if not self.obs or not self.map:
            return
        x0, y0, scale = self.map
        px, py = (event.x-x0)/scale, (event.y-y0)/scale
        hits = []
        for obj in self.obs.options:
            x, y, w, h = obj.box
            if x <= px < x+w and y <= py < y+h:
                hits.append(obj)
        if len(hits) == 1:
            self.command("select", hits[0])
        else:
            self.status.set("Select one outlined brick. Reposition if the brick merges with the plate.")

    def begin_pick(self, event):
        if self.obs is not None:
            self.drag = (event.x, event.y)

    def drag_box(self, event):
        if self.drag:
            panel = self.panels[0]
            panel.delete("box")
            panel.create_rectangle(*self.drag, event.x, event.y, outline=INK, width=2, tags="box")

    def finish_pick(self, event):
        if self.drag is None or self.map is None or self.obs is None:
            return
        x, y = self.drag
        self.drag = None
        self.panels[0].delete("box")
        if max(abs(event.x-x), abs(event.y-y)) < 7:
            self.pick(event)
            return
        left, top, scale = self.map
        frame = self.obs.scene
        x0 = max(0, int((min(event.x,x)-left)/scale))
        y0 = max(0, int((min(event.y,y)-top)/scale))
        x1 = min(frame.shape[1], int((max(event.x,x)-left)/scale))
        y1 = min(frame.shape[0], int((max(event.y,y)-top)/scale))
        w, h = x1-x0, y1-y0
        if min(w,h) < 20:
            self.status.set("Draw a larger box tightly around one brick.")
            return
        template = cv.cvtColor(frame[y0:y1,x0:x1], cv.COLOR_BGR2GRAY)
        self.command("box", (Candidate((x0,y0,w,h), 0, w*h), template))

    def draw(self, idx, frame):
        canvas = self.panels[idx]
        canvas.delete("all")
        if frame is None:
            canvas.photo = None
            return None
        w, h = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
        scale = min(w/frame.shape[1], h/frame.shape[0])
        size = (max(1, round(frame.shape[1]*scale)), max(1, round(frame.shape[0]*scale)))
        rgb = cv.cvtColor(cv.resize(frame, size), cv.COLOR_BGR2RGB)
        canvas.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        x0, y0 = (w-size[0])/2, (h-size[1])/2
        canvas.create_image(x0, y0, anchor="nw", image=canvas.photo)
        return x0, y0, scale

    def tick(self):
        s = self.stream
        if s:
            try:
                gen, obs, when = s.display.get_nowait()
            except queue.Empty:
                obs = None
            if obs is not None and gen == self.generation and not s.stop.is_set():
                if self.drag is not None:
                    self.root.after(35, self.tick)
                    return
                self.obs, self.rendered_at = obs, when
                self.map = self.draw(0, obs.scene)
                left, top, scale = self.map
                for obj in ([obs.target] if obs.target else obs.options):
                    x, y, w, h = obj.box
                    self.panels[0].create_rectangle(left+x*scale, top+y*scale, left+(x+w)*scale, top+(y+h)*scale,
                                                    outline="#60dcd4" if obs.target else AMBER, width=2)
                self.draw(1, obs.patch)
                self.draw(2, obs.overlay)
                if obs.score is None:
                    self.score.config(text="NO DECISION", fg=AMBER)
                else:
                    flag = obs.score >= s.threshold
                    self.score.config(text=f"{'ANOMALY' if flag else 'GOOD'}   {obs.score:.1f}  /  threshold {s.threshold:.1f}",
                                      fg=RED if flag else GREEN)
                self.progress.set(f"{s.name}    Frame {obs.index+1}" + (f" / {s.total}" if not s.live else ""))
                self.status.set(obs.reason)
                if s.total and not s.live and not self.pos.instate(["active"]):
                    self.pos.set(100*obs.index/max(1,s.total-1))
            if s.done.is_set():
                self.start_btn.state(["!disabled"])
                self.status.set(s.status)
                if s.live and self.obs is not None:
                    self.invalidate()
            elif s.live and self.obs is not None and time.monotonic()-self.rendered_at > 1.5:
                self.invalidate()
                self.status.set("Waiting for a fresh camera frame")
        self.root.after(35, self.tick)

    def close(self):
        self.stop()
        if self.stream and self.stream.thread.is_alive():
            self.root.after(100, self.close)
        else:
            self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default=str(SAMPLE) if SAMPLE.is_file() else "")
    parser.add_argument("--bundle", type=Path, default=DEFAULT)
    args = parser.parse_args()
    root = tk.Tk()
    Desk(root, args.video, args.bundle)
    root.mainloop()


if __name__ == "__main__":
    main()
