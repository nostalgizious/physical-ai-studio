"""Inspect a Windows webcam with a trained Anomalib PatchCore model."""

from pathlib import Path
import queue
import threading
from time import monotonic
import tkinter as tk
from tkinter import filedialog, ttk

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk


PROJECT = Path(__file__).resolve().parents[4]
DEFAULT_MODEL = PROJECT / "data/anomaly/dataset1/results/Patchcore/brick_2x4_red/v0/weights/lightning/model.ckpt"


def load_model(path):
    """Load a locally trained checkpoint using restricted PyTorch deserialization."""
    import torch
    from anomalib.models import Patchcore

    model = Patchcore.load_from_checkpoint(path, map_location="cpu", pre_trained=False, weights_only=True)
    model.eval()
    threshold = model.post_processor.image_threshold
    if not bool(torch.isfinite(threshold).all()):
        raise ValueError("The checkpoint has no valid image decision threshold. Evaluate the model first.")
    return model


def predict(model, frame):
    """Score a BGR frame using the checkpoint's own preprocessing and threshold."""
    import torch

    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255)
    with torch.inference_mode():
        output = model(tensor)
    score = float(output.pred_score.reshape(-1)[0])
    if output.pred_label is None or not np.isfinite(score):
        raise ValueError("The model did not return a valid score and decision.")
    label = bool(output.pred_label.reshape(-1)[0])
    heat = output.anomaly_map.squeeze().detach().cpu().numpy()
    if heat.ndim != 2 or not np.isfinite(heat).all():
        raise ValueError("The model did not return a valid anomaly map.")
    heat = np.clip(heat * 255, 0, 255).astype(np.uint8)
    heat = cv.resize(heat, (frame.shape[1], frame.shape[0]))
    heat = cv.applyColorMap(heat, cv.COLORMAP_JET)
    overlay = cv.addWeighted(frame, 0.6, heat, 0.4, 0)
    return score, label, cv.cvtColor(overlay, cv.COLOR_BGR2RGB)


class LiveAnomalyApp:
    def __init__(self, root):
        self.root = root
        self.stop_event = threading.Event()
        self.frames = queue.Queue(maxsize=1)
        self.updates = queue.Queue(maxsize=10)
        self.workers = []
        self.model_path = tk.StringVar(value=str(DEFAULT_MODEL))
        self.camera_index = tk.StringVar(value="0")
        self.backend = tk.StringVar(value="Auto")
        self.status = tk.StringVar(value="Ready. Choose your phone's camera index and start.")
        self.result = tk.StringVar(value="No frame analyzed yet")
        self.live_image = None
        self.result_image = None
        root.title("Live LEGO anomaly inspection")
        root.geometry("1100x720")
        root.minsize(700, 480)
        root.protocol("WM_DELETE_WINDOW", self.close)

        outer = ttk.Frame(root, padding=12)
        outer.pack(fill="both", expand=True)
        settings = ttk.Frame(outer)
        settings.pack(fill="x")
        ttk.Label(settings, text="Camera index").pack(side="left")
        ttk.Spinbox(settings, from_=0, to=20, width=4, textvariable=self.camera_index).pack(side="left", padx=5)
        ttk.Label(settings, text="Backend").pack(side="left", padx=(12, 0))
        ttk.Combobox(settings, textvariable=self.backend, values=("Auto", "Media Foundation", "DirectShow"),
                     state="readonly", width=18).pack(side="left", padx=5)
        self.start_button = ttk.Button(settings, text="Start inspection", command=self.start)
        self.start_button.pack(side="left", padx=8)
        self.stop_button = ttk.Button(settings, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="left")
        checkpoint = ttk.Frame(outer)
        checkpoint.pack(fill="x", pady=8)
        ttk.Label(checkpoint, text="Checkpoint").pack(side="left")
        ttk.Entry(checkpoint, textvariable=self.model_path).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(checkpoint, text="Browse…", command=self.browse).pack(side="left")
        ttk.Label(outer, textvariable=self.status, wraplength=1000).pack(anchor="w", pady=4)
        self.result_label = tk.Label(outer, textvariable=self.result, font=("Segoe UI", 15, "bold"), fg="#303030")
        self.result_label.pack(anchor="w", pady=4)
        views = ttk.Frame(outer)
        views.pack(fill="both", expand=True)
        views.columnconfigure((0, 1), weight=1, uniform="views")
        views.rowconfigure(1, weight=1)
        ttk.Label(views, text="LIVE CAMERA").grid(row=0, column=0, sticky="w")
        ttk.Label(views, text="LAST ANALYZED FRAME + HEATMAP").grid(row=0, column=1, sticky="w")
        self.live_label = tk.Label(views, bg="#20242a", fg="white", text="Waiting for camera")
        self.live_label.grid(row=1, column=0, sticky="nsew", padx=(0, 5))
        self.heat_label = tk.Label(views, bg="#20242a", fg="white", text="Waiting for analysis")
        self.heat_label.grid(row=1, column=1, sticky="nsew", padx=(5, 0))
        ttk.Label(outer, text="The right image is the frame that was analyzed, not the current live frame. "
                  "A score is not a probability. The decision uses the checkpoint's learned threshold.",
                  wraplength=1000).pack(anchor="w", pady=(8, 0))
        root.after(50, self.poll)

    def browse(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("PyTorch checkpoints", "*.ckpt"), ("All files", "*.*")])
        if path:
            self.model_path.set(path)

    def start(self):
        if any(worker.is_alive() for worker in self.workers):
            self.status.set("Still stopping the previous session; please wait.")
            return
        try:
            index = int(self.camera_index.get())
            if index < 0:
                raise ValueError("Camera index must be zero or greater.")
            path = Path(self.model_path.get()).expanduser()
            if not path.is_file():
                raise ValueError("Choose an existing model checkpoint.")
        except ValueError as exc:
            self.status.set(str(exc))
            return
        while not self.frames.empty():
            self.frames.get_nowait()
        self.stop_event.clear()
        while not self.updates.empty():
            self.updates.get_nowait()
        self.live_label.configure(image="", text="Waiting for camera")
        self.heat_label.configure(image="", text="Waiting for analysis")
        self.live_image = self.result_image = None
        self.result.set("Loading model; no frame analyzed yet")
        self.result_label.configure(fg="#303030")
        self.status.set("Opening camera and loading model. This can take several seconds.")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        backend = {"Auto": cv.CAP_ANY, "Media Foundation": cv.CAP_MSMF, "DirectShow": cv.CAP_DSHOW}[self.backend.get()]
        self.workers = [threading.Thread(target=self._capture, args=(index, backend), daemon=True),
                        threading.Thread(target=self._inference, args=(path,), daemon=True)]
        for worker in self.workers:
            worker.start()

    def _send(self, kind, value):
        try:
            self.updates.put_nowait((kind, value))
        except queue.Full:
            if kind in ("error", "result"):
                try:
                    self.updates.get_nowait()
                    self.updates.put_nowait((kind, value))
                except (queue.Empty, queue.Full):
                    pass

    def _capture(self, index, backend):
        camera = None
        try:
            camera = cv.VideoCapture(index, backend)
            if not camera.isOpened():
                raise RuntimeError(f"Cannot open camera {index}. Try another index or backend and close other camera apps.")
            self._send("status", f"Camera {index} opened. Waiting for frames and model…")
            last_preview = 0.0
            failures = 0
            while not self.stop_event.is_set():
                ok, frame = camera.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= 30:
                        raise RuntimeError("Camera stopped delivering frames. Check the phone connection.")
                    self.stop_event.wait(0.1)
                    continue
                failures = 0
                now = monotonic()
                if now - last_preview >= 0.1:
                    self._send("preview", cv.cvtColor(frame, cv.COLOR_BGR2RGB))
                    last_preview = now
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.frames.put_nowait((now, frame))
                except queue.Full:
                    pass
        except Exception as exc:
            self._send("error", f"Camera error: {exc}")
            self.stop_event.set()
        finally:
            if camera is not None:
                camera.release()

    def _inference(self, path):
        try:
            model = load_model(path)
            self._send("status", "Model loaded. Analyzing the latest available frame on CPU.")
            while not self.stop_event.is_set():
                try:
                    stamp, frame = self.frames.get(timeout=0.2)
                except queue.Empty:
                    continue
                start = monotonic()
                score, anomaly, heatmap = predict(model, frame)
                self._send("result", (score, anomaly, heatmap, monotonic() - start, stamp))
        except Exception as exc:
            self._send("error", f"Model error: {exc}")
            self.stop_event.set()

    def _display(self, label, rgb, attr):
        image = Image.fromarray(rgb)
        image.thumbnail((max(1, label.winfo_width() - 4), max(1, label.winfo_height() - 4)), Image.Resampling.BILINEAR)
        photo = ImageTk.PhotoImage(image)
        setattr(self, attr, photo)
        label.configure(image=photo, text="")

    def poll(self):
        while True:
            try:
                kind, value = self.updates.get_nowait()
            except queue.Empty:
                break
            if kind == "preview":
                if not self.stop_event.is_set():
                    self._display(self.live_label, value, "live_image")
            elif kind == "result":
                if self.stop_event.is_set():
                    continue
                score, anomaly, image, duration, stamp = value
                self._display(self.heat_label, image, "result_image")
                self.result.set(f"{'ANOMALY' if anomaly else 'GOOD'}   ·   score {score:.3f}   ·   "
                                f"analysis {duration:.1f}s   ·   frame age {monotonic() - stamp:.1f}s")
                self.result_label.configure(fg="#b00020" if anomaly else "#087a32")
            elif kind == "error":
                self.status.set(value)
                self.result.set("Inspection stopped — no current decision")
                self.result_label.configure(fg="#303030")
            elif kind == "status" and not self.stop_event.is_set():
                self.status.set(value)
        if self.workers and self.stop_event.is_set() and not any(w.is_alive() for w in self.workers):
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")
            self.workers = []
        self.root.after(50, self.poll)

    def stop(self):
        self.stop_event.set()
        self.status.set("Stopping camera and inference…")
        self.result.set("Inspection stopped — no current decision")
        self.result_label.configure(fg="#303030")
        self.stop_button.configure(state="disabled")

    def close(self):
        self.stop_event.set()
        self.root.destroy()


def main():
    root = tk.Tk()
    LiveAnomalyApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
