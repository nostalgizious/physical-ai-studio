"""Desktop RGB and metric-depth viewer for one Intel RealSense camera."""

from datetime import datetime, timezone
import json
from pathlib import Path
from time import monotonic
import tkinter as tk
from tkinter import messagebox, ttk
from uuid import uuid4

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk
import pyrealsense2 as rs


WIDTH = 640
HEIGHT = 480
FPS = 30
DATA_ROOT = Path(__file__).resolve().parents[3] / "data"


def save_capture(dataset_name, color_bgr, depth_raw, depth_preview_rgb, depth_scale, serial):
    """Save a matching RGB/depth pair and its scale in a named dataset."""
    name = dataset_name.strip()
    if (not name or name in (".", "..") or name.endswith((".", " "))
            or any(char in name for char in '<>:"/\\|?*')
            or any(ord(char) < 32 for char in name)
            or name.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *[f"COM{i}" for i in range(1, 10)],
                                               *[f"LPT{i}" for i in range(1, 10)]}):
        raise ValueError("Enter a valid folder name, such as dataset 1 (no slashes or special characters).")

    root = DATA_ROOT.resolve()
    destination = (root / name).resolve()
    if destination.parent != root:
        raise ValueError("The dataset folder must be directly inside the data folder.")
    destination.mkdir(parents=True, exist_ok=True)
    captured = datetime.now(timezone.utc)
    stem = captured.strftime("%Y%m%dT%H%M%S_%fZ_") + uuid4().hex[:8]
    Image.fromarray(cv.cvtColor(color_bgr, cv.COLOR_BGR2RGB)).save(destination / f"{stem}_rgb.png")
    Image.fromarray(depth_raw).save(destination / f"{stem}_depth.png")
    Image.fromarray(depth_preview_rgb).save(destination / f"{stem}_depth_preview.png")
    metadata = {
        "captured_utc": captured.isoformat(),
        "camera_serial": serial,
        "depth_scale_meters_per_unit": float(depth_scale),
        "depth_alignment": "aligned to RGB",
        "depth_zero_means": "invalid or unavailable",
        "files": {"rgb": f"{stem}_rgb.png", "depth": f"{stem}_depth.png",
                  "depth_preview": f"{stem}_depth_preview.png"},
    }
    (destination / f"{stem}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return destination, stem


class DepthCameraApp:
    def __init__(self, root, device):
        self.root = root
        self.running = True
        self.paused = False
        self.depth_m = None
        self.capture = None
        self.frame_count = 0
        self.fps_started_at = monotonic()
        self.last_frame_at = monotonic()

        self.name = device.get_info(rs.camera_info.name)
        self.serial = device.get_info(rs.camera_info.serial_number)
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(self.serial)
        config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
        config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
        profile = self.pipeline.start(config)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)

        self.near_m = tk.DoubleVar(value=0.25)
        self.far_m = tk.DoubleVar(value=1.50)
        self.status = tk.StringVar(value=f"{self.name} · Connecting, waiting for frames…")
        self.hover = tk.StringVar(value="Move over the depth image to inspect a point")
        self.dataset_name = tk.StringVar(value="dataset 1")
        self.save_status = tk.StringVar(value="Choose a dataset folder and save a frame pair.")

        self._build_ui()
        self.root.after(0, self._update)

    def _build_ui(self):
        self.root.title("RealSense Depth Viewer")
        self.root.configure(bg="#15181d")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Escape>", lambda _event: self.close())
        self.root.bind("q", self._quit_shortcut)
        self.view_width = min(WIDTH, max(240, (self.root.winfo_screenwidth() - 80) // 2),
                              max(240, int((self.root.winfo_screenheight() - 300) * WIDTH / HEIGHT)))
        self.view_height = round(HEIGHT * self.view_width / WIDTH)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#15181d")
        style.configure("TLabel", background="#15181d", foreground="#eef2f6")
        style.configure("Title.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("Muted.TLabel", foreground="#aeb7c2")

        header = ttk.Frame(self.root, padding=(16, 12, 16, 8))
        header.pack(fill="x")
        ttk.Label(header, text="RealSense RGB + metric depth", style="Title.TLabel").pack(side="left")
        ttk.Label(header, textvariable=self.status, style="Muted.TLabel").pack(side="right")

        images = ttk.Frame(self.root, padding=(16, 0))
        images.pack()
        left = ttk.Frame(images)
        left.grid(row=0, column=0, padx=(0, 6), sticky="n")
        right = ttk.Frame(images)
        right.grid(row=0, column=1, padx=(6, 0), sticky="n")
        ttk.Label(left, text="COLOR").pack(anchor="w", pady=(0, 4))
        ttk.Label(right, text="DEPTH (metres)").pack(anchor="w", pady=(0, 4))
        self.color_label = tk.Label(left, bg="black", fg="white", text="Waiting for camera frames…", compound="center")
        self.color_label.pack()
        self.depth_label = tk.Label(right, bg="black", fg="white", text="Waiting for depth frames…", compound="center")
        self.depth_label.pack()
        self.depth_label.bind("<Motion>", self._inspect_depth)
        self._show(self.color_label, np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))
        self._show(self.depth_label, np.zeros((HEIGHT + 52, WIDTH, 3), dtype=np.uint8))

        controls = ttk.Frame(self.root, padding=16)
        controls.pack(fill="x")
        ttk.Label(controls, text="Near").grid(row=0, column=0, sticky="w")
        tk.Scale(
            controls, variable=self.near_m, from_=0.10, to=1.50, resolution=0.05,
            orient="horizontal", length=260, showvalue=True, bg="#15181d", fg="#eef2f6",
            highlightthickness=0, troughcolor="#303843",
        ).grid(row=1, column=0, sticky="w")
        ttk.Label(controls, text="Far").grid(row=0, column=1, sticky="w", padx=(20, 0))
        tk.Scale(
            controls, variable=self.far_m, from_=0.50, to=5.00, resolution=0.10,
            orient="horizontal", length=260, showvalue=True, bg="#15181d", fg="#eef2f6",
            highlightthickness=0, troughcolor="#303843",
        ).grid(row=1, column=1, sticky="w", padx=(20, 0))
        self.pause_button = ttk.Button(controls, text="Pause", command=self._toggle_pause)
        self.pause_button.grid(row=1, column=2, padx=(30, 8))
        ttk.Button(controls, text="Close", command=self.close).grid(row=1, column=3)
        ttk.Label(controls, textvariable=self.hover, style="Muted.TLabel").grid(
            row=2, column=0, columnspan=4, sticky="w", pady=(10, 0)
        )
        capture = ttk.Frame(self.root, padding=(16, 0, 16, 12))
        capture.pack(fill="x")
        ttk.Label(capture, text="Dataset folder:").pack(side="left")
        ttk.Entry(capture, textvariable=self.dataset_name, width=24).pack(side="left", padx=8)
        ttk.Button(capture, text="Save RGB + depth", command=self._save_capture).pack(side="left")
        ttk.Label(capture, textvariable=self.save_status, style="Muted.TLabel").pack(side="left", padx=12)

    def _update(self):
        if not self.running:
            return
        try:
            frames = self.pipeline.poll_for_frames()
            if frames and not self.paused:
                frames = self.align.process(frames)
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if color_frame and depth_frame:
                    self.last_frame_at = monotonic()
                    color_bgr = np.asanyarray(color_frame.get_data()).copy()
                    depth_raw = np.asanyarray(depth_frame.get_data()).copy()
                    self.depth_m = depth_raw.astype(np.float32) * self.depth_scale
                    depth_preview = self._depth_visual(self.depth_m)
                    self.capture = (color_bgr, depth_raw, depth_preview)
                    self._show(self.color_label, cv.cvtColor(color_bgr, cv.COLOR_BGR2RGB))
                    self._show(self.depth_label, depth_preview)
                    self._update_status(self.depth_m)
            if not self.paused and monotonic() - self.last_frame_at > 5:
                self.status.set("Waiting for frames — check USB cable, port, and other camera apps")
        except RuntimeError as exc:
            messagebox.showerror("RealSense error", str(exc), parent=self.root)
            self.close()
            return
        self.root.after(15, self._update)

    def _depth_visual(self, depth_m):
        near = self.near_m.get()
        far = max(self.far_m.get(), near + 0.05)
        normalized = np.clip((far - depth_m) * 255 / (far - near), 0, 255).astype(np.uint8)
        image = cv.applyColorMap(normalized, cv.COLORMAP_TURBO)
        image[depth_m == 0] = 0

        center_x, center_y = WIDTH // 2, HEIGHT // 2
        center_depth = depth_m[center_y, center_x]
        cv.drawMarker(image, (center_x, center_y), (255, 255, 255), cv.MARKER_CROSS, 24, 2)
        text = f"Center: {center_depth:.3f} m" if center_depth else "Center: no depth"
        cv.putText(image, text, (12, 28), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(image, text, (12, 28), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv.LINE_AA)

        gradient = np.tile(np.linspace(255, 0, WIDTH, dtype=np.uint8), (22, 1))
        legend = cv.applyColorMap(gradient, cv.COLORMAP_TURBO)
        footer = np.zeros((52, WIDTH, 3), dtype=np.uint8)
        footer[:22] = legend
        cv.putText(footer, f"NEAR {near:.2f} m", (4, 45), cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        far_text = f"FAR {far:.2f} m"
        text_width = cv.getTextSize(far_text, cv.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
        cv.putText(footer, far_text, (WIDTH - text_width - 4, 45), cv.FONT_HERSHEY_SIMPLEX, 0.55,
                   (255, 255, 255), 1)
        return cv.cvtColor(np.vstack((image, footer)), cv.COLOR_BGR2RGB)

    def _show(self, label, rgb):
        height = round(rgb.shape[0] * self.view_width / WIDTH)
        image = Image.fromarray(rgb).resize((self.view_width, height), Image.Resampling.BILINEAR)
        photo = ImageTk.PhotoImage(image)
        label.configure(image=photo, width=self.view_width, height=height,
                        text="" if self.depth_m is not None else label.cget("text"))
        label.image = photo

    def _update_status(self, depth_m):
        self.frame_count += 1
        elapsed = monotonic() - self.fps_started_at
        if elapsed >= 1:
            valid = depth_m[depth_m > 0]
            median = float(np.median(valid)) if valid.size else 0.0
            fps = self.frame_count / elapsed
            self.status.set(f"{self.name} · {fps:.1f} FPS · median {median:.3f} m")
            self.frame_count = 0
            self.fps_started_at = monotonic()

    def _inspect_depth(self, event):
        x = int(event.x * WIDTH / self.view_width)
        y = int(event.y * HEIGHT / self.view_height)
        if self.depth_m is None or not (0 <= x < WIDTH and 0 <= y < HEIGHT):
            return
        distance = self.depth_m[y, x]
        value = f"{distance:.3f} m" if distance else "no valid depth"
        self.hover.set(f"Pixel ({x}, {y}): {value}")

    def _toggle_pause(self):
        self.paused = not self.paused
        self.pause_button.configure(text="Resume" if self.paused else "Pause")

    def _quit_shortcut(self, event):
        if event.widget.winfo_class() not in ("Entry", "TEntry"):
            self.close()

    def _save_capture(self):
        if self.capture is None:
            self.save_status.set("Waiting for the first RGB and depth frames.")
            return
        try:
            destination, stem = save_capture(
                self.dataset_name.get(), *self.capture, self.depth_scale, self.serial,
            )
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not save capture", str(exc), parent=self.root)
            return
        self.save_status.set(f"Saved {stem} in {destination.name}")

    def close(self):
        if not self.running:
            return
        self.running = False
        try:
            self.pipeline.stop()
        except RuntimeError:
            pass
        self.root.destroy()


def main():
    context = rs.context()
    devices = context.query_devices()
    if not devices:
        print("No RealSense camera connected.")
        return 1

    root = tk.Tk()
    try:
        DepthCameraApp(root, devices[0])
    except RuntimeError as exc:
        root.withdraw()
        messagebox.showerror("Could not start camera", str(exc), parent=root)
        root.destroy()
        return 1
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
