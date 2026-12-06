"""Desktop workflow for calibrating a fixed pair of RealSense cameras."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2 as cv
import numpy as np

from perception.calibration.stereo import (
    DICTIONARIES, MIN_PAIRS, TARGET_PAIRS, BoardDetector, BoardSpec,
    board_pose, fit_stereo, save_calibration, similar_view,
)
from perception.cameras.realsense import RealSenseCameras


PROFILES = {"640 × 480 @ 15 fps": (640, 480, 15),
            "640 × 480 @ 30 fps": (640, 480, 30),
            "848 × 480 @ 30 fps": (848, 480, 30),
            "1280 × 720 @ 30 fps": (1280, 720, 30)}
DEPTH_PROFILE = (640, 480, 15)
DEPTH_NEAR_M, DEPTH_FAR_M = 0.3, 1.5


def depth_preview(raw_depth, meters_per_unit):
    meters = raw_depth.astype(np.float32) * meters_per_unit
    scaled = np.clip((DEPTH_FAR_M - meters) / (DEPTH_FAR_M - DEPTH_NEAR_M), 0, 1)
    image = cv.applyColorMap(np.uint8(255 * scaled), cv.COLORMAP_TURBO)
    image[raw_depth == 0] = 0
    return image


class CalibrationApp:
    def __init__(self, root):
        self.root = root
        root.title("LEGO Vision | Camera Calibration")
        root.geometry("1200x790")
        root.minsize(1000, 690)
        self.cameras = None
        self.detector = None
        self.spec = None
        self.session_settings = None
        self.devices = {}
        self.serials = ()
        self.latest = {}
        self.samples = []
        self.last_pair_numbers = None
        self.fit = None
        self.validation_px = None
        self.workspace = None
        self.running = False
        self.show_depth = False
        self.future = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.status = tk.StringVar(value="Choose both cameras and enter the measured marker side.")
        self.summary = tk.StringVar()
        self.kind = tk.StringVar(value="ChArUco")
        self.dictionary = tk.StringVar(value="DICT_4X4_50")
        self.columns = tk.StringVar(value="7")
        self.rows = tk.StringVar(value="10")
        self.marker = tk.StringVar()
        self.spacing = tk.StringVar(value="25")
        self.first_id = tk.StringVar(value="0")
        self.legacy = tk.BooleanVar(value=False)
        self.profile = tk.StringVar(value=next(iter(PROFILES)))
        self.camera_labels = [tk.StringVar(), tk.StringVar()]
        self.board_hint = tk.StringVar()
        self.spacing_label = tk.StringVar()
        self._build()
        self._board_type_changed()
        self._discover()
        root.protocol("WM_DELETE_WINDOW", self._close)
        self.timer = root.after(80, self._tick)

    def _build(self):
        self.root.configure(background="#edf1f3")
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#edf1f3")
        style.configure("TLabel", background="#edf1f3", foreground="#152c38")
        style.configure("TLabelframe", background="#edf1f3", bordercolor="#c6d1d7")
        style.configure("TLabelframe.Label", background="#edf1f3", foreground="#152c38",
                        font=("TkDefaultFont", 10, "bold"))
        style.configure("Title.TLabel", font=("TkDefaultFont", 21, "bold"))
        style.configure("Muted.TLabel", foreground="#46616e")
        style.configure("Primary.TButton", background="#147969", foreground="white")
        style.map("Primary.TButton",
                  background=[("disabled", "#d6dfdf"), ("active", "#0c6355")],
                  foreground=[("disabled", "#54666a")])
        style.configure("TCheckbutton", background="#edf1f3", foreground="#152c38")

        page = ttk.Frame(self.root, padding=(20, 16))
        page.pack(fill="both", expand=True)
        page.columnconfigure(0, weight=1)
        page.rowconfigure(2, weight=1)
        header = ttk.Frame(page)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        ttk.Label(header, text="Camera calibration", style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, text="RealSense stereo rig · RGB calibration and workspace registration",
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 0))

        settings = ttk.Frame(page)
        settings.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        settings.columnconfigure(1, weight=1)
        rig = ttk.LabelFrame(settings, text="1  Camera pair", padding=10)
        rig.grid(row=0, column=0, sticky="ns", padx=(0, 10))
        rig.columnconfigure(1, weight=1)
        self.camera_boxes = []
        for index, label in enumerate(("Camera A", "Camera B")):
            box = self._field(rig, label, self.camera_labels[index], index, values=(), width=30)
            self.camera_boxes.append(box)
        profile_box = self._field(rig, "RGB profile", self.profile, 2, values=tuple(PROFILES), width=30)
        self.discover_button = ttk.Button(rig, text="Refresh", command=self._discover)
        self.discover_button.grid(row=3, column=0, sticky="w", pady=(6, 0))
        self.stream_button = ttk.Button(rig, text="Start cameras", command=self._toggle_stream,
                                        style="Primary.TButton")
        self.stream_button.grid(row=3, column=1, sticky="e", pady=(6, 0))
        self.depth_button = ttk.Button(rig, text="Show depth", command=self._toggle_depth)
        self.depth_button.grid(row=4, column=1, sticky="e", pady=(6, 0))

        board = ttk.LabelFrame(settings, text="2  Printed board", padding=10)
        board.grid(row=0, column=1, sticky="nsew")
        board.columnconfigure(1, weight=1)
        board.columnconfigure(3, weight=1)
        kind_box = self._field(board, "Type", self.kind, 0, values=("GridBoard", "ChArUco"))
        kind_box.bind("<<ComboboxSelected>>", self._board_type_changed)
        dictionary_box = self._field(board, "Dictionary", self.dictionary, 0, column=2,
                                     values=DICTIONARIES)
        cols_entry = self._field(board, "Columns", self.columns, 1)
        rows_entry = self._field(board, "Rows", self.rows, 1, column=2)
        marker_entry = self._field(board, "Marker side (mm)", self.marker, 2)
        gap_entry = self._field(board, self.spacing_label, self.spacing, 2, column=2)
        self.id_entry = self._field(board, "First ID (grid)", self.first_id, 3)
        self.legacy_checkbox = ttk.Checkbutton(board, text="Legacy ChArUco pattern",
                                                variable=self.legacy)
        self.legacy_checkbox.grid(row=3, column=2, columnspan=2, sticky="w", padx=(6, 0))
        ttk.Label(board, textvariable=self.board_hint, style="Muted.TLabel", wraplength=550).grid(
            row=4, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self.stream_widgets = [*self.camera_boxes, profile_box]
        self.board_boxes = [kind_box, dictionary_box]
        self.entry_widgets = [cols_entry, rows_entry, marker_entry, gap_entry]

        feeds = ttk.Frame(page)
        feeds.grid(row=2, column=0, sticky="nsew")
        feeds.rowconfigure(0, weight=1)
        self.previews = []
        self.preview_status = [tk.StringVar(value="Waiting for camera") for _ in range(2)]
        self.images = [None, None]
        for index, name in enumerate(("Camera A", "Camera B")):
            feeds.columnconfigure(index, weight=1, uniform="view")
            panel = ttk.LabelFrame(feeds, text=name, padding=7)
            panel.grid(row=0, column=index, sticky="nsew", padx=(0 if index == 0 else 5, 5 if index == 0 else 0))
            panel.columnconfigure(0, weight=1)
            panel.rowconfigure(0, weight=1)
            canvas = tk.Canvas(panel, background="#152a34", highlightthickness=0)
            canvas.grid(row=0, column=0, sticky="nsew")
            self.previews.append(canvas)
            ttk.Label(panel, textvariable=self.preview_status[index], style="Muted.TLabel").grid(
                row=1, column=0, sticky="w", pady=(4, 0))
            self._clear_preview(index)

        workflow = ttk.LabelFrame(page, text="3  Capture and calibrate", padding=10)
        workflow.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        workflow.columnconfigure(0, weight=1)
        actions = ttk.Frame(workflow)
        actions.grid(row=0, column=0, sticky="ew")
        self.capture = self._button(actions, "Capture pair", self._capture, primary=True)
        self.undo = self._button(actions, "Undo last", self._undo)
        self.solve = self._button(actions, "Calibrate", self._solve, primary=True)
        self.validate = self._button(actions, "Validate new pose", self._validate)
        self.set_workspace = self._button(actions, "Set table origin", self._set_workspace)
        self.save = self._button(actions, "Save JSON", self._save)
        ttk.Label(workflow, textvariable=self.summary).grid(row=1, column=0, sticky="w", pady=(6, 2))
        ttk.Label(workflow, textvariable=self.status, style="Muted.TLabel", wraplength=930).grid(
            row=2, column=0, sticky="w")

    @staticmethod
    def _field(parent, label, var, row, column=0, *, values=None, width=16):
        options = {"text": label} if isinstance(label, str) else {"textvariable": label}
        ttk.Label(parent, **options).grid(row=row, column=column, sticky="w",
                                           padx=(6 if column else 0, 7), pady=2)
        if values is None:
            widget = ttk.Entry(parent, textvariable=var, width=width)
        else:
            widget = ttk.Combobox(parent, textvariable=var, values=values, width=width, state="readonly")
        widget.grid(row=row, column=column + 1, sticky="ew", pady=2)
        return widget

    @staticmethod
    def _button(parent, label, command, primary=False):
        button = ttk.Button(parent, text=label, command=command,
                            style="Primary.TButton" if primary else "TButton")
        button.pack(side="left", padx=(0, 6))
        return button

    def _board_type_changed(self, _event=None):
        is_grid = self.kind.get() == "GridBoard"
        self.spacing_label.set("Gap (mm)" if is_grid else "Square side (mm)")
        self.board_hint.set(
            "Count markers per row and column. Measure the black marker border and the edge-to-edge gap."
            if is_grid else "Count checkerboard squares. Measure a full square and the black marker border separately."
        )
        self._refresh_controls()

    def _discover(self):
        try:
            if self.cameras is None:
                self.cameras = RealSenseCameras()
            self.devices = {f"{name} · {serial}": serial
                            for serial, name in sorted(self.cameras.devices().items())}
        except RuntimeError as exc:
            self.status.set(f"Could not enumerate RealSense devices. {exc}")
            return
        labels = list(self.devices)
        for index, box in enumerate(self.camera_boxes):
            box.configure(values=labels)
            if self.camera_labels[index].get() not in labels:
                self.camera_labels[index].set(labels[index] if index < len(labels) else "")
        if len(labels) < 2:
            self.status.set(f"Found {len(labels)} RealSense camera(s). Connect both, then select Refresh.")
        else:
            self.status.set("Choose the camera order and enter the printed board geometry.")
        self._refresh_controls()

    def _toggle_stream(self):
        if self.running:
            self._stop_stream()
            self.status.set("Streams stopped. You can still calibrate or save the current session.")
            return
        try:
            selected = tuple(self.devices.get(label.get()) for label in self.camera_labels)
            if None in selected or len(set(selected)) != 2:
                raise ValueError("Select two different RealSense cameras.")
            width, height, fps = PROFILES[self.profile.get()]
            settings = (selected, (width, height), fps)
            changed = self.session_settings != settings
            if changed and self.samples and not self._confirm_reset("Changing the camera or profile"):
                return
            self.cameras.start(selected, width, height, fps)
        except (ValueError, RuntimeError) as exc:
            self.status.set(str(exc))
            return
        if changed:
            self.samples.clear()
            self._invalidate_fit()
        self.session_settings = settings
        self.serials, self.image_size, self.fps = settings
        self._stream_started(depth=False)

    def _stream_started(self, *, depth):
        self.running = True
        self.show_depth = depth
        self.started_at = monotonic()
        self.latest.clear()
        self.last_pair_numbers = None
        kind = "depth" if depth else "RGB"
        for index, status in enumerate(self.preview_status):
            self._clear_preview(index)
            status.set(f"Waiting for {kind} frames")
        self.status.set(f"Waiting for both {kind} streams.")
        self._refresh_controls()

    def _toggle_depth(self):
        depth = not self.show_depth
        profile = DEPTH_PROFILE if depth else (*self.image_size, self.fps)
        try:
            self.cameras.start(self.serials, *profile, depth=depth)
        except RuntimeError as exc:
            self._stop_stream()
            if depth:
                self._toggle_stream()
                recovery = "RGB restarted." if self.running else self.status.get()
                self.status.set(f"Depth could not start. {exc} {recovery}")
            else:
                self.status.set(str(exc))
            return
        self._stream_started(depth=depth)

    def _confirm_reset(self, action):
        return messagebox.askokcancel(
            "New calibration session",
            f"{action} clears the captured pairs. Continue?",
            parent=self.root,
        )

    def _apply_board(self):
        if not self.marker.get().strip():
            self.status.set("Measure the outer black border of one code and enter Marker side (mm).")
            return False
        is_grid = self.kind.get() == "GridBoard"
        try:
            columns, rows = int(self.columns.get()), int(self.rows.get())
            marker, spacing = float(self.marker.get()), float(self.spacing.get())
            first_id = int(self.first_id.get()) if is_grid else 0
        except ValueError:
            self.status.set("Enter numeric board dimensions and, for GridBoard, the first ID.")
            return False
        try:
            spec = BoardSpec(self.kind.get(), self.dictionary.get(), columns, rows,
                             marker, spacing, first_id, self.legacy.get() and not is_grid)
            detector = self.detector if spec == self.spec else BoardDetector(spec)
        except (ValueError, cv.error) as exc:
            self.status.set(str(exc))
            return False
        if spec != self.spec:
            if self.samples and not self._confirm_reset("Changing the board"):
                return False
            self.samples.clear()
            self._invalidate_fit()
            self.latest.clear()
            self.spec, self.detector = spec, detector
        return True

    def _stop_stream(self):
        if self.cameras is not None:
            self.cameras.stop()
        self.running = False
        self.show_depth = False
        self.latest.clear()
        for index in range(2):
            self.preview_status[index].set("Stream stopped")
            self._clear_preview(index)
        self._refresh_controls()

    def _clear_preview(self, index):
        canvas = self.previews[index]
        canvas.delete("all")
        canvas.create_text(14, 14, anchor="nw", fill="#bfd1d8", text="No live image")
        self.images[index] = None

    def _tick(self):
        if self.running:
            try:
                had_both_frames = len(self.latest) == 2
                for serial, frame in self.cameras.poll():
                    observation = None
                    if self.show_depth:
                        preview = depth_preview(frame.image, frame.meters_per_unit)
                        detail = f"{DEPTH_NEAR_M:g}–{DEPTH_FAR_M:g} m · warm near, cool far"
                    elif self.detector:
                        observation = self.detector.detect(frame.image)
                        preview = observation.preview
                        detail = f"{observation.marker_count} markers  ·  {len(observation.points)} board corners"
                    else:
                        preview, detail = frame.image, "RGB live"
                    self.latest[serial] = (frame, observation)
                    index = self.serials.index(serial)
                    self._preview(index, preview)
                    self.preview_status[index].set(f"{serial}  ·  {detail}")
                if not had_both_frames and len(self.latest) == 2:
                    if self.show_depth:
                        self.status.set("Depth live. Black pixels have no depth reading. Select Show RGB to resume capture.")
                    elif self.detector:
                        self.status.set("Both RGB streams are live. Hold the board still in both views and capture a pair.")
                    else:
                        self.status.set("Both RGB streams are live. Enter the measured marker side and click Calibrate.")
                now = monotonic()
                for index, serial in enumerate(self.serials):
                    if serial in self.latest:
                        if now - self.latest[serial][0].received_at > 1:
                            self.preview_status[index].set(f"{serial}  ·  No fresh frames")
                    elif now - self.started_at > 3:
                        kind = "depth" if self.show_depth else "RGB"
                        self.preview_status[index].set(f"{serial}  ·  No {kind} frames. Try a direct USB connection.")
            except (RuntimeError, cv.error) as exc:
                self._stop_stream()
                self.status.set(f"Streaming stopped. {exc}")
        if self.future is not None and self.future.done():
            future, self.future = self.future, None
            try:
                self.fit = future.result()
            except (ValueError, cv.error, RuntimeError) as exc:
                self.status.set(f"Calibration failed. {exc}")
            else:
                self.status.set("Capture a new board pose for validation, or place the board flat to set the table origin.")
            self._refresh_controls()
        self.timer = self.root.after(80, self._tick)

    def _preview(self, index, bgr):
        canvas = self.previews[index]
        width, height = max(canvas.winfo_width(), 1), max(canvas.winfo_height(), 1)
        scale = min(width / bgr.shape[1], height / bgr.shape[0])
        image = cv.resize(bgr, (max(1, int(bgr.shape[1] * scale)), max(1, int(bgr.shape[0] * scale))),
                          interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)
        _, encoded = cv.imencode(".ppm", image)
        self.images[index] = tk.PhotoImage(data=encoded.tobytes(), format="PPM")
        canvas.delete("all")
        canvas.create_image(width / 2, height / 2, image=self.images[index])

    def _live_pair(self):
        if self.show_depth:
            raise ValueError("Select Show RGB before capturing a calibration pair.")
        if not self.running or not all(serial in self.latest for serial in self.serials):
            raise ValueError("Both cameras must show live frames.")
        (first_frame, first), (second_frame, second) = [self.latest[s] for s in self.serials]
        if first is None or second is None:
            raise ValueError("Click Calibrate to apply the board settings before capturing.")
        if monotonic() - min(first_frame.received_at, second_frame.received_at) > 0.5:
            raise ValueError("Waiting for a fresh frame from each camera.")
        if abs(first_frame.received_at - second_frame.received_at) > 0.2:
            raise ValueError("The frames arrived too far apart. Hold the board still and retry.")
        numbers = first_frame.number, second_frame.number
        if self.last_pair_numbers and any(
            number == last for number, last in zip(numbers, self.last_pair_numbers)
        ):
            raise ValueError("Wait for a new frame from both cameras.")
        return self.detector.pair(first, second), numbers

    def _capture(self):
        try:
            pair, numbers = self._live_pair()
            if any(similar_view(sample, pair, self.image_size) for sample in self.samples):
                raise ValueError("Move or tilt the board farther from previously captured poses.")
        except (ValueError, cv.error) as exc:
            self.status.set(str(exc))
            return
        self.samples.append(pair)
        self.last_pair_numbers = numbers
        self._invalidate_fit()
        self.status.set(f"Captured {len(pair.objects)} shared corners. Move or tilt the board for the next pair.")
        self._refresh_controls()

    def _undo(self):
        self.samples.pop()
        self._invalidate_fit()
        self.status.set("Removed the last calibration pair.")
        self._refresh_controls()

    def _invalidate_fit(self):
        self.fit = None
        self.validation_px = None
        self.workspace = None

    def _solve(self):
        if not self._apply_board():
            return
        if len(self.samples) < MIN_PAIRS:
            self.status.set(f"Board ready. Capture at least {MIN_PAIRS} different poses, then click Calibrate again.")
            self._refresh_controls()
            return
        self.future = self.executor.submit(fit_stereo, tuple(self.samples), self.image_size)
        self.status.set("Fitting individual RGB intrinsics and the camera-to-camera transform…")
        self._refresh_controls()

    def _validate(self):
        try:
            pair, numbers = self._live_pair()
            if any(similar_view(sample, pair, self.image_size) for sample in self.samples):
                raise ValueError("For validation, move the board to a pose you did not use for calibration.")
            estimate = board_pose(self.fit, pair)
        except (ValueError, cv.error) as exc:
            self.status.set(str(exc))
            return
        self.last_pair_numbers = numbers
        self.validation_px = estimate.right_rms_px
        self.status.set(f"New pose projected from camera A into B with {self.validation_px:.2f} px RMS error.")
        self._refresh_controls()

    def _set_workspace(self):
        try:
            pair, numbers = self._live_pair()
            self.workspace = board_pose(self.fit, pair)
        except (ValueError, cv.error) as exc:
            self.status.set(str(exc))
            return
        self.last_pair_numbers = numbers
        self.status.set(
            f"Table origin recorded. Board reprojection RMS A {self.workspace.left_rms_px:.2f} px, "
            f"B {self.workspace.right_rms_px:.2f} px."
        )
        self._refresh_controls()

    def _save(self):
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Save camera calibration", defaultextension=".json",
            initialdir=Path.cwd(), initialfile="camera_calibration.json",
            filetypes=[("JSON calibration", "*.json")],
        )
        if not path:
            return
        try:
            save_calibration(path, self.spec, self.serials, self.image_size, self.fps,
                             self.fit, self.validation_px, self.workspace)
        except (OSError, ValueError) as exc:
            self.status.set(f"Could not save calibration. {exc}")
        else:
            self.status.set(f"Saved calibration to {path}")

    def _refresh_controls(self):
        busy = self.future is not None
        editing = not self.running and not busy
        for widget in self.stream_widgets:
            widget.configure(state="readonly" if editing else "disabled")
        for widget in self.board_boxes:
            widget.configure(state="disabled" if busy else "readonly")
        for widget in self.entry_widgets:
            widget.configure(state="disabled" if busy else "normal")
        is_grid = self.kind.get() == "GridBoard"
        self.id_entry.configure(state="normal" if not busy and is_grid else "disabled")
        self.legacy_checkbox.configure(state="normal" if not busy and not is_grid else "disabled")
        self.discover_button.configure(state="normal" if editing else "disabled")
        self.stream_button.configure(text="Stop cameras" if self.running else "Start cameras",
                                     state="normal" if not busy and (self.running or len(self.devices) >= 2)
                                     else "disabled")
        self.depth_button.configure(text="Show RGB" if self.show_depth else "Show depth",
                                    state="normal" if self.running and not busy else "disabled")
        rgb_live = self.running and not self.show_depth
        available = [(self.capture, rgb_live and self.detector is not None), (self.undo, bool(self.samples)),
                     (self.solve, rgb_live or len(self.samples) >= MIN_PAIRS), (self.save, self.fit is not None),
                     (self.validate, rgb_live and self.fit is not None),
                     (self.set_workspace, rgb_live and self.fit is not None)]
        for button, enabled in available:
            button.configure(state="normal" if enabled and not busy else "disabled")
        summary = f"{len(self.samples)} pairs  ·  {MIN_PAIRS} minimum, aim for {TARGET_PAIRS}"
        if self.fit is not None:
            baseline = np.linalg.norm(self.fit.second_from_first[:3, 3]) * 1000
            summary += (f"  ·  RMS A {self.fit.first.rms_px:.2f} / B {self.fit.second.rms_px:.2f}"
                        f" / stereo {self.fit.rms_px:.2f} px  ·  Baseline {baseline:.1f} mm")
            if self.validation_px is not None:
                summary += f"  ·  Validation {self.validation_px:.2f} px"
            if self.workspace is not None:
                summary += "  ·  Table origin set"
        self.summary.set(summary)

    def _close(self):
        self.root.after_cancel(self.timer)
        if self.cameras is not None:
            self.cameras.stop()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    root = tk.Tk()
    CalibrationApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
