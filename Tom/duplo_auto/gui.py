"""Desktop viewer for automatic DUPLO segmentation and Anomalib inspection."""

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import cv2 as cv
from PIL import Image, ImageTk

from .pipeline import DATA, MODEL, WEIGHTS
from .stream import Stream

BG, WHITE, INK, MUTED = "#f2f4f1", "#ffffff", "#192c27", "#50615a"
DARK, LINE, GREEN, RED, AMBER = "#1c1f24", "#d6ded8", "#176449", "#b32d36", "#875300"
SAMPLE_VIDEO = Path.home() / "Downloads/data/20261205_180609/Innomaker_Innomaker-U20CAM-1080p-S1_SN0001.mp4"


def label(parent, text: str, size: int, *, color: str = INK, bg: str = BG, bold: bool = False) -> tk.Label:
    return tk.Label(
        parent,
        text=text,
        font=("Segoe UI", size, "bold" if bold else "normal"),
        fg=color,
        bg=bg,
        anchor="w",
        borderwidth=0,
    )


def button(parent, text: str, command, primary: bool = False) -> tk.Button:
    return tk.Button(
        parent,
        text=text,
        command=command,
        font=("Segoe UI", 10, "bold"),
        bg=INK if primary else WHITE,
        fg=WHITE if primary else INK,
        relief="flat",
        activebackground=GREEN if primary else LINE,
        activeforeground=WHITE if primary else INK,
        cursor="hand2",
        padx=12,
        pady=5,
        borderwidth=0,
    )


def photo(bgr, size: tuple[int, int]) -> ImageTk.PhotoImage:
    im = Image.fromarray(cv.cvtColor(bgr, cv.COLOR_BGR2RGB))
    im.thumbnail((max(1, size[0]), max(1, size[1])), Image.Resampling.BILINEAR)
    return ImageTk.PhotoImage(im)


class Viewer:
    def __init__(self, root: tk.Tk, detector: Path, model: Path):
        self.root = root
        root.title("DUPLO Inspector")
        root.configure(bg=BG)
        root.geometry(f"{min(1240, root.winfo_screenwidth() - 64)}x{min(780, root.winfo_screenheight() - 100)}")
        root.minsize(830, 530)
        self.stream = Stream(detector, model)
        self.last_result = None
        self.last_size = None
        self.images = []
        self.source = ""
        self.cards = []

        header = tk.Frame(root, bg=BG, padx=20, pady=14)
        header.pack(fill="x")
        label(header, "DUPLO Inspector", 21, bold=True).pack(side="left")
        button(header, "Start camera", self.camera, True).pack(side="right", padx=(6, 0))
        self.camera_id = ttk.Combobox(header, values=("0", "1", "2", "3"), width=5)
        self.camera_id.set("0")
        self.camera_id.pack(side="right", padx=(3, 0))
        label(header, "Camera", 10, color=MUTED).pack(side="right", padx=(14, 2))
        button(header, "Open file…", self.choose).pack(side="right", padx=4)
        if SAMPLE_VIDEO.is_file():
            button(header, "Rig recording", lambda: self.open(SAMPLE_VIDEO)).pack(side="right", padx=4)

        status = tk.Frame(root, bg=WHITE, padx=15, pady=8, highlightbackground=LINE, highlightthickness=1)
        status.pack(fill="x", padx=20, pady=(0, 12))
        self.dot = label(status, "●", 19, color=MUTED, bg=WHITE)
        self.dot.pack(side="left")
        self.verdict = label(status, "Loading models…", 16, bg=WHITE, bold=True)
        self.verdict.pack(side="left", padx=(8, 0))
        self.count = label(status, "DUPLOs detected   —", 13, bg=WHITE, bold=True)
        self.count.pack(side="right")

        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=20)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=0, minsize=338)
        body.rowconfigure(1, weight=1)
        label(body, "Camera view", 13, bold=True).grid(row=0, column=0, sticky="w", pady=(0, 7))
        label(body, "Brick inspection", 13, bold=True).grid(row=0, column=1, sticky="w", padx=(14, 0), pady=(0, 7))
        self.scene = tk.Canvas(body, bg=DARK, highlightthickness=0, width=350, height=240)
        self.scene.grid(row=1, column=0, sticky="nsew")
        self.scene_id = self.scene.create_image(0, 0, anchor="center")
        self.rail = tk.Canvas(body, bg=WHITE, highlightthickness=1, highlightbackground=LINE, width=335, height=220)
        self.rail.grid(row=1, column=1, padx=(12, 0), sticky="nsew")
        self.inner = tk.Frame(self.rail, bg=WHITE, padx=8, pady=6)
        self.window = self.rail.create_window(0, 0, window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda _: self.rail.configure(scrollregion=self.rail.bbox("all")))
        self.rail.bind("<Configure>", lambda e: self.rail.itemconfigure(self.window, width=e.width - 2))
        self.scroll = ttk.Scrollbar(body, orient="vertical", command=self.rail.yview)
        self.rail.configure(yscrollcommand=self.scroll.set)
        self.scroll.grid(row=1, column=2, sticky="ns")
        self.empty = label(self.inner, "Waiting for an image", 11, color=MUTED, bg=WHITE)
        self.empty.pack(anchor="nw", pady=8)
        self.details = label(root, "", 10, color=MUTED)
        self.details.pack(fill="x", padx=20, pady=(8, 12))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.timer = root.after(40, self.refresh)

    def choose(self) -> None:
        path = filedialog.askopenfilename(
            title="Open a photo or color recording",
            filetypes=[
                (
                    "Images and videos",
                    "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp *.mp4 *.mkv *.avi *.mov *.webm *.m4v",
                ),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.open(Path(path))

    def camera(self) -> None:
        value = self.camera_id.get().strip()
        if value.isdigit():
            self.open(int(value))
        elif value.startswith("D415/") and value[5:].isdigit():
            self.open(value)
        else:
            self.details.configure(text="Enter a camera index such as 0, or D415/ followed by its serial.")

    def open(self, source) -> None:
        self.source = source.name if isinstance(source, Path) else f"Camera {source}"
        self.stream.open(source)
        self.last_result = None
        self.scene.itemconfigure(self.scene_id, image="")
        self.show_empty("Waiting for an image")
        self.state("Opening source", None)
        self.details.configure(text=self.source)

    def state(self, status: str, count: int | None) -> None:
        color = {
            "Anomaly detected": RED,
            "No anomaly seen": GREEN,
            "Closer view needed": AMBER,
            "Inspection unavailable": RED,
        }.get(status, MUTED)
        self.dot.configure(fg=color)
        self.verdict.configure(text=status, fg=color)
        self.count.configure(text=f"DUPLOs detected   {count if count is not None else '—'}")

    def show_empty(self, text: str) -> None:
        for card in self.cards:
            card[0].destroy()
        self.cards.clear()
        self.empty.configure(text=text)
        self.empty.pack(anchor="nw", pady=8)
        self.rail.yview_moveto(0)

    def tile_cards(self, tiles: list) -> None:
        if not tiles:
            self.show_empty("No foreground to inspect")
            return
        self.empty.pack_forget()
        while len(self.cards) > len(tiles):
            self.cards.pop()[0].destroy()
        while len(self.cards) < len(tiles):
            box = tk.Frame(self.inner, bg=WHITE, pady=4)
            box.pack(fill="x", pady=(0, 8))
            title = label(box, "", 12, bold=True, bg=WHITE)
            title.pack(fill="x")
            axis = tk.Frame(box, bg=WHITE)
            axis.pack(fill="x")
            for caption in ("Isolated RGB", "Anomaly heatmap"):
                label(axis, caption, 9, bg=WHITE, color=MUTED).pack(side="left", expand=True)
            surface = tk.Label(box, bg=DARK, borderwidth=0)
            surface.pack(fill="x", pady=(3, 0))
            self.cards.append((box, title, surface))
        for (_, title, surface), tile in zip(self.cards, tiles, strict=True):
            title.configure(text=tile.caption, fg={"Normal": GREEN, "Anomaly": RED}.get(tile.status, AMBER))
            bitmap = photo(tile.pair, (max(280, self.rail.winfo_width() - 20), 140))
            surface.configure(image=bitmap)
            self.images.append(bitmap)

    def refresh(self) -> None:
        with self.stream.lock:
            result, info, error = self.stream.result, self.stream.info, self.stream.error
        size = (self.scene.winfo_width(), self.scene.winfo_height())
        if error:
            self.state("Inspection unavailable", None)
            self.scene.itemconfigure(self.scene_id, image="")
            self.show_empty("Inspection unavailable")
            self.details.configure(text=error)
        elif result is not None:
            if result is not self.last_result or self.last_size != size:
                index, status, count, threshold, scene, tiles, elapsed = result
                self.images = [photo(scene, size)]
                self.scene.coords(self.scene_id, size[0] // 2, size[1] // 2)
                self.scene.itemconfigure(self.scene_id, image=self.images[0])
                self.state(status, count)
                self.tile_cards(tiles)
                self.last_result, self.last_size = result, size
            index, _, _, threshold, _, _, elapsed = result
            source = f"{self.source}   ·   End of recording" if info == "End of recording" else self.source
            self.details.configure(
                text=f"{source}   ·   Frame {index}   ·   Anomaly threshold {threshold:.1f}   ·   Inspection {elapsed * 1000:.0f} ms"
            )
        self.timer = self.root.after(60, self.refresh)

    def close(self) -> None:
        self.stream.close()
        self.root.after_cancel(self.timer)
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--file", type=Path)
    source.add_argument("--camera", help="Windows camera index or D415/SERIAL")
    parser.add_argument("--detector", type=Path, default=WEIGHTS)
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    root = tk.Tk()
    viewer = Viewer(root, args.detector, args.model)
    if args.camera is not None:
        viewer.camera_id.set(args.camera)
        viewer.camera()
    else:
        path = args.file or next(iter(sorted((DATA / "patchcore_split/test/defect").glob("*.jpg"))), None)
        if path:
            viewer.open(path)
    try:
        root.mainloop()
    finally:
        viewer.stream.close()
        viewer.stream.wait()


if __name__ == "__main__":
    main()
