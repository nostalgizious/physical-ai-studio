"""Review the visible condition of DUPLO bricks in wrist and side RGB photos."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from .rig_dataset import DEFAULT_ROOT


CAMERAS = ("wrist", "side")
CONDITION_ORDER = ("Defective", "Healthy", "Empty scene", "Brick on plate")
CHOICES = {
    "visible_defect": "Defect visible",
    "no_visible_defect": "No defect visible",
    "no_target": "No target visible",
    "uncertain": "Can't tell",
}


@dataclass(frozen=True)
class View:
    pose: str
    session: str
    camera: str
    color: str
    condition: str
    image: Path


def review_queue(folder: Path) -> list[View]:
    """List only the intended RGB views, with defective wrist photos first."""
    views = []
    for path in sorted((folder / "captures").glob("*/capture.json")):
        if path.parent.name.startswith("."):
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        for camera in CAMERAS:
            name = record["cameras"].get(camera, {}).get("rgb")
            if name:
                views.append(View(record["pose_id"], record["session"], camera, record["color"] or "",
                                  record["condition"], path.parent.relative_to(folder) / name))
    ranks = {name: rank for rank, name in enumerate(CONDITION_ORDER)}
    return sorted(views, key=lambda v: (ranks.get(v.condition, len(ranks)), CAMERAS.index(v.camera), v.pose))


class ViewReview:
    def __init__(self, root: tk.Tk, folder: Path, views: list[View]) -> None:
        self.root, self.folder, self.views = root, folder, views
        self.db = sqlite3.connect(folder / "view_labels.sqlite3")
        with self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS labels (
                rgb_path TEXT PRIMARY KEY, pose_id TEXT NOT NULL, session TEXT NOT NULL,
                camera TEXT NOT NULL, color TEXT, capture_condition TEXT NOT NULL, visible_label TEXT NOT NULL
            )""")
        self.labels = dict(self.db.execute("SELECT rgb_path, visible_label FROM labels"))
        self.groups = Counter((v.condition, v.camera) for v in views)
        self.keys = [v.image.as_posix() for v in views]
        self.index = next((i for i, key in enumerate(self.keys) if key not in self.labels), len(views))
        self.history: list[int] = []
        self.held: set[str] = set()
        self.source = self.photo = None
        self.zoom: tuple[int, int] | None = None
        root.title("DUPLO photo review")
        root.geometry("1080x760")
        root.minsize(780, 560)
        body = ttk.Frame(root, padding=14)
        body.pack(fill="both", expand=True)
        self.title = ttk.Label(body, font=("Segoe UI", 18, "bold"))
        self.title.pack(anchor="w")
        self.detail = ttk.Label(body)
        self.detail.pack(anchor="w", pady=(2, 8))
        self.canvas = tk.Canvas(body, bg="#182922", highlightthickness=0, width=720, height=320)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.draw)
        self.canvas.bind("<Button-1>", self.toggle_zoom)
        self.hint = ttk.Label(body)
        self.hint.pack(anchor="w", pady=(7, 5))
        actions = ttk.Frame(body)
        actions.pack(fill="x")
        self.buttons = {}
        for column, (value, name) in enumerate(CHOICES.items()):
            key = str(column + 1)
            btn = ttk.Button(actions, text=f"{key}   {name}", command=lambda v=value: self.classify(v))
            btn.grid(row=0, column=column, sticky="ew", padx=3, ipady=5)
            actions.columnconfigure(column, weight=1, uniform="choice")
            self.buttons[value] = btn
            root.bind(f"<KeyPress-{key}>", lambda e, v=value: self.keypress(e, v))
            root.bind(f"<KeyRelease-{key}>", lambda e: self.held.discard(e.keysym))
        footer = ttk.Frame(body)
        footer.pack(fill="x", pady=(10, 0))
        self.back_button = ttk.Button(footer, text="← Back", command=self.back)
        self.back_button.pack(side="left")
        self.skip_button = ttk.Button(footer, text="Skip →", command=self.skip)
        self.skip_button.pack(side="left", padx=5)
        self.progress = ttk.Label(footer)
        self.progress.pack(side="right")
        root.bind("<Left>", lambda _: self.back())
        root.bind("<Right>", lambda _: self.skip())
        root.bind("<FocusOut>", lambda _: self.held.clear())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.show()

    def show(self) -> None:
        total = len(self.views)
        reviewed = sum(k in self.labels for k in self.keys)
        self.progress.configure(text=f"{reviewed} / {total} reviewed")
        self.back_button.configure(state="normal" if self.history or self.index else "disabled")
        self.zoom = None
        self.source = None
        if self.index == total:
            self.title.configure(text="Review complete")
            self.detail.configure(text="Wrist and Side RGB photos")
            self.hint.configure(text=f"Labels saved in {self.folder / 'view_labels.sqlite3'}")
            self.skip_button.configure(state="disabled")
        else:
            v = self.views[self.index]
            group = (v.condition, v.camera)
            position = 1 + sum((p.condition, p.camera) == group for p in self.views[:self.index])
            self.title.configure(text=f"{v.camera.capitalize()} camera   ·   {v.condition} captures   ·   {position} of {self.groups[group]}")
            subject = f"{v.color.lower()} target brick" if v.color else "target brick"
            self.detail.configure(text=f"Judge the {subject} in this photo.   ·   {v.pose}")
            try:
                with Image.open(self.folder / v.image) as im:
                    self.source = im.convert("RGB")
                current = CHOICES.get(self.labels.get(self.keys[self.index]), "Awaiting your label")
                self.hint.configure(text=f"{current}   ·   Click the brick for a full-resolution view. Click again to fit.")
            except OSError as exc:
                self.hint.configure(text=f"Could not load this photo. Choose Can't tell or Skip.   {exc}")
            self.skip_button.configure(state="normal")
        for key, btn in self.buttons.items():
            allowed = self.index < total and (self.source is not None or key == "uncertain")
            btn.configure(state="normal" if allowed else "disabled")
        self.draw()

    def draw(self, event=None) -> None:
        self.canvas.delete("all")
        if self.source is None:
            self.photo = None
            return
        w, h = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        sw, sh = self.source.size
        if self.zoom is None:
            scale = min(w / sw, h / sh, 1.0)
            size = (max(1, round(sw * scale)), max(1, round(sh * scale)))
            image = self.source.resize(size, Image.Resampling.LANCZOS)
        else:
            cw, ch = min(w, sw), min(h, sh)
            x = min(max(0, self.zoom[0] - cw // 2), sw - cw)
            y = min(max(0, self.zoom[1] - ch // 2), sh - ch)
            image = self.source.crop((x, y, x + cw, y + ch))
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.create_image(w // 2, h // 2, image=self.photo)

    def toggle_zoom(self, event) -> None:
        if self.source is None or self.photo is None:
            return
        if self.zoom is None:
            w, h = self.photo.width(), self.photo.height()
            x = event.x - (self.canvas.winfo_width() - w) // 2
            y = event.y - (self.canvas.winfo_height() - h) // 2
            if not (0 <= x < w and 0 <= y < h):
                return
            self.zoom = (x * self.source.width // w, y * self.source.height // h)
        else:
            self.zoom = None
        self.draw()

    def keypress(self, event, value: str) -> None:
        if event.keysym not in self.held:
            self.held.add(event.keysym)
            self.classify(value)

    def classify(self, value: str) -> None:
        if self.index == len(self.views) or (self.source is None and value != "uncertain"):
            return
        v = self.views[self.index]
        key = self.keys[self.index]
        try:
            with self.db:
                self.db.execute("""INSERT INTO labels VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(rgb_path) DO UPDATE SET visible_label=excluded.visible_label""",
                                (key, v.pose, v.session, v.camera, v.color or None, v.condition, value))
        except sqlite3.Error as exc:
            messagebox.showerror("Could not save label", str(exc), parent=self.root)
            return
        self.labels[key] = value
        self.skip()

    def skip(self) -> None:
        if self.index == len(self.views):
            return
        total = len(self.views)
        for step in range(1, total + 1):
            i = (self.index + step) % total
            if self.keys[i] not in self.labels:
                break
        else:
            i = total
        if i != self.index:
            self.history.append(self.index)
            self.index = i
        self.show()

    def back(self) -> None:
        self.index = self.history.pop() if self.history else max(0, self.index - 1)
        self.show()

    def close(self) -> None:
        self.db.close()
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = tk.Tk()
    try:
        folder = args.dataset.resolve()
        views = review_queue(folder)
        if not views:
            raise ValueError(f"No wrist or side RGB captures found in {folder}")
        ViewReview(root, folder, views)
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        messagebox.showerror("Cannot open DUPLO review", str(exc), parent=root)
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
