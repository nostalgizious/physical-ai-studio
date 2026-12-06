"""Label images as good or anomalous without changing the original photos."""

import json
import os
from pathlib import Path
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk, UnidentifiedImageError


DEFAULT_FOLDER = Path(__file__).resolve().parents[4] / "data" / "anomaly" / "dataset1" / "Projet"
LABEL_FILE = "anomaly_labels.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_dataset(folder):
    """Read images and previously saved labels from a single folder."""
    images = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                    key=lambda p: p.name.lower())
    if not images:
        raise ValueError("No images found in this folder.")
    label_path = folder / LABEL_FILE
    labels = {}
    if label_path.exists():
        data = json.loads(label_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("labels"), dict):
            raise ValueError(f"Unrecognized labels file: {label_path}")
        labels = data["labels"]
        if any(not isinstance(k, str) or v not in ("good", "anomaly") for k, v in labels.items()):
            raise ValueError(f"Invalid labels in {label_path}.")
    return images, labels


def save_labels(folder, labels):
    """Atomically update the labels file, preserving other labels on resume."""
    path = folder / LABEL_FILE
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, suffix=".tmp", delete=False) as f:
            temporary = Path(f.name)
            json.dump({"version": 1, "labels": labels}, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


class LabelApp:
    def __init__(self, root):
        self.root = root
        self.folder = None
        self.images = []
        self.labels = {}
        self.index = 0
        self.photo = None
        root.title("LEGO image labeling")
        root.geometry("1100x800")
        root.minsize(640, 480)

        top = ttk.Frame(root, padding=10)
        top.pack(fill="x")
        ttk.Button(top, text="Open image folder…", command=self.choose_folder).pack(side="left")
        self.folder_text = tk.StringVar(value="Choose a folder of images")
        ttk.Label(top, textvariable=self.folder_text).pack(side="left", padx=12)

        self.image_label = tk.Label(root, bg="#20242a", fg="white", text="Choose an image folder to begin.")
        self.image_label.pack(fill="both", expand=True, padx=10, pady=5)
        self.image_label.bind("<Configure>", self._on_resize)

        self.info = tk.StringVar(value="")
        ttk.Label(root, textvariable=self.info, font=("Segoe UI", 11)).pack(pady=5)
        controls = ttk.Frame(root, padding=5)
        controls.pack()
        ttk.Button(controls, text="← Previous", command=self.previous).pack(side="left", padx=5)
        ttk.Button(controls, text="Good  [G]", command=lambda: self.label("good")).pack(side="left", padx=5)
        ttk.Button(controls, text="Anomaly  [A]", command=lambda: self.label("anomaly")).pack(side="left", padx=5)
        ttk.Button(controls, text="Skip  [S]", command=self.next).pack(side="left", padx=5)
        ttk.Button(controls, text="Next →", command=self.next).pack(side="left", padx=5)
        self.progress = tk.StringVar(value="")
        ttk.Label(root, textvariable=self.progress).pack(pady=(4, 12))
        for key, action in (("g", lambda: self.label("good")), ("a", lambda: self.label("anomaly")),
                            ("s", self.next), ("<Left>", self.previous), ("<Right>", self.next)):
            root.bind(key, lambda _event, action=action: action())
        if DEFAULT_FOLDER.is_dir():
            self.open_folder(DEFAULT_FOLDER)

    def choose_folder(self):
        selected = filedialog.askdirectory(parent=self.root, title="Choose the folder containing your images")
        if selected:
            self.open_folder(Path(selected))

    def open_folder(self, folder):
        try:
            images, labels = load_dataset(folder)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not open dataset", str(exc), parent=self.root)
            return
        self.folder, self.images, self.labels = folder, images, labels
        self.index = next((i for i, p in enumerate(images) if p.name not in labels), 0)
        self.folder_text.set(str(folder))
        self.show_image()

    def show_image(self):
        if not self.images:
            return
        path = self.images[self.index]
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((max(1, self.image_label.winfo_width() - 8),
                                 max(1, self.image_label.winfo_height() - 8)), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(image)
            self.image_label.configure(image=self.photo, text="")
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            self.photo = None
            self.image_label.configure(image="", text=f"Could not open image:\n{exc}")
        label = self.labels.get(path.name, "not labeled")
        self.info.set(f"{self.index + 1} / {len(self.images)}    {path.name}    ·    {label}")
        counts = [sum(self.labels.get(p.name) == label for p in self.images) for label in ("good", "anomaly")]
        self.progress.set(f"Good: {counts[0]}    Anomaly: {counts[1]}    Remaining: {len(self.images) - sum(counts)}")

    def _on_resize(self, _event):
        if self.images:
            self.show_image()

    def label(self, value):
        if not self.images or self.photo is None:
            return
        updated = dict(self.labels)
        updated[self.images[self.index].name] = value
        try:
            save_labels(self.folder, updated)
        except OSError as exc:
            messagebox.showerror("Could not save label", str(exc), parent=self.root)
            return
        self.labels = updated
        remaining = next((i for i in range(self.index + 1, len(self.images))
                          if self.images[i].name not in self.labels), None)
        if remaining is None:
            remaining = next((i for i, p in enumerate(self.images) if p.name not in self.labels), None)
        if remaining is not None:
            self.index = remaining
        self.show_image()
        if remaining is None:
            messagebox.showinfo("Finished", "All images have been labeled. You can go back to review them.", parent=self.root)

    def previous(self):
        if self.images:
            self.index = max(0, self.index - 1)
            self.show_image()

    def next(self):
        if self.images:
            self.index = min(len(self.images) - 1, self.index + 1)
            self.show_image()


def main():
    root = tk.Tk()
    LabelApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
