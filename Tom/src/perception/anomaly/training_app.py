"""Launch and monitor PatchCore training in a desktop window."""

import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
from time import monotonic
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

from perception.anomaly.train_patchcore import _validate_dataset


PROJECT = Path(__file__).resolve().parents[4]
DEFAULT_DATA = PROJECT / "data" / "anomaly" / "dataset1" / "patchcore_split"
DEFAULT_RESULTS = PROJECT / "data" / "anomaly" / "dataset1" / "results"
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class TrainingApp:
    def __init__(self, root):
        self.root = root
        self.process = None
        self.messages = queue.Queue()
        self.started_at = None
        self.stopping = False
        self.data = tk.StringVar(value=str(DEFAULT_DATA))
        self.results = tk.StringVar(value=str(DEFAULT_RESULTS))
        self.batch = tk.StringVar(value="4")
        self.status = tk.StringVar(value="Ready. Training runs in the Python environment used to start this app.")
        self.elapsed = tk.StringVar(value="")
        root.title("PatchCore training")
        root.geometry("1000x720")
        root.minsize(700, 480)
        root.protocol("WM_DELETE_WINDOW", self.close)

        frame = ttk.Frame(root, padding=14)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)
        ttk.Label(frame, text="PatchCore training", font=("Segoe UI", 16, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))
        for row, name, variable in ((1, "Dataset", self.data), (2, "Results", self.results)):
            ttk.Label(frame, text=name).grid(row=row, column=0, sticky="w", pady=4)
            ttk.Entry(frame, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=8)
            ttk.Button(frame, text="Browse…", command=lambda v=variable: self.browse(v)).grid(row=row, column=2)
        options = ttk.Frame(frame)
        options.grid(row=3, column=0, columnspan=3, sticky="w", pady=10)
        ttk.Label(options, text="Batch size:").pack(side="left")
        ttk.Entry(options, textvariable=self.batch, width=5).pack(side="left", padx=6)
        self.start_button = ttk.Button(options, text="Start training", command=self.start)
        self.start_button.pack(side="left", padx=8)
        self.stop_button = ttk.Button(options, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="left")
        ttk.Label(options, textvariable=self.elapsed).pack(side="left", padx=20)
        ttk.Label(frame, textvariable=self.status, wraplength=900).grid(row=4, column=0, columnspan=3, sticky="w")
        ttk.Label(frame, text="Training and evaluation output").grid(row=5, column=0, columnspan=3,
                                                                       sticky="w", pady=(12, 4))
        self.log = scrolledtext.ScrolledText(frame, wrap="word", state="disabled", font=("Consolas", 9))
        self.log.grid(row=6, column=0, columnspan=3, sticky="nsew")
        frame.rowconfigure(6, weight=1)
        ttk.Label(frame, text="Evaluation images are also split into validation and test by Anomalib.",
                  wraplength=900).grid(row=7, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self.root.after(100, self.poll)

    def browse(self, variable):
        chosen = filedialog.askdirectory(parent=self.root, initialdir=variable.get() or str(PROJECT))
        if chosen:
            variable.set(chosen)

    def start(self):
        if self.process is not None:
            return
        try:
            data = Path(self.data.get()).expanduser().resolve()
            results = Path(self.results.get()).expanduser().resolve()
            batch = int(self.batch.get())
            if batch < 1:
                raise ValueError("Batch size must be a positive integer.")
            _validate_dataset(data)
            results.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, "-u", str(Path(__file__).with_name("train_patchcore.py")),
                       "--data", str(data), "--results", str(results), "--batch-size", str(batch)]
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            self.process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                errors="replace", bufsize=1, env=env,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot start training", str(exc), parent=self.root)
            return
        self.stopping = False
        self.started_at = monotonic()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status.set("Training started. Initial model downloads can take time.")
        self._append(f"Starting with {sys.executable}\nDataset: {data}\nResults: {results}\n\n")
        threading.Thread(target=self._read_output, args=(self.process,), daemon=True).start()

    def _read_output(self, process):
        try:
            for line in process.stdout:
                self.messages.put(("output", ANSI.sub("", line)))
        finally:
            self.messages.put(("exit", process.wait()))

    def _append(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def poll(self):
        while True:
            try:
                kind, value = self.messages.get_nowait()
            except queue.Empty:
                break
            if kind == "output":
                self._append(value)
            else:
                self.process = None
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                status = ("Stopped. Partial results may remain." if self.stopping else
                          "Training and evaluation completed. See the output and results folder." if value == 0 else
                          f"Training failed (exit code {value}). See the output above.")
                self.status.set(status)
                self._append(f"\n{status}\n")
        if self.process is not None and self.started_at is not None:
            seconds = int(monotonic() - self.started_at)
            self.elapsed.set(f"Elapsed: {seconds // 60:02d}:{seconds % 60:02d}")
        self.root.after(100, self.poll)

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.stopping = True
            self.status.set("Stopping…")
            self.stop_button.configure(state="disabled")
            self.process.terminate()

    def close(self):
        if self.process is not None and self.process.poll() is None:
            if not messagebox.askyesno("Stop training?", "Closing this window will stop training. Continue?",
                                       parent=self.root):
                return
            self.stop()
        self.root.destroy()


def main():
    root = tk.Tk()
    TrainingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
