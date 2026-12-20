"""ImageForge graphical interface (Tkinter + Enlighten UI).

The interface only displays state and collects settings. Runs execute in a
background thread through the same ``Orchestrator`` the command line uses;
events reach the interface through a queue polled on the Tk main loop, so no
Tk call is ever made from a worker thread.
"""

from __future__ import annotations

import copy
import math
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import base64
import io

from . import sizes
from .config import display_names, load_config, validate_config
from .labels import short_gpu, short_model
from .orchestrator import (OUTCOME_TEXT, SEED_MAX, format_duration,
                           timing_summary)
from . import storage

try:  # pinned vendored copy (see imageforge/_vendor/enlighten_ui.toml)
    from ._vendor.enlighten_ui import AppearanceSettingsDialog, ThemeManager
except ImportError:  # pragma: no cover - fall back to an installed copy
    from enlighten_ui import AppearanceSettingsDialog, ThemeManager

APP_NAME = "ImageForge"
PREVIEW_SIZE = 380
LIVE_MAX_CHARS = 300_000
ROLE_TEXT = {"plan": "Planning the brief",
             "evaluate": "Evaluating attempt {it}",
             "compare": "Comparing attempt {it} with the best image",
             "refine": "Choosing the next step"}
START_IMAGE_TYPES = [("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.tif "
                                "*.tiff"), ("All files", "*")]
STATUS_INTERVAL_MS = 15000


class StopSlider(ttk.Frame):
    """A slider that snaps to labelled stops (e.g. Fast/Standard/High)."""

    def __init__(self, parent, title: str, stops: list[tuple[str, str]],
                 value: str, command, length: int = 118):
        super().__init__(parent)
        self.values = [v for v, _ in stops]
        self.command = command
        self._index = self.values.index(value) if value in self.values else 0
        self.title = ttk.Label(self, text=title, style="Small.TLabel")
        self.title.grid(row=0, column=0, columnspan=len(stops), sticky="w")
        self.var = tk.DoubleVar(value=self._index)
        self.scale = ttk.Scale(self, from_=0, to=len(stops) - 1,
                               orient="horizontal", length=length,
                               variable=self.var, command=self._moved)
        self.scale.grid(row=1, column=0, columnspan=len(stops), sticky="ew")
        self.labels = []
        for i, (_, text) in enumerate(stops):
            anchor = "w" if i == 0 else "e" if i == len(stops) - 1 else ""
            lbl = ttk.Label(self, text=text, style="SmallMuted.TLabel",
                            cursor="hand2")
            lbl.grid(row=2, column=i, sticky=anchor)
            lbl.bind("<Button-1>", lambda _e, i=i: self._select(i))
            self.columnconfigure(i, weight=1)
            self.labels.append(lbl)
        self._enabled = True
        self._highlight()

    def _moved(self, value) -> None:
        self._select(int(round(float(value))))

    def _select(self, index: int) -> None:
        if not self._enabled:
            return
        if abs(self.var.get() - index) > 1e-6:
            self.var.set(index)
        if index != self._index:
            self._index = index
            self._highlight()
            self.command()

    def _highlight(self) -> None:
        for i, lbl in enumerate(self.labels):
            lbl.configure(style="Small.TLabel" if i == self._index and
                          self._enabled else "SmallMuted.TLabel")

    def get(self) -> str:
        return self.values[self._index]

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        self.scale.state(["!disabled"] if enabled else ["disabled"])
        self._highlight()


class ImageForgeTheme(ThemeManager):
    """Enlighten theme that also restyles widgets ttk does not cover."""

    def __init__(self, root, on_apply):
        self._on_apply = on_apply
        super().__init__(root, app_name=APP_NAME)

    def apply(self) -> None:
        super().apply()
        self._on_apply()


class ImageForgeApp:
    def __init__(self, root: tk.Tk, cfg: dict):
        self.root = root
        self.cfg = cfg
        self.events: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self.worker: threading.Thread | None = None
        self.run_dir: str | None = None
        self.run_started = 0.0
        self.candidates: dict[int, dict] = {}
        self.best_iteration: int | None = None
        self.max_iterations = cfg["loop"]["max_iterations"]
        self._photos: dict[str, tk.PhotoImage] = {}
        self.names = display_names(cfg)
        self.start_image_path: str | None = None
        self._start_image_size: tuple[int, int] | None = None
        self._step_label = ""
        self._step_started = 0.0
        self._step_tokens = 0
        self._step_tps = 0.0
        self._live_at_end = True
        self._texts: list[tk.Text] = []

        root.title("ImageForge")
        width = min(1400, root.winfo_screenwidth() - 60)
        height = min(940, root.winfo_screenheight() - 80)
        root.geometry(f"{width}x{height}")
        root.minsize(1100, 720)
        self.theme = ImageForgeTheme(root, self._restyle)
        self._build()
        self.theme.apply()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.after(100, self._poll_events)
        self._plan_lines: list = []
        root.after(300, self._status_loop)
        root.after(1000, self._tick)

    # ============================================================ layout

    def _build(self) -> None:
        outer = ttk.Frame(self.root, padding=(20, 16, 20, 12))
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(1, weight=1)
        outer.rowconfigure(1, weight=1)

        header = ttk.Frame(outer)
        header.grid(row=0, column=0, columnspan=2, sticky="ew",
                    pady=(0, 12))
        ttk.Label(header, text="ImageForge",
                  style="HeadingLarge.TLabel").pack(side="left")
        ttk.Label(header, text="  Autonomous local image generation, "
                               "evaluation and refinement",
                  style="Muted.TLabel").pack(side="left", pady=(6, 0))
        ttk.Button(header, text="Appearance…", style="Secondary.TButton",
                   command=lambda: AppearanceSettingsDialog(
                       self.root, self.theme)).pack(side="right")
        ttk.Button(header, text="Storage…", style="Secondary.TButton",
                   command=lambda: StorageDialog(self.root, self)
                   ).pack(side="right", padx=8)
        self.settings_btn = ttk.Button(header, text="Settings…",
                                       style="Secondary.TButton",
                                       command=self.open_setup)
        self.settings_btn.pack(side="right")

        self._build_controls(outer)
        self._build_main(outer)

    def _build_controls(self, parent) -> None:
        col = ttk.Frame(parent, width=380)
        col.grid(row=1, column=0, sticky="nsw", padx=(0, 20))
        col.columnconfigure(0, weight=1)

        head = ttk.Frame(col)
        head.grid(sticky="ew")
        ttk.Label(head, text="Creative brief",
                  style="Subheading.TLabel").pack(side="left")
        ttk.Button(head, text="Load brief…", style="Secondary.TButton",
                   command=self._load_brief).pack(side="right")
        self.brief_text = self._text(col, height=5)
        self.brief_text.grid(sticky="ew", pady=(4, 10))

        ttk.Label(col, text="Acceptance criteria (optional)",
                  style="Subheading.TLabel").grid(sticky="w")
        ttk.Label(col, text="One per line. Leave blank and the model will "
                            "propose criteria from the brief.",
                  style="Muted.TLabel", wraplength=360).grid(sticky="w")
        self.criteria_text = self._text(col, height=3)
        self.criteria_text.grid(sticky="ew", pady=(4, 10))

        # Image size: three snapping sliders.
        gen = self.cfg["generation"]
        ttk.Label(col, text="Image size", style="Subheading.TLabel").grid(
            sticky="w")
        sliders = ttk.Frame(col)
        sliders.grid(sticky="ew", pady=(2, 0))
        self.quality_slider = StopSlider(
            sliders, "Quality", [(q, sizes.QUALITY_LABELS[q])
                                 for q in sizes.QUALITIES],
            gen["quality"], self._size_changed)
        self.aspect_slider = StopSlider(
            sliders, "Aspect ratio", [(a, a) for a in sizes.ASPECTS],
            gen["aspect"], self._size_changed)
        self.orient_slider = StopSlider(
            sliders, "Orientation",
            [(o, sizes.ORIENTATION_LABELS[o]) for o in sizes.ORIENTATIONS],
            gen["orientation"], self._size_changed, length=96)
        for i, sl in enumerate((self.quality_slider, self.aspect_slider,
                                self.orient_slider)):
            sl.grid(row=0, column=i, sticky="w", padx=(0, 14 if i < 2 else 0))
        self.size_var = tk.StringVar()
        ttk.Label(col, textvariable=self.size_var, style="Muted.TLabel",
                  wraplength=360).grid(sticky="w", pady=(2, 10))

        grid = ttk.Frame(col)
        grid.grid(sticky="ew", pady=(0, 8))
        loop = self.cfg["loop"]
        self.iter_var = tk.IntVar(value=loop["max_iterations"])
        self.score_var = tk.DoubleVar(value=loop["accept_score"])
        self.seed_var = tk.StringVar(
            value="" if gen["seed"] is None else str(gen["seed"]))
        pairs = [
            ("Iterations", ttk.Spinbox(grid, from_=1, to=10, increment=1,
                                       width=5, textvariable=self.iter_var)),
            ("Accept at", ttk.Spinbox(grid, from_=5.0, to=10.0,
                                      increment=0.5, width=5,
                                      textvariable=self.score_var)),
        ]
        for c, (label, widget) in enumerate(pairs):
            ttk.Label(grid, text=label).grid(row=0, column=2 * c, sticky="w",
                                             pady=3, padx=(0 if c == 0 else
                                                           14, 8))
            widget.grid(row=0, column=2 * c + 1, sticky="w", pady=3)
        # A slider rather than a drop-down: drop-down lists are separate
        # popup windows that some Wayland desktops (e.g. COSMIC) place at
        # the top-left of the screen instead of under the control.
        seed_row = ttk.Frame(col)
        seed_row.grid(sticky="ew", pady=(0, 8))
        self.seed_mode_slider = StopSlider(
            seed_row, "Seed mode", [("unique", "Unique"), ("fixed", "Fixed"),
                                    ("reuse_best", "Reuse best")],
            gen["seed_mode"], lambda: None, length=170)
        self.seed_mode_slider.pack(side="left")
        seed_box = ttk.Frame(seed_row)
        seed_box.pack(side="left", padx=(18, 0), anchor="s")
        ttk.Label(seed_box, text="Seed (optional)",
                  style="Small.TLabel").pack(anchor="w")
        seed_entry = ttk.Entry(seed_box, width=13,
                               textvariable=self.seed_var)
        seed_entry.pack(anchor="w", pady=(2, 0))
        self._settings_widgets = [w for _, w in pairs] + [seed_entry]

        buttons = ttk.Frame(col)
        buttons.grid(sticky="ew", pady=(4, 8))
        self.start_btn = ttk.Button(buttons, text="Start",
                                    style="Primary.TButton",
                                    command=self.start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(buttons, text="Stop",
                                   style="Danger.TButton",
                                   command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=8)
        self.open_btn = ttk.Button(buttons, text="Open run folder",
                                   style="Secondary.TButton",
                                   command=self._open_run_dir,
                                   state="disabled")
        self.open_btn.pack(side="left")
        self.keep_var = tk.BooleanVar(value=False)
        self.keep_check = ttk.Checkbutton(
            col, text="Keep this run (never cleaned up)",
            variable=self.keep_var, command=self._toggle_keep,
            state="disabled")
        self.keep_check.grid(sticky="w", pady=(0, 10))

        head = ttk.Frame(col)
        head.grid(sticky="ew")
        ttk.Label(head, text="Workers", style="Subheading.TLabel").pack(
            side="left")
        ttk.Button(head, text="Refresh", style="Secondary.TButton",
                   command=self.refresh_status).pack(side="right")
        card = ttk.Frame(col, style="Card.TFrame", padding=10)
        card.grid(sticky="ew", pady=(4, 4))
        card.columnconfigure(1, weight=1)
        self.comfy_status = tk.StringVar(value="Checking…")
        self.llama_status = tk.StringVar(value="Checking…")
        self.comfy_title = tk.StringVar()
        self.llama_title = tk.StringVar()
        self._update_worker_titles()
        for r, (title, var) in enumerate((
                (self.comfy_title, self.comfy_status),
                (self.llama_title, self.llama_status))):
            ttk.Label(card, textvariable=title,
                      style="SurfaceSubheading.TLabel"
                      ).grid(row=2 * r, column=0, sticky="w")
            ttk.Label(card, textvariable=var, style="SurfaceMuted.TLabel",
                      wraplength=340).grid(row=2 * r + 1, column=0,
                                           sticky="w", pady=(0, 4))
        self._size_changed()

    def _build_main(self, parent) -> None:
        main = ttk.Frame(parent)
        main.grid(row=1, column=1, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(2, weight=1)

        bar = ttk.Frame(main)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        self.phase_var = tk.StringVar(value="Idle")
        self.iter_label_var = tk.StringVar(value="")
        self.elapsed_var = tk.StringVar(value="")
        ttk.Label(bar, textvariable=self.phase_var,
                  style="Heading.TLabel").pack(side="left")
        ttk.Label(bar, textvariable=self.elapsed_var,
                  style="Muted.TLabel").pack(side="right")
        ttk.Label(bar, textvariable=self.iter_label_var,
                  style="Subheading.TLabel").pack(side="right", padx=16)

        # Status strip: iteration segments, current step, activity bar.
        strip = ttk.Frame(main)
        strip.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self.segments = tk.Canvas(strip, height=12, width=150,
                                  highlightthickness=0, borderwidth=0)
        self.segments.pack(side="left", padx=(0, 12))
        self.activity_var = tk.StringVar(value="")
        ttk.Label(strip, textvariable=self.activity_var,
                  style="Muted.TLabel").pack(side="left")
        self.activity_bar = ttk.Progressbar(strip, mode="indeterminate",
                                            length=180)
        self.activity_bar.pack(side="right")

        images = ttk.Frame(main)
        images.grid(row=2, column=0, sticky="ew")
        self.current_view = self._image_panel(images, "Current candidate", 0,
                                              loader=True)
        self.best_view = self._image_panel(images, "Best candidate", 1)

        self.notebook = ttk.Notebook(main)
        self.notebook.grid(row=3, column=0, sticky="nsew", pady=(12, 0))
        main.rowconfigure(2, weight=0)
        main.rowconfigure(3, weight=1)
        self._build_progress_tab()
        self.live_text = self._tab_text("Live")
        self.live_text.bind("<MouseWheel>", self._live_scrolled)
        self.live_text.bind("<Button-4>", self._live_scrolled)
        self.live_text.bind("<Button-5>", self._live_scrolled)
        self.eval_text = self._tab_text("Evaluation")
        self.prompt_text = self._tab_text("Prompt and plan")
        self.log_text = self._tab_text("Log")

        self.outcome_var = tk.StringVar(value="")
        self.outcome_label = ttk.Label(main, textvariable=self.outcome_var,
                                       style="Subheading.TLabel",
                                       wraplength=900)
        self.outcome_label.grid(row=4, column=0, sticky="w", pady=(10, 0))

    def _image_panel(self, parent, title: str, col: int,
                     loader: bool = False) -> dict:
        frame = ttk.Frame(parent, style="Card.TFrame", padding=10)
        frame.grid(row=0, column=col, sticky="nsew",
                   padx=(0, 12) if col == 0 else 0)
        parent.columnconfigure(col, weight=1)
        top = ttk.Frame(frame, style="Surface.TFrame")
        top.pack(fill="x")
        ttk.Label(top, text=title, style="SurfaceSubheading.TLabel"
                  ).pack(side="left")
        if loader:
            self.clear_image_btn = ttk.Button(
                top, text="Clear", style="SmallSecondary.TButton",
                command=self._clear_start_image, state="disabled")
            self.clear_image_btn.pack(side="right")
            self.load_image_btn = ttk.Button(
                top, text="Start from image…",
                style="SmallSecondary.TButton",
                command=self._load_start_image)
            self.load_image_btn.pack(side="right", padx=(0, 6))
        holder = tk.Frame(frame, width=PREVIEW_SIZE, height=PREVIEW_SIZE)
        holder.pack_propagate(False)
        holder.pack(pady=6)
        label = tk.Label(holder, text="No image yet", anchor="center")
        label.pack(fill="both", expand=True)
        caption = tk.StringVar(value="")
        ttk.Label(frame, textvariable=caption, style="SurfaceMuted.TLabel",
                  wraplength=PREVIEW_SIZE).pack(anchor="w")
        return {"label": label, "caption": caption, "holder": holder,
                "key": title}

    def _build_progress_tab(self) -> None:
        frame = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(frame, text="Progress")
        cols = [("attempt", "#", 36), ("iter", "Iteration", 72),
                ("op", "Operation", 82), ("seed", "Seed", 96),
                ("denoise", "Denoise", 66), ("gen", "Generate", 74),
                ("eval", "Evaluate", 74), ("score", "Score", 54),
                ("criteria", "Criteria", 66), ("verdict", "Verdict", 64),
                ("status", "Status", 300)]
        self.tree = ttk.Treeview(frame, columns=[c[0] for c in cols],
                                 show="headings", height=6,
                                 selectmode="browse")
        for key, text, width in cols:
            self.tree.heading(key, text=text)
            self.tree.column(key, width=width, stretch=key == "status",
                             anchor="w")
        sb = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

    def _tab_text(self, title: str) -> tk.Text:
        frame = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(frame, text=title)
        text = self._text(frame, height=10, readonly=True)
        sb = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=sb.set)
        text.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        return text

    def _text(self, parent, height: int, readonly=False) -> tk.Text:
        t = tk.Text(parent, height=height, width=44, wrap="word",
                    padx=8, pady=6, undo=not readonly)
        if readonly:
            t.configure(state="disabled")
        self._texts.append(t)
        return t

    # ============================================================ theme

    def _restyle(self) -> None:
        """Apply the Enlighten palette to classic Tk widgets and Treeview."""
        p, ty = self.theme.palette, self.theme.typography
        if p is None:
            return
        for t in self._texts:
            t.configure(background=p.surface, foreground=p.text,
                        insertbackground=p.text,
                        selectbackground=p.primary,
                        selectforeground=p.text_inverse,
                        highlightbackground=p.border,
                        highlightcolor=p.focus, highlightthickness=1,
                        borderwidth=0, relief="flat", font=ty.body)
            t.tag_configure("good", foreground=p.success)
            t.tag_configure("bad", foreground=p.danger)
            t.tag_configure("warn", foreground=p.warning)
            t.tag_configure("muted", foreground=p.text_muted)
            t.tag_configure("bold", font=ty.body_bold)
        for view in (getattr(self, "current_view", None),
                     getattr(self, "best_view", None)):
            if view:
                view["holder"].configure(background=p.surface_alt)
                view["label"].configure(background=p.surface_alt,
                                        foreground=p.text_muted,
                                        font=ty.body)
        st = self.theme.style
        st.configure("Treeview", background=p.surface,
                     fieldbackground=p.surface, foreground=p.text,
                     bordercolor=p.border, font=ty.body,
                     rowheight=round(ty.base_size * 2.6))
        st.map("Treeview", background=[("selected", p.primary)],
               foreground=[("selected", p.text_inverse)])
        st.configure("Treeview.Heading", background=p.surface_alt,
                     foreground=p.text, font=ty.body_bold,
                     bordercolor=p.border)
        st.map("Treeview.Heading", background=[("active", p.border)])
        if hasattr(self, "tree"):
            self.tree.tag_configure("best", foreground=p.success)
            self.tree.tag_configure("failed", foreground=p.danger)
            self.tree.tag_configure("duplicate", foreground=p.text_muted)
        # Small labels, compact buttons, sliders and the activity bar are
        # not covered by Enlighten UI's styles; derive them from its palette.
        st.configure("Small.TLabel", background=p.background,
                     foreground=p.text, font=ty.small_bold)
        st.configure("SmallMuted.TLabel", background=p.background,
                     foreground=p.text_muted, font=ty.small)
        st.configure("SmallSecondary.TButton", background=p.surface_alt,
                     foreground=p.text, font=ty.small_bold, padding=(8, 3),
                     borderwidth=1, relief="solid")
        st.map("SmallSecondary.TButton",
               background=[("disabled", p.disabled_bg),
                           ("pressed", p.border), ("active", p.surface)],
               foreground=[("disabled", p.disabled_fg),
                           ("!disabled", p.text)])
        st.configure("Horizontal.TScale", background=p.primary,
                     troughcolor=p.surface_alt, bordercolor=p.border,
                     lightcolor=p.primary, darkcolor=p.primary)
        st.map("Horizontal.TScale",
               background=[("disabled", p.disabled_bg),
                           ("active", p.primary_hover)],
               lightcolor=[("disabled", p.disabled_bg)],
               darkcolor=[("disabled", p.disabled_bg)])
        st.configure("TNotebook.Tab", focuscolor=p.surface)
        st.configure("Horizontal.TProgressbar", background=p.primary,
                     troughcolor=p.surface_alt, bordercolor=p.border,
                     lightcolor=p.primary, darkcolor=p.primary)
        if hasattr(self, "segments"):
            self.segments.configure(background=p.background)
            self._draw_segments()
        for sl in ("quality_slider", "aspect_slider", "orient_slider",
                   "seed_mode_slider"):
            if hasattr(self, sl):
                getattr(self, sl)._highlight()
        if hasattr(self, "outcome_label"):
            self._colour_outcome()

    def _colour_outcome(self, outcome: str | None = None) -> None:
        p = self.theme.palette
        outcome = outcome or getattr(self, "_last_outcome", None)
        self._last_outcome = outcome
        colour = p.text
        if outcome == "accepted":
            colour = p.success
        elif outcome in ("worker_unavailable", "model_unavailable",
                         "invalid_workflow", "error", "too_many_failures",
                         "duplicate_outputs", "invalid_input"):
            colour = p.danger
        elif outcome:
            colour = p.warning
        self.theme.style.configure("Outcome.TLabel", foreground=colour,
                                   background=p.background,
                                   font=self.theme.typography.subheading)
        self.outcome_label.configure(style="Outcome.TLabel")

    # ========================================================== actions

    def _load_brief(self) -> None:
        path = filedialog.askopenfilename(
            title="Load creative brief",
            filetypes=[("Text files", "*.txt *.md"), ("All files", "*")])
        if path:
            try:
                text = Path(path).read_text(encoding="utf-8")
            except OSError as exc:
                messagebox.showerror("ImageForge", f"Cannot read file:\n{exc}")
                return
            self.brief_text.delete("1.0", "end")
            self.brief_text.insert("1.0", text.strip())

    def _run_config(self) -> dict:
        cfg = copy.deepcopy(self.cfg)
        try:
            cfg["loop"]["max_iterations"] = int(self.iter_var.get())
            cfg["loop"]["accept_score"] = float(self.score_var.get())
        except (tk.TclError, ValueError) as exc:
            raise ValueError("Iterations and acceptance score must be "
                             "numbers.") from exc
        cfg["generation"]["seed_mode"] = self.seed_mode_slider.get()
        cfg["generation"]["quality"] = self.quality_slider.get()
        cfg["generation"]["aspect"] = self.aspect_slider.get()
        cfg["generation"]["orientation"] = self.orient_slider.get()
        seed = self.seed_var.get().strip()
        if seed:
            try:
                cfg["generation"]["seed"] = int(seed)
            except ValueError as exc:
                raise ValueError(f"Seed must be a whole number from 0 to "
                                 f"{SEED_MAX}.") from exc
        else:
            cfg["generation"]["seed"] = None
        validate_config(cfg)
        return cfg

    def start(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        brief = self.brief_text.get("1.0", "end").strip()
        if not brief:
            messagebox.showwarning("ImageForge", "Enter a creative brief "
                                                 "first.")
            return
        criteria = [ln.strip().lstrip("-*•").strip() for ln in
                    self.criteria_text.get("1.0", "end").splitlines()
                    if ln.strip()]
        try:
            cfg = self._run_config()
        except ValueError as exc:
            messagebox.showwarning("ImageForge", str(exc))
            return

        self._reset_view()
        self.max_iterations = cfg["loop"]["max_iterations"]
        self.cancel = threading.Event()
        self.run_started = time.monotonic()
        self._set_running(True)
        self.phase_var.set("Starting…")
        self._log(f"Starting run: up to {self.max_iterations} iterations, "
                  f"{self.size_var.get()}, seed mode "
                  f"{cfg['generation']['seed_mode']}.")
        start_image = self.start_image_path

        def work():
            from .runtime import build_orchestrator
            try:
                orch = build_orchestrator(cfg, on_event=self.events.put,
                                          cancel=self.cancel)
                orch.run(brief, criteria=criteria or None,
                         start_image=start_image)
            except Exception as exc:  # noqa: BLE001 - report, don't crash
                self.events.put({"type": "run_finished", "outcome": "error",
                                 "outcome_text": OUTCOME_TEXT["error"],
                                 "reason": str(exc)})
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def stop(self) -> None:
        self.cancel.set()
        self.phase_var.set("Stopping after the current step…")
        self.stop_btn.configure(state="disabled")

    def _set_running(self, running: bool) -> None:
        self.start_btn.configure(state="disabled" if running else "normal")
        self.stop_btn.configure(state="normal" if running else "disabled")
        self.settings_btn.configure(state="disabled" if running else "normal")
        for w in self._settings_widgets:
            w.configure(state="disabled" if running else "normal")
        self.seed_mode_slider.set_enabled(not running)
        self.load_image_btn.configure(state="disabled" if running
                                      else "normal")
        self.clear_image_btn.configure(
            state="normal" if not running and self.start_image_path
            else "disabled")
        self.quality_slider.set_enabled(not running)
        if running:
            self.aspect_slider.set_enabled(False)
            self.orient_slider.set_enabled(False)
        else:
            self._size_changed()

    def _open_run_dir(self) -> None:
        if not self.run_dir:
            return
        opener = {"darwin": "open", "win32": "explorer"}.get(sys.platform,
                                                             "xdg-open")
        try:
            subprocess.Popen([opener, self.run_dir])
        except OSError as exc:
            messagebox.showerror("ImageForge", f"Cannot open folder:\n{exc}")

    # ------------------------------------------------- size and start image

    def _size_changed(self) -> None:
        quality = self.quality_slider.get()
        if self._start_image_size:
            w0, h0 = self._start_image_size
            aspect, orient, (w, h) = sizes.nearest_preset(w0, h0, quality)
            crop = sizes.crop_fraction(w0, h0, w, h)
            self.aspect_slider.set_enabled(False)
            self.orient_slider.set_enabled(False)
            self.size_var.set(
                f"{sizes.describe(w, h)} · follows the starting image "
                f"({aspect} {orient if aspect != '1:1' else ''}"
                f"{', ' + format(crop * 100, '.0f') + '% cropped' if crop >= 0.005 else ''})"
                .replace(" )", ")"))
            return
        aspect = self.aspect_slider.get()
        busy = self.worker is not None and self.worker.is_alive()
        self.aspect_slider.set_enabled(not busy)
        self.orient_slider.set_enabled(aspect != "1:1" and not busy)
        w, h = sizes.preset_size(quality, aspect, self.orient_slider.get())
        self.size_var.set(sizes.describe(w, h))

    def _load_start_image(self) -> None:
        path = filedialog.askopenfilename(title="Choose a starting image",
                                          filetypes=START_IMAGE_TYPES)
        if not path:
            return
        try:
            photo, size = photo_from_file(path, PREVIEW_SIZE)
        except Exception as exc:  # noqa: BLE001 - report any decode problem
            messagebox.showerror("ImageForge", f"Cannot open the image:\n"
                                               f"{exc}")
            return
        self.start_image_path = path
        self._start_image_size = size
        self._photos["start"] = photo
        self.current_view["label"].configure(image=photo, text="")
        self.current_view["caption"].set(
            f"Starting image · {Path(path).name} · {size[0]} × {size[1]}")
        self.clear_image_btn.configure(state="normal")
        self._size_changed()

    def _clear_start_image(self) -> None:
        self.start_image_path = None
        self._start_image_size = None
        self._photos.pop("start", None)
        self.current_view["label"].configure(image="", text="No image yet")
        self.current_view["caption"].set("")
        self.clear_image_btn.configure(state="disabled")
        self._size_changed()

    # ------------------------------------------------------ live display

    def _live_scrolled(self, _event=None) -> None:
        self.root.after(50, self._update_live_follow)

    def _update_live_follow(self) -> None:
        self._live_at_end = self.live_text.yview()[1] >= 0.999

    def _live_append(self, text: str, tag: str | None = None) -> None:
        if not text:
            return
        w = self.live_text
        follow = self._live_at_end
        w.configure(state="normal")
        w.insert("end", text, (tag,) if tag else ())
        excess = int(w.count("1.0", "end", "chars")[0]) - LIVE_MAX_CHARS
        if excess > 0:
            w.delete("1.0", f"1.0 + {excess + 20000} chars")
        w.configure(state="disabled")
        if follow:
            w.see("end")

    def _set_step(self, label: str, *, model: bool = False) -> None:
        self._step_label = label
        self._step_started = time.monotonic()
        self._step_tokens = 0
        self._step_tps = 0.0
        self._step_model = model
        self.activity_bar.start(12)
        self._update_activity()

    def _update_activity(self) -> None:
        if not self._step_label:
            self.activity_var.set("")
            return
        text = (f"{self._step_label} · "
                f"{time.monotonic() - self._step_started:.0f} s")
        if getattr(self, "_step_model", False) and self._step_tokens:
            text += (f" · {self._step_tokens:,} tokens · "
                     f"{self._step_tps:.0f} tokens/s")
        self.activity_var.set(text)

    def _draw_segments(self) -> None:
        p = self.theme.palette
        c = self.segments
        c.delete("all")
        n = max(1, int(self.max_iterations))
        width = int(c.cget("width"))
        gap = 4
        seg = max(6, (width - gap * (n - 1)) // n)
        running = self.worker is not None and self.worker.is_alive()
        states = {}
        for row in self.candidates.values():
            slot = row.get("slot")
            if not isinstance(slot, int) or slot < 1 or row.get("tag") == \
                    "duplicate":
                continue
            states[slot] = row
        current = max(states) if states else 0
        for i in range(1, n + 1):
            row = states.get(i)
            if row is None:
                colour = p.surface_alt
            elif row.get("tag") == "failed":
                colour = p.danger
            elif i == current and running and row.get("status") in (
                    "generating", "evaluating"):
                colour = p.accent
            elif row.get("tag") == "best" or \
                    row.get("attempt") == self.best_iteration:
                colour = p.success
            else:
                colour = p.primary
            x = (i - 1) * (seg + gap)
            c.create_rectangle(x, 1, x + seg, 11, fill=colour, outline="")

    def _toggle_keep(self) -> None:
        if not self.run_dir:
            return
        try:
            storage.set_keep(self.cfg["output_dir"], Path(self.run_dir).name,
                             self.keep_var.get())
        except (ValueError, OSError) as exc:
            messagebox.showerror("ImageForge", str(exc))
            self.keep_var.set(not self.keep_var.get())
            return
        self._log("Run marked Keep: it will never be cleaned up."
                  if self.keep_var.get() else "Keep removed from this run.")

    def _on_close(self) -> None:
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno(
                    "ImageForge", "A run is in progress. Cancel it and "
                                  "quit?\n\nResults so far are kept in the "
                                  "run folder."):
                return
            self.cancel.set()
        self.root.destroy()

    # ========================================================== settings

    def _update_worker_titles(self) -> None:
        self.comfy_title.set(f"{self.names['worker']} (ComfyUI)")
        self.llama_title.set(f"{self.names['controller']} (llama.cpp)")

    def _worker_in_text(self) -> str:
        """The worker's name for use mid-sentence."""
        name = self.names["worker"]
        return "this computer" if name == "This computer" else name

    def open_setup(self, first_run: bool = False) -> None:
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("ImageForge", "Settings can be changed when "
                                              "the current run has finished.")
            return
        from .wizard import SetupWizard
        SetupWizard(self.root, self, first_run=first_run)

    def apply_settings(self, path) -> None:
        """Reload the saved settings and update the interface."""
        try:
            self.cfg = load_config(path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("ImageForge", f"Cannot load the saved "
                                               f"settings:\n{exc}")
            return
        self.names = display_names(self.cfg)
        self._update_worker_titles()
        self.comfy_status.set("Checking…")
        self.llama_status.set("Checking…")
        self._log(f"Settings saved to {path}.", "muted")
        self.refresh_status()

    # ===================================================== worker status

    def _status_loop(self) -> None:
        """Periodic worker status while idle (runs report their own)."""
        if not (self.worker and self.worker.is_alive()):
            self.refresh_status()
        self.root.after(STATUS_INTERVAL_MS, self._status_loop)

    def refresh_status(self) -> None:
        def work():
            from .runtime import quick_status
            self.events.put({"type": "_status", **quick_status(self.cfg)})
        threading.Thread(target=work, daemon=True).start()

    def _show_status(self, ev: dict) -> None:
        c, l = ev["comfyui"], ev["llama"]
        if c["ok"]:
            free = c.get("vram_free")
            vram = f", {free / 2**30:.1f} GiB VRAM free" if free else ""
            self.comfy_status.set(f"Online - {short_gpu(c.get('gpu'))}{vram}."
                                  f" Queue: {c['running']} running, "
                                  f"{c['pending']} waiting.")
        else:
            self.comfy_status.set(f"Offline - {c.get('error', '')[:120]}")
        if l["ok"]:
            vision = "vision" if l.get("vision") else "NO vision input"
            self.llama_status.set(f"Online - {short_model(l['model'])}, "
                                  f"{vision}, context {l.get('n_ctx')}.")
        else:
            self.llama_status.set(f"Offline - {l.get('error', '')[:120]}")

    # ============================================================ events

    def _poll_events(self) -> None:
        try:
            while True:
                self._handle(self.events.get_nowait())
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _tick(self) -> None:
        if self.worker and self.worker.is_alive():
            self.elapsed_var.set(
                f"Elapsed {format_duration(time.monotonic() - self.run_started)}")
            self._update_activity()
        self.root.after(500, self._tick)

    def _handle(self, ev: dict) -> None:
        t = ev["type"]
        if t == "_status":
            self._show_status(ev)
            return
        if ev.get("run_id") and not self.run_dir:
            self.run_dir = str(Path(self.cfg["output_dir"]) / ev["run_id"])
            self.open_btn.configure(state="normal")
            self.keep_check.configure(state="normal")
        handler = getattr(self, f"_ev_{t}", None)
        if handler:
            handler(ev)

    def _ev_phase(self, ev):
        phase = ev["phase"]
        self.phase_var.set(phase[:1].upper() + phase[1:] + "…")
        if phase in ("checking services", "preparing starting image",
                     "comparing"):
            self._set_step(phase[:1].upper() + phase[1:])

    def _ev_start_image(self, ev):
        w, h = ev["size"]
        row = {"attempt": 0, "iter": "start", "slot": 0, "op": "input",
               "seed": "-", "denoise": "", "gen": "", "eval": "",
               "score": "", "criteria": "", "verdict": "",
               "status": "starting image - evaluating", "image": ev["image"]}
        self.candidates[0] = row
        self._update_row(0)
        self._show_image(self.current_view, ev["image"],
                         f"Starting image · fitted to {w} × {h}")
        crop = ev["crop_fraction"] * 100
        self._log(f"Starting image {ev['original_size'][0]} × "
                  f"{ev['original_size'][1]} fitted to {w} × {h}"
                  + (f" ({crop:.0f}% cropped)" if crop >= 0.5 else "") + ".")

    def _ev_model_started(self, ev):
        label = ROLE_TEXT.get(ev["role"], ev["role"]).format(
            it=ev.get("iteration"))
        self._set_step(label, model=True)
        self._live_append(("\n" if self.live_text.index("end-1c") != "1.0"
                           else "") + f"── {label} ──\n", "bold")

    def _ev_model_stream(self, ev):
        self._step_tokens = ev["tokens"]
        self._step_tps = ev["tokens_per_s"]
        self._live_append(ev.get("reasoning", ""), "muted")
        self._live_append(ev.get("content", ""))
        self._update_activity()

    def _ev_model_finished(self, ev):
        self._live_append(f"\n[{ev['tokens']:,} tokens in "
                          f"{format_duration(ev['elapsed_s'])}]\n", "muted")

    def _ev_run_started(self, ev):
        self._log("Brief: " + ev["brief"])

    def _ev_services_ok(self, ev):
        self._log(f"Worker: ComfyUI {ev['comfyui']} on "
                  f"{short_gpu(ev['gpu'])}. Model: {short_model(ev['model'])}"
                  f" (context {ev['n_ctx']}).")
        ops = ", ".join(f"{k} → {v}" for k, v in ev["workflows"].items())
        self._log(f"Workflows: {ops}")

    def _ev_plan_ready(self, ev):
        lines = [("Interpretation\n", "bold"),
                 ((ev.get("interpretation") or "-") + "\n\n", None),
                 ("Acceptance criteria\n", "bold")]
        lines += [(f"{i}. {c}\n", None)
                  for i, c in enumerate(ev["criteria"], 1)]
        lines += [(f"\nInitial prompt ({ev['prompt_source']})\n", "bold"),
                  (ev["prompt"] + "\n\n", None)]
        self._plan_lines = lines
        self._set_text(self.prompt_text, lines)
        self._log(f"Plan ready in {ev['elapsed_s']:.1f}s with "
                  f"{len(ev['criteria'])} acceptance criteria.")

    def _ev_iteration_started(self, ev):
        a = ev["action"]
        self.iter_label_var.set(f"Iteration {ev['slot']} of "
                                f"{ev['max_iterations']}")
        row = {"attempt": ev["iteration"], "iter": ev["slot"],
               "slot": ev["slot"],
               "op": a["operation"], "seed": a["seed"],
               "denoise": a["denoise"] if a["denoise"] is not None else "",
               "gen": "", "eval": "", "score": "", "criteria": "",
               "verdict": "", "status": "generating", "action": a}
        self.candidates[ev["iteration"]] = row
        self._update_row(ev["iteration"])
        self._log(f"Iteration {ev['slot']} (attempt {ev['iteration']}): "
                  f"{a['operation']}, seed {a['seed']}"
                  + (f", denoise {a['denoise']}" if a["denoise"] else "")
                  + f" - {a['reason']}")

    def _ev_generation_started(self, ev):
        self._set_step(f"Generating attempt {ev['iteration']} on "
                       f"{self._worker_in_text()}")
        self._live_append(f"\n── Generating attempt {ev['iteration']} "
                          f"({ev['operation']}, seed {ev['seed']}) on "
                          f"{self._worker_in_text()} ──\n",
                          "bold")
        lines = [("Operation: ", "bold"), (f"{ev['operation']}  ", None),
                 ("Workflow: ", "bold"), (f"{ev['workflow']}  ", None),
                 ("Seed: ", "bold"), (f"{ev['seed']}", None)]
        if ev.get("denoise") is not None:
            lines += [("  Denoise: ", "bold"), (f"{ev['denoise']}", None)]
        lines += [("\n\nPositive prompt\n", "bold"), (ev["prompt"], None),
                  ("\n\nNegative prompt\n", "bold"), (ev["negative"], None)]
        self._set_text(self.prompt_text, self._plan_lines +
                       [("Current generation\n", "bold")] + lines)

    def _ev_worker_status(self, ev):
        state = "queued" if ev["state"] == "pending" else ev["state"]
        self.phase_var.set(f"Generating on "
                           f"{self._worker_in_text()} "
                           f"({state})…")

    def _ev_generation_finished(self, ev):
        row = self.candidates.get(ev["iteration"])
        if row:
            row.update(gen=f"{ev['elapsed_s']:.1f}s", image=ev["image"],
                       status="evaluating")
            self._update_row(ev["iteration"])
        self._show_image(self.current_view, ev["image"],
                         self._caption(ev["iteration"]))
        conf = " (seed confirmed in image)" if ev.get("seed_confirmed") \
            else ""
        self._log(f"Generated in {ev['elapsed_s']:.1f}s{conf}.")

    def _ev_generation_failed(self, ev):
        self._mark_failed(ev["iteration"], "generation failed: "
                          + ev["error"])

    def _ev_evaluation_failed(self, ev):
        self._mark_failed(ev["iteration"], "evaluation failed: "
                          + ev["error"])

    def _ev_duplicate_image(self, ev):
        row = self.candidates.get(ev["iteration"])
        if row:
            row.update(status=f"duplicate of #{ev['duplicate_of']} - not "
                              "counted", tag="duplicate", iter="-")
            self._update_row(ev["iteration"])
        self._log(f"Attempt {ev['iteration']} produced the same pixels as "
                  f"attempt {ev['duplicate_of']}; not counted, retrying with "
                  "a new seed.", "warn")

    def _ev_evaluation_finished(self, ev):
        e = ev["evaluation"]
        row = self.candidates.get(ev["iteration"])
        met = sum(1 for c in e["criteria"] if c["met"])
        if row:
            row.update(eval=f"{ev['elapsed_s']:.1f}s",
                       score=f"{e['overall']:.1f}",
                       criteria=f"{met}/{len(e['criteria'])}",
                       verdict=e["verdict"], evaluation=e, status="evaluated")
            self._update_row(ev["iteration"])
        self._show_evaluation(ev["iteration"], e)
        if row and row.get("image"):
            self._show_image(self.current_view, row["image"],
                             self._caption(ev["iteration"]))
        self._log(f"Evaluated in {ev['elapsed_s']:.1f}s: score "
                  f"{e['overall']:.1f}, {met}/{len(e['criteria'])} criteria "
                  f"met, verdict {e['verdict']}.")

    def _ev_comparison(self, ev):
        verdict = {True: "prefers the new image", False: "prefers the best "
                   "image", None: "finds them equal"}[ev["new_is_better"]]
        self._log(f"Side-by-side comparison ({ev['elapsed_s']:.1f}s) "
                  f"{verdict} ({ev['confidence']} confidence): "
                  f"{ev['reason']}")

    def _ev_best_updated(self, ev):
        prev = self.best_iteration
        self.best_iteration = ev["iteration"]
        for it in (prev, ev["iteration"]):
            if it in self.candidates:
                self._update_row(it)
        row = self.candidates.get(ev["iteration"], {})
        row["status"] = "best - " + ev["reason"]
        self._update_row(ev["iteration"])
        self._show_image(self.best_view, ev["image"],
                         self._caption(ev["iteration"]))
        self._log(f"New best: attempt {ev['iteration']} - {ev['reason']}",
                  "good")

    def _ev_best_retained(self, ev):
        row = self.candidates.get(ev["iteration"])
        if row:
            row["status"] = "not better - " + ev["reason"]
            self._update_row(ev["iteration"])
        self._log(f"Best retained (attempt {ev['best_iteration']}): "
                  f"{ev['reason']}")

    def _ev_refinement(self, ev):
        extra = f", denoise {ev['denoise']}" if ev["decision"] == "img2img" \
            and ev.get("denoise") is not None else ""
        self._log(f"Refinement ({ev['elapsed_s']:.1f}s): {ev['decision']}"
                  f"{extra} - {ev['rationale']}")

    def _ev_seed_changed(self, ev):
        self._log(f"Seed {ev['old_seed']} → {ev['new_seed']}: "
                  f"{ev['reason']}", "muted")

    def _ev_cleanup(self, ev):
        self._log(f"Automatic cleanup removed {ev['files']} intermediate "
                  f"image(s) from {ev['runs']} older run(s), freeing "
                  f"{ev['freed']}.", "muted")

    def _ev_warning(self, ev):
        self._log("Warning: " + ev["message"], "warn")

    def _ev_run_finished(self, ev):
        self._set_running(False)
        self._step_label = ""
        self.activity_bar.stop()
        self.activity_bar.configure(value=0)
        self.activity_var.set("")
        self._draw_segments()
        self.phase_var.set("Finished")
        self.elapsed_var.set(
            f"Total {format_duration(ev['total_elapsed_s'])}"
            if ev.get("total_elapsed_s") else "")
        text = ev["outcome_text"]
        if ev.get("best_iteration") is not None:
            score = ev.get("best_score")
            score = "not evaluated" if score is None else f"{score:.1f}/10"
            text += (f". Best: attempt {ev['best_iteration']} ({score}).")
        else:
            text += ". No image was produced."
        lines = [text, ev.get("reason", "")]
        if ev.get("timings"):
            lines.append(timing_summary(ev["timings"], self.names))
        self.outcome_var.set("\n".join(l for l in lines if l))
        self._colour_outcome(ev["outcome"])
        self._log(f"Finished: {ev['outcome_text']} - {ev.get('reason', '')}",
                  "good" if ev["outcome"] == "accepted" else "warn")
        roles = (ev.get("timings") or {}).get("by_role") or {}
        if roles:
            self._log("Model time by role: " + ", ".join(
                f"{k} {format_duration(v)}" for k, v in roles.items()),
                "muted")
        self.refresh_status()

    # ========================================================== helpers

    def _reset_view(self) -> None:
        self.candidates.clear()
        self.best_iteration = None
        self.run_dir = None
        self.open_btn.configure(state="disabled")
        self.keep_var.set(False)
        self.keep_check.configure(state="disabled")
        self.tree.delete(*self.tree.get_children())
        for t in (self.eval_text, self.prompt_text, self.log_text,
                  self.live_text):
            self._set_text(t, [])
        self._live_at_end = True
        for view in (self.current_view, self.best_view):
            view["label"].configure(image="", text="No image yet")
            view["caption"].set("")
        self._photos.clear()
        self._plan_lines = []
        self.outcome_var.set("")
        self.iter_label_var.set("")
        self.elapsed_var.set("")
        self._draw_segments()

    def _caption(self, iteration: int) -> str:
        row = self.candidates.get(iteration, {})
        if row.get("op") == "input":
            parts = ["Starting image", "attempt 0"]
        else:
            parts = [f"Attempt {iteration}", row.get("op", ""),
                     f"seed {row.get('seed', '')}"]
        if row.get("score"):
            parts.append(f"score {row['score']}")
        return " · ".join(p for p in parts if p)

    def _update_row(self, iteration: int) -> None:
        row = self.candidates[iteration]
        tag = row.get("tag", "")
        if iteration == self.best_iteration:
            tag = "best"
        values = [row.get(k, "") for k in ("attempt", "iter", "op", "seed",
                                           "denoise", "gen", "eval", "score",
                                           "criteria", "verdict", "status")]
        iid = str(iteration)
        if self.tree.exists(iid):
            self.tree.item(iid, values=values, tags=(tag,) if tag else ())
        else:
            self.tree.insert("", "end", iid=iid, values=values,
                             tags=(tag,) if tag else ())
            self.tree.see(iid)
        self._draw_segments()

    def _mark_failed(self, iteration: int, message: str) -> None:
        row = self.candidates.get(iteration)
        if row:
            row.update(status=message[:200], tag="failed")
            self._update_row(iteration)
        self._log(f"Attempt {iteration}: {message}", "bad")

    def _on_select(self, _event=None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        row = self.candidates.get(int(sel[0]))
        if not row:
            return
        if row.get("image"):
            self._show_image(self.current_view, row["image"],
                             self._caption(int(sel[0])))
        if row.get("evaluation"):
            self._show_evaluation(int(sel[0]), row["evaluation"])

    def _show_evaluation(self, iteration: int, e: dict) -> None:
        lines = [(f"Attempt {iteration} - overall {e['overall']:.1f}/10, "
                  f"verdict {e['verdict']}\n\n", "bold"),
                 ("What the image shows\n", "bold"),
                 (e["description"] + "\n\n", None),
                 ("Acceptance criteria\n", "bold")]
        for c in e["criteria"]:
            mark, tag = ("✓", "good") if c["met"] else ("✗", "bad")
            lines.append((f"{mark} {c['criterion']}\n", tag))
            if c.get("note"):
                lines.append((f"    {c['note']}\n", "muted"))
        lines.append(("\nScores\n", "bold"))
        lines.append(("  ".join(f"{k.replace('_', ' ')} {v}"
                                for k, v in e["scores"].items()) + "\n",
                      None))
        lines.append(("\nDefects\n", "bold"))
        if not e["defects"]:
            lines.append(("None reported\n", "muted"))
        for d in e["defects"]:
            tag = "bad" if d["severity"] != "minor" else "warn"
            lines.append((f"[{d['severity']}] {d['description']}\n", tag))
        lines.append(("\nSummary\n", "bold"))
        lines.append((e["summary"] + "\n", None))
        self._set_text(self.eval_text, lines)

    def _show_image(self, view: dict, path: str, caption: str) -> None:
        try:
            photo = tk.PhotoImage(file=path)
        except tk.TclError as exc:
            view["label"].configure(image="", text=f"Cannot display image:"
                                                   f"\n{exc}")
            return
        factor = max(1, math.ceil(max(photo.width(), photo.height())
                                  / PREVIEW_SIZE))
        if factor > 1:
            photo = photo.subsample(factor, factor)
        self._photos[view["key"]] = photo
        view["label"].configure(image=photo, text="")
        view["caption"].set(caption)

    def _set_text(self, widget: tk.Text, lines: list[tuple[str, str | None]]
                  ) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        for text, tag in lines:
            widget.insert("end", text, (tag,) if tag else ())
        widget.configure(state="disabled")

    def _log(self, message: str, tag: str | None = None) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"{stamp}  ", ("muted",))
        self.log_text.insert("end", message + "\n", (tag,) if tag else ())
        self.log_text.see("end")
        self.log_text.configure(state="disabled")


class StorageDialog(tk.Toplevel):
    """Storage use and manual cleanup (preview first, confirm to delete)."""

    def __init__(self, parent, app: ImageForgeApp):
        super().__init__(parent)
        self.app = app
        self.output_dir = app.cfg["output_dir"]
        self.title("Storage")
        self.transient(parent)
        self.configure(background=app.theme.palette.background)
        frame = ttk.Frame(self, padding=20)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Storage", style="Heading.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 4))
        self.summary = tk.StringVar()
        ttk.Label(frame, textvariable=self.summary, style="Muted.TLabel",
                  wraplength=560).grid(row=1, column=0, columnspan=3,
                                       sticky="w", pady=(0, 12))
        st = app.cfg["storage"]
        auto = (f"Automatic: intermediate images of runs older than "
                f"{st['prune_after_days']:g} days are removed after each run."
                if st.get("auto_prune") else "Automatic cleanup is off.")
        ttk.Label(frame, text=auto, wraplength=560).grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(0, 12))

        age = ttk.Frame(frame)
        age.grid(row=3, column=0, columnspan=3, sticky="w")
        ttk.Label(age, text="Older than (days)").pack(side="left")
        self.days = tk.DoubleVar(value=st["prune_after_days"])
        spin = ttk.Spinbox(age, from_=0, to=3650, increment=1, width=7,
                           textvariable=self.days, command=self.refresh)
        spin.pack(side="left", padx=8)
        spin.bind("<Return>", lambda _e: self.refresh())
        spin.bind("<FocusOut>", lambda _e: self.refresh())
        self.mode = tk.StringVar(value="intermediates")
        ttk.Radiobutton(frame, text="Intermediate images only (keep "
                                    "best.png and all records)",
                        value="intermediates", variable=self.mode,
                        command=self.refresh).grid(row=4, column=0,
                                                   columnspan=3, sticky="w",
                                                   pady=(8, 0))
        ttk.Radiobutton(frame, text="Whole run folders",
                        value="runs", variable=self.mode,
                        command=self.refresh).grid(row=5, column=0,
                                                   columnspan=3, sticky="w")
        self.preview = tk.Text(frame, height=10, width=70, wrap="none")
        app._texts.append(self.preview)
        app._restyle()
        self.preview.grid(row=6, column=0, columnspan=3, sticky="nsew",
                          pady=12)
        buttons = ttk.Frame(frame)
        buttons.grid(row=7, column=0, columnspan=3, sticky="e")
        ttk.Button(buttons, text="Refresh", style="Secondary.TButton",
                   command=self.refresh).pack(side="left")
        self.delete_btn = ttk.Button(buttons, text="Delete",
                                     style="Danger.TButton",
                                     command=self.delete)
        self.delete_btn.pack(side="left", padx=8)
        ttk.Button(buttons, text="Close", style="Secondary.TButton",
                   command=self.close).pack(side="left")
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.plan = None
        self.refresh()

    def _exclude(self) -> set[str]:
        busy = self.app.worker and self.app.worker.is_alive()
        return {Path(self.app.run_dir).name} if busy and self.app.run_dir \
            else set()

    def refresh(self) -> None:
        runs = storage.scan_runs(self.output_dir)
        total = sum(r.size_bytes for r in runs)
        kept = sum(1 for r in runs if r.kept)
        self.summary.set(f"{len(runs)} runs ({kept} marked Keep) using "
                         f"{storage.human_bytes(total)} in "
                         f"{self.output_dir}")
        try:
            days = float(self.days.get())
            self.plan = storage.plan_cleanup(
                runs, older_than_days=days, mode=self.mode.get(),
                exclude=self._exclude())
        except (tk.TclError, ValueError):
            self.plan = None
        lines = []
        if self.plan is None:
            lines.append("Enter a number of days.")
        elif self.plan.empty:
            lines.append("Nothing to clean up with these settings.")
        else:
            for r in self.plan.runs:
                if self.plan.mode == "intermediates":
                    lines.append(f"{r.run_id}  {r.age_days:5.1f} days  "
                                 f"{len(r.intermediates)} image(s)  "
                                 f"{storage.human_bytes(r.intermediate_bytes)}")
                else:
                    lines.append(f"{r.run_id}  {r.age_days:5.1f} days  whole "
                                 f"run  {storage.human_bytes(r.size_bytes)}")
            lines.append(f"\nWould free {storage.human_bytes(self.plan.bytes)}.")
        if self.plan:
            for run_id, why in self.plan.skipped.items():
                lines.append(f"{run_id}  skipped: {why}")
        self.preview.configure(state="normal")
        self.preview.delete("1.0", "end")
        self.preview.insert("1.0", "\n".join(lines))
        self.preview.configure(state="disabled")
        self.delete_btn.configure(
            state="normal" if self.plan and not self.plan.empty
            else "disabled")

    def delete(self) -> None:
        self.refresh()
        if not self.plan or self.plan.empty:
            return
        what = ("intermediate images from" if self.plan.mode ==
                "intermediates" else "")
        if not messagebox.askyesno(
                "Delete run data",
                f"Permanently delete {what} {len(self.plan.runs)} run(s), "
                f"freeing {storage.human_bytes(self.plan.bytes)}?\n\n"
                "This cannot be undone.", parent=self):
            return
        res = storage.apply_cleanup(self.plan, self.output_dir)
        msg = f"Freed {storage.human_bytes(res.bytes)} from {res.runs} run(s)."
        if res.errors:
            msg += "\n\nProblems:\n" + "\n".join(res.errors[:10])
        messagebox.showinfo("Storage", msg, parent=self)
        self.app._log("Manual cleanup: " + msg.splitlines()[0], "muted")
        self.refresh()

    def close(self) -> None:
        if self.preview in self.app._texts:
            self.app._texts.remove(self.preview)
        self.destroy()


def photo_from_file(path: str, max_side: int
                    ) -> tuple[tk.PhotoImage, tuple[int, int]]:
    """Preview any common image format; returns (photo, original size).

    Pillow decodes JPEG/WebP/etc. and applies EXIF rotation; the result is
    handed to Tk as PNG data, so Pillow's optional ImageTk is not needed.
    """
    try:
        from PIL import Image, ImageOps
    except ImportError:
        photo = tk.PhotoImage(file=path)   # PNG/GIF only without Pillow
        size = (photo.width(), photo.height())
        factor = max(1, math.ceil(max(size) / max_side))
        return (photo.subsample(factor, factor) if factor > 1 else photo,
                size)
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        size = im.size
        im = im.convert("RGBA")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
    return tk.PhotoImage(data=base64.b64encode(buf.getvalue())), size


def main(cfg: dict) -> int:
    from .desktop import TK_CLASS_NAME, set_window_icon
    try:
        # The class name lets Linux docks match the window to the launcher
        # installed by `imageforge install-desktop`.
        root = tk.Tk(className=TK_CLASS_NAME)
    except tk.TclError as exc:
        print(f"Cannot open a window (no display?): {exc}", file=sys.stderr)
        return 2
    set_window_icon(root)
    app = ImageForgeApp(root, cfg)
    if cfg.get("_config_path") is None:
        # First run: no settings saved yet.
        root.after(400, lambda: app.open_setup(first_run=True))
    root.mainloop()
    return 0
