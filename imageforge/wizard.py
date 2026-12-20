"""Setup wizard window: where the servers are, connection tests, names.

Shown automatically on first launch (no settings saved yet) and from the
Settings… button. The logic lives in ``onboarding.py``; this module only
collects answers. Connection tests run in background threads and report
back through a queue polled on the Tk main loop.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .onboarding import (GPU_TIPS, LAYOUT_LOCAL, LAYOUT_REMOTE,
                         SetupChoices, normalise_url, probe_comfy,
                         probe_llama, save_choices)
from .paths import default_runs_dir

WRAP = 540
STEPS = ("Where are your AI servers?", "Connect", "Names and storage")


class SetupWizard(tk.Toplevel):
    def __init__(self, parent, app, *, first_run: bool = False,
                 probes: dict | None = None):
        super().__init__(parent)
        self.app = app
        self.first_run = first_run
        self.choices = SetupChoices.from_config(app.cfg)
        self.probes = probes or {"llama": probe_llama, "comfy": probe_comfy}
        self.results: dict[str, dict | None] = {"llama": None, "comfy": None}
        self._pending: queue.Queue = queue.Queue()
        self._testing: set[str] = set()
        self.step = 0
        self.saved_path = None

        self.title("ImageForge setup")
        self.transient(parent)
        self.resizable(False, False)
        self.configure(background=app.theme.palette.background)
        outer = ttk.Frame(self, padding=(24, 20, 24, 16))
        outer.pack(fill="both", expand=True)
        self.heading = tk.StringVar()
        self.step_text = tk.StringVar()
        ttk.Label(outer, textvariable=self.step_text,
                  style="Muted.TLabel").pack(anchor="w")
        ttk.Label(outer, textvariable=self.heading,
                  style="Heading.TLabel").pack(anchor="w", pady=(0, 12))
        self.body = ttk.Frame(outer, width=WRAP + 20, height=330)
        self.body.pack(fill="both", expand=True)
        self.body.pack_propagate(False)

        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(14, 0))
        self.cancel_btn = ttk.Button(
            footer, text="Skip for now" if first_run else "Cancel",
            style="Secondary.TButton", command=self.cancel)
        self.cancel_btn.pack(side="left")
        self.next_btn = ttk.Button(footer, text="Next",
                                   style="Primary.TButton", command=self.next)
        self.next_btn.pack(side="right")
        self.back_btn = ttk.Button(footer, text="Back",
                                   style="Secondary.TButton",
                                   command=self.back)
        self.back_btn.pack(side="right", padx=8)

        self._make_vars()
        self.protocol("WM_DELETE_WINDOW", self.cancel)
        self.show(0)
        self.after(100, self._poll)
        # Modal once the window is mapped. Never block waiting for it: a
        # window manager may map it late (or, with a hidden parent, never).
        self.bind("<Map>", lambda _e: self._grab(), add="+")

    def _grab(self) -> None:
        try:
            self.grab_set()
            self.focus_set()
        except tk.TclError:      # some window managers refuse; not needed
            pass

    # ------------------------------------------------------------ state

    def _make_vars(self) -> None:
        c = self.choices
        self.layout_var = tk.StringVar(value=c.layout)
        self.gpus_var = tk.StringVar(value=c.gpus)
        self.llama_var = tk.StringVar(value=c.llama_url)
        self.comfy_var = tk.StringVar(value=c.comfy_url)
        self.llama_result = tk.StringVar(value="Not tested yet.")
        self.comfy_result = tk.StringVar(value="Not tested yet.")
        self.controller_var = tk.StringVar(value=c.controller_name)
        self.worker_var = tk.StringVar(value=c.worker_name)
        self.controller_hint = tk.StringVar()
        self.worker_hint = tk.StringVar()
        self.output_var = tk.StringVar(value=c.output_dir)
        self.free_var = tk.BooleanVar(value=c.free_memory)
        for var in (self.controller_var, self.worker_var):
            var.trace_add("write", lambda *_: self._update_name_hints())
        # Editing an address invalidates its earlier test result.
        self.llama_var.trace_add("write", lambda *_: self._forget("llama"))
        self.comfy_var.trace_add("write", lambda *_: self._forget("comfy"))

    def _collect(self) -> None:
        """Copy the current page's widgets into self.choices."""
        c = self.choices
        if self.step == 0:
            layout = self.layout_var.get()
            if layout == LAYOUT_LOCAL:
                c.gpus = self.gpus_var.get()
            if layout != c.layout:
                c.apply_layout(layout)
                self.llama_var.set(c.llama_url)
                self.comfy_var.set(c.comfy_url)
            elif layout == LAYOUT_LOCAL:
                c.apply_gpus(c.gpus)
            self.free_var.set(c.free_memory)
        elif self.step == 1:
            c.llama_url = self.llama_var.get().strip()
            c.comfy_url = self.comfy_var.get().strip()
        elif self.step == 2:
            c.controller_name = self.controller_var.get().strip()
            c.worker_name = self.worker_var.get().strip()
            c.output_dir = self.output_var.get().strip()
            c.free_memory = bool(self.free_var.get())

    # ------------------------------------------------------------ pages

    def show(self, step: int) -> None:
        self.step = step
        for child in self.body.winfo_children():
            child.destroy()
        self.step_text.set(f"Step {step + 1} of {len(STEPS)}")
        self.heading.set(STEPS[step])
        (self._page_layout, self._page_connect, self._page_names)[step]()
        self.back_btn.configure(state="normal" if step else "disabled")
        self.next_btn.configure(text="Save" if step == len(STEPS) - 1
                                else "Next")

    def _label(self, text: str, style: str = "TLabel", **grid) -> ttk.Label:
        lbl = ttk.Label(self.body, text=text, style=style, wraplength=WRAP)
        lbl.pack(anchor="w", **grid)
        return lbl

    def _page_layout(self) -> None:
        self._label("ImageForge uses two local AI servers: llama.cpp runs a "
                    "vision model that plans and judges the images, and "
                    "ComfyUI generates them. They can run on this computer "
                    "or on others on your network.", "Muted.TLabel",
                    pady=(0, 12))
        for value, text in (
                (LAYOUT_LOCAL, "Both on this computer"),
                (LAYOUT_REMOTE, "On other computers (or one here and one "
                                "elsewhere)")):
            ttk.Radiobutton(self.body, text=text, value=value,
                            variable=self.layout_var,
                            command=self._layout_changed).pack(anchor="w",
                                                               pady=2)
        self.gpu_frame = ttk.Frame(self.body)
        self.gpu_frame.pack(anchor="w", fill="x", pady=(14, 0))
        self._layout_changed()

    def _layout_changed(self) -> None:
        for child in self.gpu_frame.winfo_children():
            child.destroy()
        if self.layout_var.get() != LAYOUT_LOCAL:
            ttk.Label(self.gpu_frame, text="You will enter their addresses "
                                           "in the next step.",
                      style="Muted.TLabel", wraplength=WRAP).pack(anchor="w")
            return
        ttk.Label(self.gpu_frame, text="How many GPUs do they use?",
                  style="Subheading.TLabel").pack(anchor="w")
        tip = tk.StringVar(value=GPU_TIPS[self.gpus_var.get()])
        for value, text in (("shared", "One GPU, shared by both"),
                            ("separate", "A separate GPU for each")):
            ttk.Radiobutton(self.gpu_frame, text=text, value=value,
                            variable=self.gpus_var,
                            command=lambda: tip.set(
                                GPU_TIPS[self.gpus_var.get()])
                            ).pack(anchor="w", pady=2)
        ttk.Label(self.gpu_frame, textvariable=tip, style="Muted.TLabel",
                  wraplength=WRAP).pack(anchor="w", pady=(6, 0))

    def _page_connect(self) -> None:
        if self.choices.layout == LAYOUT_REMOTE:
            self._label("Enter an IP address such as 192.168.1.20, or a full "
                        "URL. Ports 8080 (llama.cpp) and 8188 (ComfyUI) are "
                        "assumed when left out. On the other computer, start "
                        "llama-server with --host 0.0.0.0 and ComfyUI with "
                        "--listen so they accept network connections.",
                        "Muted.TLabel", pady=(0, 10))
        else:
            self._label("The usual local addresses are filled in. Change "
                        "them if your servers use other ports.",
                        "Muted.TLabel", pady=(0, 10))
        for service, title, var, result in (
                ("llama", "llama.cpp server (vision model)", self.llama_var,
                 self.llama_result),
                ("comfy", "ComfyUI", self.comfy_var, self.comfy_result)):
            ttk.Label(self.body, text=title,
                      style="Subheading.TLabel").pack(anchor="w",
                                                      pady=(6, 2))
            row = ttk.Frame(self.body)
            row.pack(anchor="w", fill="x")
            ttk.Entry(row, textvariable=var, width=46).pack(side="left")
            ttk.Button(row, text="Test", style="Secondary.TButton",
                       command=lambda s=service: self.test(s)
                       ).pack(side="left", padx=8)
            ttk.Label(self.body, textvariable=result, style="Muted.TLabel",
                      wraplength=WRAP).pack(anchor="w", pady=(4, 6))
        for service in ("llama", "comfy"):
            if self.results[service] is None:
                self.test(service)

    def _page_names(self) -> None:
        self._label("Names for the computers, shown in progress and timings "
                    "(optional). Leave a name blank to show the address "
                    "instead.", "Muted.TLabel", pady=(0, 8))
        for title, var, hint in (
                ("llama.cpp computer", self.controller_var,
                 self.controller_hint),
                ("ComfyUI computer", self.worker_var, self.worker_hint)):
            row = ttk.Frame(self.body)
            row.pack(anchor="w", fill="x", pady=2)
            ttk.Label(row, text=title, width=20).pack(side="left")
            ttk.Entry(row, textvariable=var, width=24).pack(side="left")
            ttk.Label(row, textvariable=hint, style="Muted.TLabel"
                      ).pack(side="left", padx=8)
        self._update_name_hints()

        ttk.Label(self.body, text="Folder for runs",
                  style="Subheading.TLabel").pack(anchor="w", pady=(14, 2))
        row = ttk.Frame(self.body)
        row.pack(anchor="w", fill="x")
        ttk.Entry(row, textvariable=self.output_var, width=46).pack(
            side="left")
        ttk.Button(row, text="Browse…", style="Secondary.TButton",
                   command=self._browse).pack(side="left", padx=8)
        self._label(f"Leave blank for the default: {default_runs_dir()}",
                    "Muted.TLabel", pady=(4, 0))

        ttk.Checkbutton(self.body, text="Unload ComfyUI's models after each "
                                        "image", variable=self.free_var
                        ).pack(anchor="w", pady=(14, 0))
        self._label("Frees GPU memory between images when ComfyUI shares a "
                    "GPU with llama.cpp or other programs. Each image takes "
                    "a few seconds longer because the model is reloaded.",
                    "Muted.TLabel", pady=(2, 0))

    def _update_name_hints(self) -> None:
        try:
            labels = SetupChoices(
                llama_url=self.choices.llama_url,
                comfy_url=self.choices.comfy_url).shown_names()
        except ValueError:
            labels = {"controller": "?", "worker": "?"}
        for var, hint, role in (
                (self.controller_var, self.controller_hint, "controller"),
                (self.worker_var, self.worker_hint, "worker")):
            hint.set("" if var.get().strip()
                     else f"shown as “{labels[role]}”")

    def _browse(self) -> None:
        path = filedialog.askdirectory(
            parent=self, title="Folder for runs",
            initialdir=self.output_var.get() or str(default_runs_dir().parent))
        if path:
            self.output_var.set(path)

    # ------------------------------------------------------------ tests

    def _forget(self, service: str) -> None:
        if service not in self._testing:
            self.results[service] = None
            (self.llama_result if service == "llama"
             else self.comfy_result).set("Not tested yet.")

    def test(self, service: str) -> None:
        var = self.llama_var if service == "llama" else self.comfy_var
        result = self.llama_result if service == "llama" \
            else self.comfy_result
        try:
            url = normalise_url(var.get(), service)
        except ValueError as exc:
            result.set(f"Invalid address: {exc}")
            return
        self._testing.add(service)
        var.set(url)
        result.set(f"Testing {url} …")
        probe = self.probes[service]

        def work():
            try:
                res = probe(url)
            except Exception as exc:  # noqa: BLE001 - probes should not raise
                res = {"ok": False, "message": f"Test failed: {exc}"}
            self._pending.put((service, url, res))
        threading.Thread(target=work, daemon=True).start()

    def _poll(self) -> None:
        try:
            while True:
                service, url, res = self._pending.get_nowait()
                self._testing.discard(service)
                var = self.llama_var if service == "llama" else self.comfy_var
                if var.get().strip() != url:
                    continue        # address changed while testing
                self.results[service] = res
                (self.llama_result if service == "llama"
                 else self.comfy_result).set(res["message"])
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(100, self._poll)

    # ------------------------------------------------------------ buttons

    def next(self) -> None:
        self._collect()
        if self.step == 1 and not self._connections_ok():
            return
        if self.step < len(STEPS) - 1:
            self.show(self.step + 1)
        else:
            self.save()

    def back(self) -> None:
        self._collect()
        if self.step:
            self.show(self.step - 1)

    def _connections_ok(self) -> bool:
        c = self.choices
        try:
            c.llama_url = normalise_url(c.llama_url, "llama")
            c.comfy_url = normalise_url(c.comfy_url, "comfy")
        except ValueError as exc:
            messagebox.showwarning("ImageForge setup", str(exc), parent=self)
            return False
        bad = [name for service, name in (("llama", "llama.cpp"),
                                          ("comfy", "ComfyUI"))
               if not (self.results[service] or {}).get("ok")]
        if not bad:
            return True
        return messagebox.askyesno(
            "ImageForge setup",
            f"{' and '.join(bad)} could not be reached (or has not been "
            "tested). Continue anyway? You can test again later with "
            "Refresh in the main window.", parent=self)

    def save(self) -> None:
        try:
            path = save_choices(self.choices, self.app.cfg.get("_config_path"))
        except (OSError, ValueError) as exc:
            messagebox.showerror("ImageForge setup",
                                 f"Could not save the settings:\n{exc}",
                                 parent=self)
            return
        self.saved_path = path
        self.destroy()
        self.app.apply_settings(path)

    def cancel(self) -> None:
        if self.first_run:
            messagebox.showinfo(
                "ImageForge setup", "ImageForge will use the local addresses "
                "for now. You can run setup at any time with Settings….",
                parent=self)
        self.destroy()
