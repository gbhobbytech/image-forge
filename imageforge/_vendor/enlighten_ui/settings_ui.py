"""
Reusable appearance settings dialog for Enlighten UI.
"""

import tkinter as tk
from tkinter import ttk


class AppearanceSettingsDialog(tk.Toplevel):
    """
    Reusable appearance settings dialog.

    Applications provide a parent window and a ThemeManager.
    """

    def __init__(self, parent, theme):
        super().__init__(parent)

        self.parent = parent
        self.theme = theme

        self.title("Appearance Settings")
        self.resizable(False, False)
        self.transient(parent)

        self._build_ui()

        self.protocol("WM_DELETE_WINDOW", self._close)

        self.update_idletasks()
        self._centre_on_parent()

        self.grab_set()
        self.focus_set()

    def _centre_on_parent(self):
        self.update_idletasks()

        width = self.winfo_width()
        height = self.winfo_height()

        parent_x = self.parent.winfo_rootx()
        parent_y = self.parent.winfo_rooty()
        parent_width = self.parent.winfo_width()
        parent_height = self.parent.winfo_height()

        x = parent_x + (parent_width - width) // 2
        y = parent_y + (parent_height - height) // 2

        self.geometry(f"+{x}+{y}")

    def _build_ui(self):
        container = ttk.Frame(
            self,
            padding=20,
        )
        container.pack(
            fill="both",
            expand=True,
        )

        ttk.Label(
            container,
            text="Appearance",
            style="Heading.TLabel",
        ).grid(
            row=0,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(0, 16),
        )

        # Theme
        ttk.Label(
            container,
            text="Theme",
        ).grid(
            row=1,
            column=0,
            sticky="w",
            padx=(0, 18),
            pady=6,
        )

        self.appearance_var = tk.StringVar(
            value=self.theme.appearance.capitalize()
        )

        # Radio buttons rather than a combobox: a combobox list is a
        # separate popup window that some Wayland desktops (for example
        # COSMIC, through XWayland) place at the top-left of the screen
        # instead of under the control.
        appearance_frame = ttk.Frame(container)
        appearance_frame.grid(
            row=1,
            column=1,
            sticky="w",
            pady=6,
        )

        for index, option in enumerate(
            (
                "Light",
                "Dark",
                "System",
            )
        ):
            ttk.Radiobutton(
                appearance_frame,
                text=option,
                value=option,
                variable=self.appearance_var,
                command=self._apply_appearance,
            ).pack(
                side="left",
                padx=(0 if index == 0 else 12, 0),
            )

        # Font size
        ttk.Label(
            container,
            text="Font size",
        ).grid(
            row=2,
            column=0,
            sticky="w",
            padx=(0, 18),
            pady=6,
        )

        self.font_size_var = tk.IntVar(
            value=self.theme.font_size
        )

        font_spinbox = ttk.Spinbox(
            container,
            from_=8,
            to=16,
            increment=1,
            width=8,
            textvariable=self.font_size_var,
            command=self._apply_font_size,
        )
        font_spinbox.grid(
            row=2,
            column=1,
            sticky="w",
            pady=6,
        )

        font_spinbox.bind(
            "<Return>",
            lambda event: self._apply_font_size(),
        )
        font_spinbox.bind(
            "<FocusOut>",
            lambda event: self._apply_font_size(),
        )

        # Interface scale
        ttk.Label(
            container,
            text="Interface scale",
        ).grid(
            row=3,
            column=0,
            sticky="w",
            padx=(0, 18),
            pady=6,
        )

        scale_frame = ttk.Frame(container)
        scale_frame.grid(
            row=3,
            column=1,
            sticky="w",
            pady=6,
        )

        self.interface_scale_var = tk.IntVar(
            value=round(
                self.theme.interface_scale * 100
            )
        )

        scale_spinbox = ttk.Spinbox(
            scale_frame,
            from_=80,
            to=140,
            increment=10,
            width=8,
            textvariable=self.interface_scale_var,
            command=self._apply_interface_scale,
        )
        scale_spinbox.pack(
            side="left"
        )

        ttk.Label(
            scale_frame,
            text="%",
            style="Muted.TLabel",
        ).pack(
            side="left",
            padx=(4, 0),
        )

        scale_spinbox.bind(
            "<Return>",
            lambda event: self._apply_interface_scale(),
        )
        scale_spinbox.bind(
            "<FocusOut>",
            lambda event: self._apply_interface_scale(),
        )

        # Separator
        ttk.Separator(
            container,
            orient="horizontal",
        ).grid(
            row=4,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(16, 14),
        )

        # Buttons
        button_frame = ttk.Frame(container)
        button_frame.grid(
            row=5,
            column=0,
            columnspan=2,
            sticky="ew",
        )

        ttk.Button(
            button_frame,
            text="Reset to Defaults",
            style="Secondary.TButton",
            command=self._reset,
        ).pack(
            side="left"
        )

        ttk.Button(
            button_frame,
            text="Close",
            style="Primary.TButton",
            command=self._close,
        ).pack(
            side="right"
        )

        container.columnconfigure(
            1,
            weight=1,
        )

    def _apply_appearance(self, event=None):
        appearance = self.appearance_var.get().lower()

        self.theme.set_appearance(
            appearance
        )

    def _apply_font_size(self):
        try:
            value = int(
                self.font_size_var.get()
            )

            value = max(
                8,
                min(16, value),
            )

            self.font_size_var.set(value)

            self.theme.set_font_size(
                value
            )

        except (ValueError, tk.TclError):
            self.font_size_var.set(
                self.theme.font_size
            )

    def _apply_interface_scale(self):
        try:
            percentage = int(
                self.interface_scale_var.get()
            )

            percentage = max(
                80,
                min(140, percentage),
            )

            self.interface_scale_var.set(
                percentage
            )

            self.theme.set_interface_scale(
                percentage / 100.0
            )

        except (ValueError, tk.TclError):
            self.interface_scale_var.set(
                round(
                    self.theme.interface_scale * 100
                )
            )

    def _reset(self):
        self.theme.reset_settings()

        self.appearance_var.set(
            self.theme.appearance.capitalize()
        )

        self.font_size_var.set(
            self.theme.font_size
        )

        self.interface_scale_var.set(
            round(
                self.theme.interface_scale * 100
            )
        )

    def _close(self):
        self.grab_release()
        self.destroy()
