"""
ttk style configuration for Enlighten UI.
"""

from tkinter import ttk


def configure_styles(
    style: ttk.Style,
    palette,
    typography,
    scale: float = 1.0,
) -> None:
    """
    Configure Enlighten semantic ttk styles.
    """

    pad_x = round(12 * scale)
    pad_y = round(7 * scale)
    small_pad_x = round(8 * scale)
    small_pad_y = round(5 * scale)

    # Use clam because it gives us much more control over ttk colours
    # while remaining available across the major desktop platforms.
    try:
        style.theme_use("clam")
    except Exception:
        pass

    # ------------------------------------------------------------------
    # Base styles
    # ------------------------------------------------------------------

    style.configure(
        ".",
        font=typography.body,
        background=palette.background,
        foreground=palette.text,
    )

    style.configure(
        "TFrame",
        background=palette.background,
    )

    style.configure(
        "Surface.TFrame",
        background=palette.surface,
    )

    style.configure(
        "Card.TFrame",
        background=palette.surface,
        relief="solid",
        borderwidth=1,
    )

    # ------------------------------------------------------------------
    # Labels
    # ------------------------------------------------------------------

    style.configure(
        "TLabel",
        background=palette.background,
        foreground=palette.text,
        font=typography.body,
    )

    style.configure(
        "Surface.TLabel",
        background=palette.surface,
        foreground=palette.text,
    )

    style.configure(
        "HeadingLarge.TLabel",
        background=palette.background,
        foreground=palette.text,
        font=typography.heading_large,
    )

    style.configure(
        "Heading.TLabel",
        background=palette.background,
        foreground=palette.text,
        font=typography.heading,
    )

    style.configure(
        "Subheading.TLabel",
        background=palette.background,
        foreground=palette.text,
        font=typography.subheading,
    )

    style.configure(
        "Muted.TLabel",
        background=palette.background,
        foreground=palette.text_muted,
        font=typography.body,
    )

    style.configure(
        "SurfaceSubheading.TLabel",
        background=palette.surface,
        foreground=palette.text,
        font=typography.subheading,
    )

    style.configure(
        "SurfaceMuted.TLabel",
        background=palette.surface,
        foreground=palette.text_muted,
        font=typography.body,
    )

    # ------------------------------------------------------------------
    # Buttons
    # ------------------------------------------------------------------

    style.configure(
        "Primary.TButton",
        background=palette.primary,
        foreground=palette.text_inverse,
        font=typography.body_bold,
        padding=(pad_x, pad_y),
        borderwidth=0,
    )

    style.map(
        "Primary.TButton",
        background=[
            ("disabled", palette.disabled_bg),
            ("pressed", palette.primary_pressed),
            ("active", palette.primary_hover),
        ],
        foreground=[
            ("disabled", palette.disabled_fg),
            ("!disabled", palette.text_inverse),
        ],
    )

    style.configure(
        "Secondary.TButton",
        background=palette.surface_alt,
        foreground=palette.text,
        font=typography.body_bold,
        padding=(pad_x, pad_y),
        borderwidth=1,
        relief="solid",
    )

    style.map(
        "Secondary.TButton",
        background=[
            ("disabled", palette.disabled_bg),
            ("pressed", palette.border),
            ("active", palette.surface),
        ],
        foreground=[
            ("disabled", palette.disabled_fg),
            ("!disabled", palette.text),
        ],
    )

    style.configure(
        "Accent.TButton",
        background=palette.accent,
        foreground=palette.text_inverse,
        font=typography.body_bold,
        padding=(pad_x, pad_y),
        borderwidth=0,
    )

    style.map(
        "Accent.TButton",
        background=[
            ("disabled", palette.disabled_bg),
            ("pressed", palette.accent_hover),
            ("active", palette.accent_hover),
        ],
        foreground=[
            ("disabled", palette.disabled_fg),
            ("!disabled", palette.text_inverse),
        ],
    )

    style.configure(
        "Danger.TButton",
        background=palette.danger,
        foreground=palette.text_inverse,
        font=typography.body_bold,
        padding=(pad_x, pad_y),
        borderwidth=0,
    )

    style.map(
        "Danger.TButton",
        background=[
            ("disabled", palette.disabled_bg),
            ("active", palette.danger),
        ],
        foreground=[
            ("disabled", palette.disabled_fg),
            ("!disabled", palette.text_inverse),
        ],
    )

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------

    style.configure(
        "TEntry",
        fieldbackground=palette.surface,
        foreground=palette.text,
        insertcolor=palette.text,
        bordercolor=palette.border,
        lightcolor=palette.border,
        darkcolor=palette.border,
        padding=(small_pad_x, small_pad_y),
    )

    style.map(
        "TEntry",
        bordercolor=[
            ("focus", palette.focus),
        ],
        fieldbackground=[
            ("disabled", palette.disabled_bg),
        ],
        foreground=[
            ("disabled", palette.disabled_fg),
        ],
    )

    style.configure(
        "TSpinbox",
        fieldbackground=palette.surface,
        background=palette.surface,
        foreground=palette.text,
        insertcolor=palette.text,
        arrowcolor=palette.text,
        bordercolor=palette.border,
        lightcolor=palette.border,
        darkcolor=palette.border,
        padding=(small_pad_x, small_pad_y),
    )

    style.map(
        "TSpinbox",
        fieldbackground=[
            ("disabled", palette.disabled_bg),
            ("readonly", palette.surface),
            ("!disabled", palette.surface),
        ],
        foreground=[
            ("disabled", palette.disabled_fg),
            ("readonly", palette.text),
            ("!disabled", palette.text),
        ],
        bordercolor=[
            ("focus", palette.focus),
        ],
        arrowcolor=[
            ("disabled", palette.disabled_fg),
            ("!disabled", palette.text),
        ],
    )

    style.configure(
        "TCombobox",
        fieldbackground=palette.surface,
        background=palette.surface,
        foreground=palette.text,
        arrowcolor=palette.text,
        bordercolor=palette.border,
        padding=(small_pad_x, small_pad_y),
    )

    style.map(
        "TCombobox",
        fieldbackground=[
            ("readonly", palette.surface),
            ("disabled", palette.disabled_bg),
        ],
        foreground=[
            ("disabled", palette.disabled_fg),
            ("readonly", palette.text),
        ],
        bordercolor=[
            ("focus", palette.focus),
        ],
    )

    # ------------------------------------------------------------------
    # Selection controls
    # ------------------------------------------------------------------

    style.configure(
        "TCheckbutton",
        background=palette.background,
        foreground=palette.text,
        font=typography.body,
    )

    style.map(
        "TCheckbutton",
        background=[
            ("active", palette.background),
        ],
        foreground=[
            ("disabled", palette.disabled_fg),
        ],
    )

    style.configure(
        "TRadiobutton",
        background=palette.background,
        foreground=palette.text,
        font=typography.body,
    )

    style.map(
        "TRadiobutton",
        background=[
            ("active", palette.background),
        ],
        foreground=[
            ("disabled", palette.disabled_fg),
        ],
    )

    # ------------------------------------------------------------------
    # Notebook
    # ------------------------------------------------------------------

    style.configure(
        "TNotebook",
        background=palette.background,
        borderwidth=0,
    )

    style.configure(
        "TNotebook.Tab",
        background=palette.surface_alt,
        foreground=palette.text_muted,
        font=typography.body_bold,
        padding=(pad_x, small_pad_y),
        borderwidth=0,
    )

    style.map(
        "TNotebook.Tab",
        background=[
            ("selected", palette.surface),
            ("active", palette.surface),
        ],
        foreground=[
            ("selected", palette.text),
            ("active", palette.text),
        ],
    )

    # ------------------------------------------------------------------
    # Separator
    # ------------------------------------------------------------------

    style.configure(
        "TSeparator",
        background=palette.border,
    )
