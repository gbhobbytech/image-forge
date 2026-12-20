"""
Typography definitions for Enlighten UI.
"""

from dataclasses import dataclass
from tkinter import font as tkfont


@dataclass(frozen=True)
class Typography:
    family: str
    base_size: int = 10

    @property
    def heading_large(self) -> tuple:
        return (self.family, self.base_size + 6, "bold")

    @property
    def heading(self) -> tuple:
        return (self.family, self.base_size + 3, "bold")

    @property
    def subheading(self) -> tuple:
        return (self.family, self.base_size + 1, "bold")

    @property
    def body(self) -> tuple:
        return (self.family, self.base_size)

    @property
    def body_bold(self) -> tuple:
        return (self.family, self.base_size, "bold")

    @property
    def small(self) -> tuple:
        return (self.family, max(8, self.base_size - 1))

    @property
    def small_bold(self) -> tuple:
        return (self.family, max(8, self.base_size - 1), "bold")


def _available_fonts(root) -> set[str]:
    return set(tkfont.families(root))


def choose_font_family(root) -> str:
    """
    Select a sensible UI font from those available on the host system.
    """

    available = _available_fonts(root)

    preferred = [
        "Aptos",
        "Segoe UI",
        "SF Pro Text",
        "Helvetica Neue",
        "Noto Sans",
        "DejaVu Sans",
    ]

    for family in preferred:
        if family in available:
            return family

    return "TkDefaultFont"


def create_typography(root, base_size: int = 10) -> Typography:
    return Typography(
        family=choose_font_family(root),
        base_size=base_size,
    )
