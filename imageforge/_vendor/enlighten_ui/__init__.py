"""
Enlighten UI

A lightweight presentation layer for Tkinter and ttk applications.
"""

from .settings_ui import AppearanceSettingsDialog
from .theme_manager import ThemeManager

__all__ = [
    "ThemeManager",
    "AppearanceSettingsDialog",
]

__version__ = "0.1.0"
