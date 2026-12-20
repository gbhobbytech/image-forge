"""
Windows platform helpers.
"""

import os
from pathlib import Path


def get_config_dir() -> Path:
    """
    Return the Enlighten UI configuration directory on Windows.
    """
    appdata = os.environ.get("APPDATA")

    if appdata:
        return Path(appdata) / "Enlighten UI"

    return Path.home() / "AppData" / "Roaming" / "Enlighten UI"


def get_system_appearance() -> str:
    """
    Return the Windows application appearance preference.

    Falls back safely to "light".
    """
    try:
        import winreg

        key_path = (
            r"Software\Microsoft\Windows\CurrentVersion"
            r"\Themes\Personalize"
        )

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            key_path,
        ) as key:
            value, _ = winreg.QueryValueEx(
                key,
                "AppsUseLightTheme",
            )

        return "light" if int(value) else "dark"

    except (OSError, ImportError, ValueError):
        return "light"
