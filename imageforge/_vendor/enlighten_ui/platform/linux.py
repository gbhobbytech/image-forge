"""
Linux platform helpers.
"""

import os
import subprocess
from pathlib import Path


def get_config_dir() -> Path:
    """
    Return the Enlighten UI configuration directory on Linux.

    Respects XDG_CONFIG_HOME where available.
    """
    xdg_config_home = os.environ.get("XDG_CONFIG_HOME")

    if xdg_config_home:
        return Path(xdg_config_home) / "enlighten-ui"

    return Path.home() / ".config" / "enlighten-ui"


def get_system_appearance() -> str:
    """
    Return the desktop appearance preference.

    Returns:
        "light" or "dark"

    Falls back safely to "light" if detection is unavailable.
    """
    try:
        result = subprocess.run(
            [
                "gsettings",
                "get",
                "org.gnome.desktop.interface",
                "color-scheme",
            ],
            capture_output=True,
            text=True,
            timeout=1,
            check=False,
        )

        value = result.stdout.strip().lower()

        if "dark" in value:
            return "dark"

    except (OSError, subprocess.SubprocessError):
        pass

    return "light"
