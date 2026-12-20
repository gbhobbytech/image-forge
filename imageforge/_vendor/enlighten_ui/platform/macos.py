"""
macOS platform helpers.
"""

import subprocess
from pathlib import Path


def get_config_dir() -> Path:
    """
    Return the Enlighten UI configuration directory on macOS.
    """
    return (
        Path.home()
        / "Library"
        / "Application Support"
        / "Enlighten UI"
    )


def get_system_appearance() -> str:
    """
    Return the macOS appearance preference.

    Falls back safely to "light".
    """
    try:
        result = subprocess.run(
            [
                "defaults",
                "read",
                "-g",
                "AppleInterfaceStyle",
            ],
            capture_output=True,
            text=True,
            timeout=1,
            check=False,
        )

        if "dark" in result.stdout.strip().lower():
            return "dark"

    except (OSError, subprocess.SubprocessError):
        pass

    return "light"
