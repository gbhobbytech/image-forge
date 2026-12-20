"""
Base platform helpers for Enlighten UI.
"""

from pathlib import Path


def get_config_dir() -> Path:
    """
    Return a safe fallback user configuration directory.

    Platform-specific modules should normally override this.
    """
    return Path.home() / ".config" / "enlighten-ui"
