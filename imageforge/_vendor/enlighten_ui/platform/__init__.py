"""
Platform abstraction for Enlighten UI.
"""

import sys

from .base import get_config_dir as fallback_get_config_dir


def get_config_dir():
    if sys.platform.startswith("linux"):
        from .linux import get_config_dir
        return get_config_dir()

    if sys.platform == "win32":
        from .windows import get_config_dir
        return get_config_dir()

    if sys.platform == "darwin":
        from .macos import get_config_dir
        return get_config_dir()

    return fallback_get_config_dir()


def get_system_appearance() -> str:
    """
    Return the host operating system appearance preference.

    Unknown platforms safely fall back to light.
    """
    if sys.platform.startswith("linux"):
        from .linux import get_system_appearance
        return get_system_appearance()

    if sys.platform == "win32":
        from .windows import get_system_appearance
        return get_system_appearance()

    if sys.platform == "darwin":
        from .macos import get_system_appearance
        return get_system_appearance()

    return "light"
