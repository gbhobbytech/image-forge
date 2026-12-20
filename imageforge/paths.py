"""Per-user locations for settings and run data.

The program folder may be read-only (an installed app bundle), so nothing
the user changes is stored there:

    settings   Linux   $XDG_CONFIG_HOME/imageforge  (~/.config/imageforge)
               macOS   ~/Library/Application Support/ImageForge
               Windows %APPDATA%\\ImageForge
    run data   Linux   $XDG_DATA_HOME/imageforge     (~/.local/share/imageforge)
               macOS   ~/Library/Application Support/ImageForge
               Windows %LOCALAPPDATA%\\ImageForge

``IMAGEFORGE_CONFIG_DIR`` and ``IMAGEFORGE_DATA_DIR`` override them (used by
the test suite and for portable installs).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DIR_NAME = "imageforge"


def _base(env_var: str, *, windows_var: str, xdg_var: str,
          xdg_default: str) -> Path:
    override = os.environ.get(env_var)
    if override:
        return Path(override).expanduser()
    home = Path.home()
    if sys.platform == "win32":
        root = os.environ.get(windows_var)
        return (Path(root) if root else home / "AppData" / "Roaming") / \
            "ImageForge"
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "ImageForge"
    root = os.environ.get(xdg_var)
    return (Path(root) if root else home / xdg_default) / APP_DIR_NAME


def user_config_dir() -> Path:
    return _base("IMAGEFORGE_CONFIG_DIR", windows_var="APPDATA",
                 xdg_var="XDG_CONFIG_HOME", xdg_default=".config")


def user_data_dir() -> Path:
    return _base("IMAGEFORGE_DATA_DIR", windows_var="LOCALAPPDATA",
                 xdg_var="XDG_DATA_HOME", xdg_default=".local/share")


def user_config_path() -> Path:
    return user_config_dir() / "config.json"


def user_workflows_dir() -> Path:
    """Extra templates (``*.template.json``) are loaded from here too."""
    return user_config_dir() / "workflows"


def default_runs_dir() -> Path:
    return user_data_dir() / "runs"
