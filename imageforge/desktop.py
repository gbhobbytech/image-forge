"""Application icon and Linux desktop integration.

The window icon is set from the PNGs in ``assets/``. On Linux, docks and
task bars (GNOME, KDE, COSMIC, ...) take the icon from a ``.desktop``
launcher whose ``StartupWMClass`` matches the window's class, so
``imageforge install-desktop`` installs the icon into the user's icon theme
and adds a launcher to the application menu.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_ID = "imageforge"
# Tk turns className "imageforge" into WM_CLASS ("imageforge",
# "Imageforge"): the class matches StartupWMClass below, and the instance
# matches the desktop file name (a fallback some docks use).
TK_CLASS_NAME = APP_ID
WM_CLASS = "Imageforge"
ICON_SIZES = (16, 24, 32, 48, 64, 128, 256, 512)
WINDOW_ICON_SIZES = (16, 32, 48, 64, 128, 256)


def icon_path(size: int) -> Path:
    return ASSETS / f"icon-{size}.png"


def set_window_icon(root) -> bool:
    """Give a Tk root (and its later dialogs) the app icon. Never raises."""
    import tkinter as tk
    photos = []
    for size in WINDOW_ICON_SIZES:
        try:
            photos.append(tk.PhotoImage(master=root, file=str(icon_path(size))))
        except (tk.TclError, OSError):
            continue
    if not photos:
        return False
    try:
        root.iconphoto(True, *photos)
    except tk.TclError:
        return False
    root._imageforge_icons = photos       # keep references alive
    return True


# ------------------------------------------------------- Linux launcher

def _data_home() -> Path:
    root = os.environ.get("XDG_DATA_HOME")
    return Path(root) if root else Path.home() / ".local" / "share"


def desktop_file_path() -> Path:
    return _data_home() / "applications" / f"{APP_ID}.desktop"


def _icon_targets() -> list[tuple[Path, Path]]:
    hicolor = _data_home() / "icons" / "hicolor"
    pairs = [(icon_path(s), hicolor / f"{s}x{s}" / "apps" / f"{APP_ID}.png")
             for s in ICON_SIZES]
    pairs.append((ASSETS / "icon.svg",
                  hicolor / "scalable" / "apps" / f"{APP_ID}.svg"))
    return pairs


def _exec_quote(arg: str) -> str:
    """Quote one argument for a desktop entry's Exec key."""
    if not any(c in arg for c in ' \t\n"\'\\><~|&;$*?#()`'):
        return arg
    escaped = "".join("\\" + c if c in '"`$\\' else c for c in arg)
    return f'"{escaped}"'


def desktop_entry(launcher: Path) -> str:
    # In a desktop file, a literal % in Exec must be written as %%.
    command = _exec_quote(str(launcher)).replace("%", "%%")
    return "\n".join([
        "[Desktop Entry]",
        "Type=Application",
        "Name=ImageForge",
        "GenericName=Image generator",
        "Comment=Autonomous local image generation, evaluation and "
        "refinement",
        f"Exec={command} gui",
        f"Icon={APP_ID}",
        "Terminal=false",
        "Categories=Graphics;",
        f"StartupWMClass={WM_CLASS}",
        "",
    ])


def install_desktop(launcher: Path | None = None) -> list[Path]:
    """Install the icon theme files and the launcher; returns their paths."""
    launcher = launcher or PROJECT_ROOT / "imageforge.sh"
    written = []
    for src, dest in _icon_targets():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        written.append(dest)
    entry = desktop_file_path()
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text(desktop_entry(launcher), encoding="utf-8")
    entry.chmod(0o755)
    written.append(entry)
    _refresh_caches()
    return written


def remove_desktop() -> list[Path]:
    removed = []
    for _, dest in _icon_targets():
        if dest.exists():
            dest.unlink()
            removed.append(dest)
    entry = desktop_file_path()
    if entry.exists():
        entry.unlink()
        removed.append(entry)
    _refresh_caches()
    return removed


def _refresh_caches() -> None:
    """Best effort: most desktops notice the changes without this."""
    for cmd in (["update-desktop-database", str(desktop_file_path().parent)],
                ["gtk-update-icon-cache", "-f", "-t",
                 str(_data_home() / "icons" / "hicolor")]):
        if shutil.which(cmd[0]):
            subprocess.run(cmd, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=False)


def supported() -> bool:
    return sys.platform.startswith("linux") or "bsd" in sys.platform
