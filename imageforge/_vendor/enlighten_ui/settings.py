"""
Persistent appearance settings for Enlighten UI.
"""

import json
import re
from pathlib import Path

from .platform import get_config_dir


DEFAULT_SETTINGS = {
    "appearance": "light",
    "font_size": 10,
    "interface_scale": 1.0,
}


def _safe_app_name(app_name: str) -> str:
    """
    Convert an application name into a safe filename.
    """
    name = app_name.strip().lower()
    name = re.sub(r"[^a-z0-9]+", "-", name)
    name = name.strip("-")

    return name or "application"


class SettingsStore:
    """
    Load and save Enlighten UI appearance settings.
    """

    def __init__(self, app_name: str):
        self.app_name = app_name

        config_dir = get_config_dir()
        filename = f"{_safe_app_name(app_name)}.json"

        self.path: Path = config_dir / filename

    def load(self) -> dict:
        """
        Load settings.

        Invalid or missing settings safely fall back to defaults.
        """
        settings = DEFAULT_SETTINGS.copy()

        if not self.path.exists():
            return settings

        try:
            data = json.loads(
                self.path.read_text(encoding="utf-8")
            )

            if isinstance(data, dict):
                settings.update(data)

        except (OSError, json.JSONDecodeError):
            pass

        return self._validate(settings)

    def save(self, settings: dict) -> None:
        """
        Persist settings to disk.
        """
        validated = self._validate(settings)

        try:
            self.path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            self.path.write_text(
                json.dumps(
                    validated,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )

        except OSError:
            # Appearance persistence must never prevent
            # an application from running.
            pass

    def _validate(self, settings: dict) -> dict:
        appearance = str(
            settings.get("appearance", "light")
        ).lower()

        if appearance not in {"light", "dark", "system"}:
            appearance = "light"

        try:
            font_size = int(
                settings.get("font_size", 10)
            )
        except (TypeError, ValueError):
            font_size = 10

        font_size = max(8, min(24, font_size))

        try:
            interface_scale = float(
                settings.get("interface_scale", 1.0)
            )
        except (TypeError, ValueError):
            interface_scale = 1.0

        interface_scale = max(
            0.5,
            min(2.0, interface_scale),
        )

        return {
            "appearance": appearance,
            "font_size": font_size,
            "interface_scale": interface_scale,
        }
