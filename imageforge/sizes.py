"""Image size presets: quality tier x aspect ratio x orientation.

Standard sizes are SDXL's native ~1 megapixel training resolutions. Fast is
~0.6 MP (quickest); High is ~1.4-1.5 MP (measured on an RTX 2060 Super:
Fast ~10 s, Standard ~17-19 s, High ~25-37 s per 24-step image). All values
are multiples of 32. Landscape sizes are listed; portrait swaps them.
"""

from __future__ import annotations

import math

QUALITIES = ("fast", "standard", "high")
ASPECTS = ("1:1", "4:3", "16:9")
ORIENTATIONS = ("landscape", "portrait")

SIZE_PRESETS: dict[str, dict[str, tuple[int, int]]] = {
    "fast":     {"1:1": (768, 768),   "4:3": (896, 672),
                 "16:9": (1024, 576)},
    "standard": {"1:1": (1024, 1024), "4:3": (1152, 896),
                 "16:9": (1344, 768)},
    "high":     {"1:1": (1216, 1216), "4:3": (1344, 1024),
                 "16:9": (1600, 896)},
}

QUALITY_LABELS = {"fast": "Fast", "standard": "Standard", "high": "High"}
ORIENTATION_LABELS = {"landscape": "Landscape", "portrait": "Portrait"}


def preset_size(quality: str, aspect: str,
                orientation: str = "landscape") -> tuple[int, int]:
    """(width, height) for a preset. 1:1 ignores orientation."""
    if quality not in SIZE_PRESETS:
        raise ValueError(f"quality must be one of {QUALITIES}")
    if aspect not in SIZE_PRESETS[quality]:
        raise ValueError(f"aspect must be one of {ASPECTS}")
    if orientation not in ORIENTATIONS:
        raise ValueError(f"orientation must be one of {ORIENTATIONS}")
    w, h = SIZE_PRESETS[quality][aspect]
    return (h, w) if orientation == "portrait" and w != h else (w, h)


def resolve_size(gen: dict) -> tuple[int, int]:
    """Run size from the generation config.

    Explicit ``width``/``height`` win; otherwise the preset is used.
    """
    w, h = preset_size(gen.get("quality", "fast"), gen.get("aspect", "1:1"),
                       gen.get("orientation", "landscape"))
    return int(gen.get("width") or w), int(gen.get("height") or h)


def nearest_preset(width: int, height: int,
                   quality: str) -> tuple[str, str, tuple[int, int]]:
    """Preset whose aspect ratio is closest to an image's (log distance)."""
    target = math.log(width / height)
    best = None
    for aspect in ASPECTS:
        for orientation in ORIENTATIONS:
            if aspect == "1:1" and orientation == "portrait":
                continue
            w, h = preset_size(quality, aspect, orientation)
            d = abs(math.log(w / h) - target)
            if best is None or d < best[0]:
                best = (d, aspect, orientation, (w, h))
    return best[1], best[2], best[3]


def crop_fraction(src_w: int, src_h: int, dst_w: int, dst_h: int) -> float:
    """Fraction of the source discarded by a centre crop to dst's ratio."""
    src, dst = src_w / src_h, dst_w / dst_h
    keep = dst / src if src > dst else src / dst
    return max(0.0, 1.0 - keep)


def describe(width: int, height: int) -> str:
    return f"{width} × {height} px · {width * height / 1e6:.1f} MP"
