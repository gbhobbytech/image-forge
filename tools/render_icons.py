#!/usr/bin/env python3
"""Render imageforge/assets/icon.svg to the PNG sizes and a Windows .ico.

    python3 tools/render_icons.py

Needs librsvg through PyGObject (Debian/Ubuntu: python3-gi and
gir1.2-rsvg-2.0, usually already installed) and Pillow. Only needed
when the SVG changes; the rendered files are committed. For a macOS .icns,
run ``iconutil`` on the PNGs on a Mac.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "imageforge" / "assets"
SIZES = (16, 24, 32, 48, 64, 128, 256, 512)
ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)


def render(svg: Path, size: int) -> bytes:
    """PNG bytes of the SVG drawn at size x size (librsvg, no cairo)."""
    import gi
    gi.require_version("Rsvg", "2.0")
    from gi.repository import Rsvg

    text = svg.read_text(encoding="utf-8")
    old = 'width="512" height="512"'
    if old not in text:
        raise SystemExit(f"{svg}: expected {old} on the <svg> element")
    # Scale through the viewBox so every size is drawn, not resampled.
    text = text.replace(old, f'width="{size}" height="{size}"', 1)
    handle = Rsvg.Handle.new_from_data(text.encode("utf-8"))
    ok, data = handle.get_pixbuf().save_to_bufferv("png", [], [])
    if not ok:
        raise SystemExit(f"could not render {size} px")
    return data


def main() -> int:
    from PIL import Image
    svg = ASSETS / "icon.svg"
    images = {}
    for size in SIZES:
        data = render(svg, size)
        (ASSETS / f"icon-{size}.png").write_bytes(data)
        images[size] = Image.open(io.BytesIO(data)).convert("RGBA")
    images[256].save(ASSETS / "imageforge.ico",
                     sizes=[(s, s) for s in ICO_SIZES],
                     append_images=[images[s] for s in ICO_SIZES])
    print(f"Wrote {len(SIZES)} PNGs and imageforge.ico to "
          f"{ASSETS.relative_to(ASSETS.parents[1])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
