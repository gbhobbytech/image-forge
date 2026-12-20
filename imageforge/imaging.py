"""Image utilities: decoded-pixel hashing and PNG metadata.

Pixel hashes identify identical images even when their files differ (for
example ComfyUI writes a different filename and embedded metadata for a
cached result). Pillow is used when installed; otherwise the PNG image data
is decompressed with the standard library, which excludes all metadata.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
import zlib

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class ImageDataError(ValueError):
    """Raised for unreadable image data."""


def pixel_hash(data: bytes) -> str:
    """SHA-256 of the decoded pixels (plus dimensions), not the file bytes."""
    try:
        from PIL import Image  # optional
    except ImportError:
        Image = None
    if Image is not None:
        try:
            with Image.open(io.BytesIO(data)) as im:
                im = im.convert("RGBA")
                h = hashlib.sha256(f"{im.width}x{im.height}:".encode())
                h.update(im.tobytes())
                return "px:" + h.hexdigest()
        except Exception as exc:  # noqa: BLE001
            raise ImageDataError(f"cannot decode image: {exc}") from exc
    return "png:" + _png_data_hash(data)


def _png_data_hash(data: bytes) -> str:
    """Hash of IHDR + decompressed IDAT stream (stdlib only)."""
    chunks = list(iter_png_chunks(data))
    ihdr = next((d for k, d in chunks if k == b"IHDR"), None)
    if ihdr is None:
        raise ImageDataError("PNG has no IHDR chunk")
    try:
        raw = zlib.decompress(b"".join(d for k, d in chunks if k == b"IDAT"))
    except zlib.error as exc:
        raise ImageDataError(f"corrupt PNG image data: {exc}") from exc
    return hashlib.sha256(ihdr + raw).hexdigest()


def iter_png_chunks(data: bytes):
    if not data.startswith(PNG_SIGNATURE):
        raise ImageDataError("not a PNG file")
    pos = len(PNG_SIGNATURE)
    while pos + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        yield kind, data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b"IEND":
            break


def png_text(data: bytes) -> dict[str, str]:
    """tEXt / iTXt metadata from a PNG (ComfyUI stores 'prompt' here)."""
    out: dict[str, str] = {}
    try:
        for kind, chunk in iter_png_chunks(data):
            if kind == b"tEXt" and b"\x00" in chunk:
                k, v = chunk.split(b"\x00", 1)
                out[k.decode("latin-1")] = v.decode("latin-1")
            elif kind == b"iTXt":
                k, rest = chunk.split(b"\x00", 1)
                flag, _method = rest[0], rest[1]
                rest = rest[2:]
                _lang, rest = rest.split(b"\x00", 1)
                _tkey, text = rest.split(b"\x00", 1)
                if flag:
                    text = zlib.decompress(text)
                out[k.decode("utf-8")] = text.decode("utf-8")
    except (ImageDataError, ValueError, IndexError, zlib.error):
        pass
    return out


def embedded_input(data: bytes, node_id: str, input_name: str):
    """Value of a node input in the API workflow embedded by SaveImage."""
    text = png_text(data).get("prompt")
    if not text:
        return None
    try:
        return json.loads(text)[node_id]["inputs"][input_name]
    except (ValueError, KeyError, TypeError):
        return None
