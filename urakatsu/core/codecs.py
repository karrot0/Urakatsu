"""Page image formats beyond what Pillow reads and writes out of the box.

AVIF is native to Pillow (11.3 and later, libavif). JPEG XL comes from the ``pillow-jxl-plugin``
package, registered on first use: when it is missing, only JPEG XL pages fail, with a clear error,
and nothing else (startup included) is affected.

:func:`encode_page` is how exports write a page in one of :data:`EXPORT_FORMATS`; ``quality``
(1-100, default :data:`DEFAULT_QUALITY`) means what it means for JPEG and WebP: higher is larger
and closer to the original. PNG ignores it; JPEG XL at 100 is lossless.
"""

from __future__ import annotations

import io
import threading

from PIL import Image, features

DEFAULT_QUALITY = 90

# format name -> (Pillow format, file extension, media type)
EXPORT_FORMATS: dict[str, tuple[str, str, str]] = {
    "png": ("PNG", "png", "image/png"),
    "jpeg": ("JPEG", "jpg", "image/jpeg"),
    "webp": ("WEBP", "webp", "image/webp"),
    "avif": ("AVIF", "avif", "image/avif"),
    "jxl": ("JXL", "jxl", "image/jxl"),
}

_lock = threading.Lock()
_jxl: bool | None = None


class CodecUnavailable(ValueError):
    """A format needs a codec this installation does not have (a ValueError: the service answers it as a bad request)."""


def jxl_available() -> bool:
    """Registers the JPEG XL plugin with Pillow on the first call; whether it is installed."""
    global _jxl
    with _lock:
        if _jxl is None:
            try:
                import pillow_jxl  # noqa: F401 - importing registers the plugin with Pillow

                _jxl = True
            except ImportError:
                _jxl = False
        return _jxl


def avif_available() -> bool:
    return bool(features.check("avif"))


def require(name: str) -> None:
    """Raises :class:`CodecUnavailable` unless ``name`` (an :data:`EXPORT_FORMATS` key) can be written."""
    if name == "jxl" and not jxl_available():
        raise CodecUnavailable("JPEG XL needs the pillow-jxl-plugin package, which is not installed (uv add pillow-jxl-plugin)")
    if name == "avif" and not avif_available():
        raise CodecUnavailable("this Pillow build has no AVIF support (Pillow 11.3 or later with libavif)")


def register_decoders() -> None:
    """Makes JPEG XL pages readable when the plugin is there; a missing plugin shows up later as an unreadable file."""
    jxl_available()


def is_jxl(data: bytes) -> bool:
    """A JPEG XL codestream (``FF 0A``) or its ISO container."""
    return data[:2] == b"\xff\x0a" or data[:12] == b"\x00\x00\x00\x0cJXL \r\n\x87\n"


def open_page(data: bytes) -> Image.Image:
    """``data`` opened with Pillow, JPEG XL included; a JPEG XL file without the plugin says so."""
    register_decoders()
    if is_jxl(data) and not jxl_available():
        raise CodecUnavailable("JPEG XL pages need the pillow-jxl-plugin package, which is not installed")
    return Image.open(io.BytesIO(data))


def encode_page(image: Image.Image, name: str, quality: int = DEFAULT_QUALITY) -> bytes:
    """``image`` as ``name`` (an :data:`EXPORT_FORMATS` key) at ``quality``."""
    name = name.lower()
    if name not in EXPORT_FORMATS:
        raise ValueError(f"image format must be one of {', '.join(EXPORT_FORMATS)}")
    require(name)
    quality = max(1, min(100, int(quality)))
    fmt = EXPORT_FORMATS[name][0]
    buffer = io.BytesIO()
    if fmt == "PNG":
        image.save(buffer, format="PNG", compress_level=3)
    elif fmt == "JPEG":
        image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    elif fmt == "WEBP":
        image.save(buffer, format="WEBP", quality=quality, method=4)
    elif fmt == "AVIF":
        image.save(buffer, format="AVIF", quality=quality, speed=6)
    else:
        image.save(buffer, format="JXL", quality=quality, lossless=quality >= 100, effort=5)
    return buffer.getvalue()
