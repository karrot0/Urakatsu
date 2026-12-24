"""Images placed over a page (Photoshop's Place): the picture as uploaded, and its drawing on the page.

A placed image is a raster layer of kind ``image``. Like every raster layer its ``source`` asset is the
layer's pixels at the page's size, so the renderer, the stages and the exporters need to know nothing
about it. It also keeps the picture itself (:data:`ORIGINAL`) and its frame (the layer's geometry: the
picture's top left, top right, bottom right and bottom left corners on the page), and is drawn again
from those whenever the frame changes, so scaling it down and back up loses nothing.
"""

from __future__ import annotations

import io
import math
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps

from urakatsu.core import codecs

# The asset role of the picture as it was placed.
ORIGINAL = "original"
# Formats stored as uploaded: what every browser shows, so the canvas can draw the picture while it moves.
_KEPT = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
_EXIF_ORIENTATION = 0x0112
# How far off the page a corner may lie, in page sizes.
_REACH = 50

Corner = tuple[float, float]


def read_picture(data: bytes) -> tuple[Image.Image, bytes, str]:
    """An uploaded picture upright with its transparency (RGBA), and the bytes and media type to store."""
    try:
        opened = codecs.open_page(data)
        opened.load()
        media_type = _KEPT.get(opened.format or "")
        upright = opened.getexif().get(_EXIF_ORIENTATION, 1) == 1
        kept = media_type is not None and upright and not getattr(opened, "is_animated", False)
        image = ImageOps.exif_transpose(opened) or opened
        if image.mode.startswith("I;16"):
            image = Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))
        if image.mode != "RGBA":
            image = image.convert("RGBA") if image.has_transparency_data else image.convert("RGB").convert("RGBA")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise ValueError("this file is not an image Urakatsu can read") from error
    if kept:
        return image, data, media_type
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=3)
    return image, buffer.getvalue(), "image/png"


def centred(size: tuple[int, int], page: tuple[int, int]) -> list[Corner]:
    """The frame a new picture gets: its own size in the middle of the page, made smaller if it does not fit."""
    scale = min(1.0, page[0] / size[0], page[1] / size[1])
    width, height = max(1.0, size[0] * scale), max(1.0, size[1] * scale)
    x, y = float(round((page[0] - width) / 2)), float(round((page[1] - height) / 2))
    return [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]


def checked_frame(frame: Sequence[Corner], page: tuple[int, int]) -> list[Corner]:
    """``frame`` as four corners, or ``ValueError`` when no picture can be drawn in it."""
    corners = [(float(x), float(y)) for x, y in frame]
    if len(corners) != 4:
        raise ValueError("a placed image has four corners")
    reach = _REACH * max(page)
    if any(not (math.isfinite(x) and math.isfinite(y)) or abs(x) > reach or abs(y) > reach for x, y in corners):
        raise ValueError("the image's corners are too far off the page")
    (x0, y0), (x1, y1), _, (x3, y3) = corners
    if abs((x1 - x0) * (y3 - y0) - (y1 - y0) * (x3 - x0)) < 1.0:
        raise ValueError("the image's frame has no area")
    return corners


def draw(picture: Image.Image, frame: Sequence[Corner], page: tuple[int, int]) -> Image.Image:
    """``picture`` (RGBA) in ``frame`` on a clear page. The fourth corner follows from the other three."""
    (x0, y0), (x1, y1), _, (x3, y3) = frame
    width, height = math.hypot(x1 - x0, y1 - y0), math.hypot(x3 - x0, y3 - y0)
    # Shrink with a proper filter first (the affine step below only looks at the nearest pixels).
    small = (max(1, min(picture.width, round(width))), max(1, min(picture.height, round(height))))
    if small != picture.size:
        picture = picture.resize(small, Image.Resampling.LANCZOS)
    whole = [round(v) for v in (x0, y0, x1, y3)]
    upright = y0 == y1 and x0 == x3 and x1 > x0 and y3 > y0
    out = Image.new("RGBA", page, (0, 0, 0, 0))
    if upright and picture.size == (whole[2] - whole[0], whole[3] - whole[1]) and all(abs(v - w) < 0.01 for v, w in zip((x0, y0), whole)):
        out.paste(picture, (whole[0], whole[1]))  # pixel for pixel
        return out
    # A clear pixel all round smooths the edges of a turned picture.
    framed = Image.new("RGBA", (picture.width + 2, picture.height + 2), (0, 0, 0, 0))
    framed.paste(picture, (1, 1))
    # Page coordinates back to the picture's: the inverse of (u, v) -> corner + u * across + v * down.
    ax, ay = (x1 - x0) / picture.width, (y1 - y0) / picture.width
    bx, by = (x3 - x0) / picture.height, (y3 - y0) / picture.height
    det = ax * by - ay * bx
    a, b, d, e = by / det, -bx / det, -ay / det, ax / det
    # Only the part of the page the picture is on (a pixel more for its soft edge).
    xs = [x0, x1, x3, x1 + x3 - x0]
    ys = [y0, y1, y3, y1 + y3 - y0]
    left, top = max(0, math.floor(min(xs)) - 1), max(0, math.floor(min(ys)) - 1)
    right, bottom = min(page[0], math.ceil(max(xs)) + 1), min(page[1], math.ceil(max(ys)) + 1)
    if right <= left or bottom <= top:
        return out  # wholly off the page
    shift = (a * (left - x0) + b * (top - y0) + 1.0, d * (left - x0) + e * (top - y0) + 1.0)
    drawn = framed.transform(
        (right - left, bottom - top), Image.Transform.AFFINE, (a, b, shift[0], d, e, shift[1]), resample=Image.Resampling.BICUBIC
    )
    out.paste(drawn, (left, top))
    return out
