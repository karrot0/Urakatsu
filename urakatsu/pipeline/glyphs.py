"""Per-region glyph masks: fitting to ink, disjoint ownership, scene assets, and neighbour blanking.

Ports Koharu's ``koharu_layout_highres::measure::glyph_mask``, ``suppress::disjoint``,
``stages::detect::layers::grown``, and ``stages::recognize::blank`` to NumPy/OpenCV, adapted for
every detector Urakatsu runs:

- Instance-mask detectors (RF-DETR Seg, Comic Text Detector, DBNet): clips stray mask specks far
  from the detection's box, combines the stroke-hugging mask with an Otsu ink-vs-paper split inside
  the block so missed thin strokes (``一``, ``ー``), cut-off glyph ends, and enclosed glyph counters
  are recovered, expands ``bbox`` over held cut-off glyphs, and dilates by 2 px per 1024 px of the
  page's long side for anti-aliased edges while keeping the paper/art between glyphs unmasked.
- Box-only detectors (Comic Text & Bubble Detector, or solid rectangular masks): when the box holds
  ink-vs-paper contrast, extracts the glyphs inside the box instead of keeping the solid rectangle;
  on a uniform synthetic canvas with no contrast, preserves the input mask unchanged.
- Overlapping blocks (``disjoint_glyphs``): assigns shared glyph pixels to the nearer box (and to
  the smaller box when inside both) so one block's mask never claims a neighbour's glyphs.
- Scene storage (``GLYPH_MASK = "glyph-mask"``): stored on each text/sound-effect ``Region`` entity
  as a cropped 8-bit PNG asset with ``x``, ``y``, ``page_width``, and ``page_height`` in metadata.
"""

from __future__ import annotations

import io
import math
from dataclasses import replace
from typing import Optional, Sequence

import cv2
import numpy as np
from PIL import Image

from urakatsu.core.results import LayoutDetection, LayoutMask
from urakatsu.pipeline.images import ImageCache
from urakatsu.scene import AssetInput, AssetMetadata, Edit, Snapshot

GLYPH_MASK = "glyph-mask"

# Paper uniformity rules (Koharu measure.rs: PAPER_TOLERANCE = 32, PLAIN_PAPER = 0.99).
PAPER_TOLERANCE = 32
PLAIN_PAPER = 0.99
# How far a block's cleanup/grown mask reaches past its glyph mask (Koharu layers.rs: GROW = 3).
GROW = 3


def scaled(per_1024: float, page_width: int, page_height: int) -> int:
    """``per_1024`` pixels per 1024 of the page's longer side, clamped to [1, 127]."""
    value = round((max(page_width, page_height) / 1024.0) * per_1024)
    return max(1, min(127, int(value)))


def valid_mask(mask: LayoutMask) -> bool:
    if mask.width <= 0 or mask.height <= 0:
        return False
    pixels = np.asarray(mask.pixels)
    return pixels.shape == (mask.height, mask.width) and bool(np.any(pixels))


def _crop_mask(canvas: np.ndarray, left: int, top: int, page_width: int, page_height: int) -> LayoutMask:
    """Tight non-zero sub-rectangle of ``canvas`` (placed at ``(left, top)`` on the page), clipped to the page."""
    if canvas.size == 0 or page_width <= 0 or page_height <= 0:
        return LayoutMask(x=0, y=0, width=0, height=0, pixels=np.zeros((0, 0), dtype=np.uint8))
    h, w = canvas.shape[:2]
    x0 = max(0, -left)
    y0 = max(0, -top)
    x1 = min(w, page_width - left)
    y1 = min(h, page_height - top)
    if x1 <= x0 or y1 <= y0:
        return LayoutMask(x=0, y=0, width=0, height=0, pixels=np.zeros((0, 0), dtype=np.uint8))
    sub = canvas[y0:y1, x0:x1]
    ys, xs = np.nonzero(sub)
    if ys.size == 0:
        return LayoutMask(x=0, y=0, width=0, height=0, pixels=np.zeros((0, 0), dtype=np.uint8))
    min_x, max_x = int(xs.min()), int(xs.max())
    min_y, max_y = int(ys.min()), int(ys.max())
    out = np.where(sub[min_y : max_y + 1, min_x : max_x + 1] != 0, np.uint8(255), np.uint8(0))
    return LayoutMask(
        x=left + x0 + min_x,
        y=top + y0 + min_y,
        width=max_x - min_x + 1,
        height=max_y - min_y + 1,
        pixels=np.ascontiguousarray(out),
    )


def _fill_holes(canvas: np.ndarray) -> np.ndarray:
    """Fills unmarked (0) 4-connected regions that cannot reach ``canvas``'s outer border."""
    h, w = canvas.shape[:2]
    if h == 0 or w == 0:
        return canvas
    binary = np.where(canvas != 0, np.uint8(255), np.uint8(0))
    padded = np.pad(binary, 1, mode="constant", constant_values=0)
    flood = padded.copy()
    flood_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = flood[1:-1, 1:-1] == 0
    out = binary.copy()
    out[holes] = 255
    return out


def _dilate_linf(binary: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or binary.size == 0:
        return binary
    k = 2 * radius + 1
    kernel = np.ones((k, k), dtype=np.uint8)
    return cv2.dilate(binary, kernel, iterations=1)


def _close_linf(binary: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or binary.size == 0:
        return binary
    k = 2 * radius + 1
    kernel = np.ones((k, k), dtype=np.uint8)
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def _dilate_l2(binary: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or binary.size == 0:
        return binary
    ys, xs = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    kernel = ((xs * xs + ys * ys) <= radius * radius).astype(np.uint8)
    return cv2.dilate(binary, kernel, iterations=1)


def _block_mask(mask: LayoutMask, page_width: int, page_height: int) -> LayoutMask:
    """``mask`` closed (LInf) and hole-filled so lines form solid blocks."""
    if not valid_mask(mask):
        return mask
    radius = scaled(6.0, page_width, page_height)
    pad = 2 * radius
    canvas = np.zeros((mask.height + 2 * pad, mask.width + 2 * pad), dtype=np.uint8)
    canvas[pad : pad + mask.height, pad : pad + mask.width] = np.where(np.asarray(mask.pixels) != 0, np.uint8(255), np.uint8(0))
    closed = _close_linf(canvas, radius)
    closed = _fill_holes(closed)
    return _crop_mask(closed, mask.x - pad, mask.y - pad, page_width, page_height)


def _is_solid_box_mask(mask: LayoutMask, bbox: Sequence[float]) -> bool:
    """True when ``mask`` is a filled rectangle covering its box (as box-only detectors emit)."""
    if not valid_mask(mask):
        return False
    pixels = np.asarray(mask.pixels)
    if not np.all(pixels != 0):
        return False
    bw = max(float(bbox[2]) - float(bbox[0]), 1.0)
    bh = max(float(bbox[3]) - float(bbox[1]), 1.0)
    return mask.width >= 0.9 * bw and mask.height >= 0.9 * bh and mask.width * mask.height >= 16


def _extract_ink(
    block: LayoutMask,
    page: np.ndarray,
    reach: int,
    bbox: tuple[float, float, float, float],
) -> Optional[tuple[np.ndarray, tuple[int, int], Optional[tuple[int, int, int, int]]]]:
    """Otsu ink-vs-paper segmentation inside ``block`` + ``bbox``, recovering cut-off glyph ends and
    plain-paper missed strokes. Returns ``(ink_binary, (left, top), held_extent)`` or ``None``."""
    page_height, page_width = page.shape[:2]
    if not valid_mask(block) or page_width == 0 or page_height == 0:
        return None

    bx0 = min(max(int(math.floor(bbox[0])), 0), page_width)
    by0 = min(max(int(math.floor(bbox[1])), 0), page_height)
    bx1 = min(max(int(math.ceil(bbox[2])), 0), page_width)
    by1 = min(max(int(math.ceil(bbox[3])), 0), page_height)
    boxed = (bx0, by0, bx1, by1)
    line = min(max(bx1 - bx0, 0), max(by1 - by0, 0))
    if by1 - by0 >= bx1 - bx0:
        lined = (bx0, max(by0 - line, 0), bx1, min(by1 + line, page_height))
    else:
        lined = (max(bx0 - line, 0), by0, min(bx1 + line, page_width), by1)

    around = line + reach
    left = min(max(block.x - reach, 0), max(bx0 - around, 0))
    top = min(max(block.y - reach, 0), max(by0 - around, 0))
    right = max(min(block.x + block.width + reach, page_width), min(bx1 + around, page_width))
    bottom = max(min(block.y + block.height + reach, page_height), min(by1 + around, page_height))
    if right <= left or bottom <= top:
        return None

    crop = page[top:bottom, left:right]
    height, width = crop.shape[:2]
    inside = np.zeros((height, width), dtype=bool)
    ox, oy = block.x - left, block.y - top
    inside[oy : oy + block.height, ox : ox + block.width] = np.asarray(block.pixels) != 0

    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    reg_left = max(min(bx0, block.x), left)
    reg_top = max(min(by0, block.y), top)
    reg_right = min(max(bx1, block.x + block.width), right)
    reg_bottom = min(max(by1, block.y + block.height), bottom)
    if reg_right <= reg_left or reg_bottom <= reg_top:
        return None

    region_gray = gray[reg_top - top : reg_bottom - top, reg_left - left : reg_right - left]
    min_val, max_val = int(region_gray.min()), int(region_gray.max())
    # Uniform canvas (e.g. synthetic blank white test image): no ink contrast exists.
    if max_val - min_val < 12:
        return None

    otsu_thresh, _ = cv2.threshold(region_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark = gray <= otsu_thresh

    covered = int(np.count_nonzero(inside))
    around_count = int(inside.size - covered)
    dark_covered = int(np.count_nonzero(dark & inside))
    dark_around = int(np.count_nonzero(dark & ~inside))
    if around_count > 0:
        light_ink = 2 * dark_around > around_count
    else:
        light_ink = 2 * dark_covered > covered
    is_ink = dark != light_ink
    if not np.any(is_ink & inside):
        return None

    shape_u8 = np.where(inside, np.uint8(255), np.uint8(0))
    near = _dilate_linf(shape_u8, reach) != 0
    ring = np.where(near & ~inside & is_ink, np.uint8(255), np.uint8(0))
    num_ring, ring_parts = cv2.connectedComponents(ring, connectivity=8)

    joins = np.zeros(num_ring, dtype=bool)
    runs_on = np.zeros(num_ring, dtype=bool)
    if num_ring > 1:
        # Touching inside-ink (8-connected): dilate(inside & is_ink, 1) overlaps ring part.
        inside_ink_dilated = _dilate_linf(np.where(inside & is_ink, np.uint8(255), np.uint8(0)), 1) != 0
        for part_id in np.unique(ring_parts[inside_ink_dilated]):
            if part_id != 0:
                joins[part_id] = True
        # Touching crop border or ~near (8-connected).
        outside_near = ~near
        border = np.zeros_like(outside_near)
        border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
        escaped_zone = (_dilate_linf(np.where(outside_near, np.uint8(255), np.uint8(0)), 1) != 0) | border
        for part_id in np.unique(ring_parts[escaped_zone]):
            if part_id != 0:
                runs_on[part_id] = True

    all_ink_u8 = np.where(is_ink, np.uint8(255), np.uint8(0))
    num_pieces, pieces = cv2.connectedComponents(all_ink_u8, connectivity=8)
    lettering = np.zeros(num_pieces, dtype=bool)
    held_extent: Optional[tuple[int, int, int, int]] = None

    if line > 0 and num_pieces > 1:
        edges = _dilate_linf(all_ink_u8, 2) != 0

        def _plain(box_coords: tuple[int, int, int, int]) -> bool:
            rx0 = max(box_coords[0] - left, 0)
            ry0 = max(box_coords[1] - top, 0)
            rx1 = min(box_coords[2] - left, width)
            ry1 = min(box_coords[3] - top, height)
            if rx1 <= rx0 or ry1 <= ry0:
                return False
            sub_edges = edges[ry0:ry1, rx0:rx1]
            paper_pixels = crop[ry0:ry1, rx0:rx1][~sub_edges]
            if len(paper_pixels) < 16:
                return False
            medians = np.median(paper_pixels, axis=0)
            close = np.all(np.abs(paper_pixels.astype(np.int16) - medians.astype(np.int16)) <= PAPER_TOLERANCE, axis=1)
            return float(np.count_nonzero(close)) >= PLAIN_PAPER * len(paper_pixels)

        plain_box = _plain(boxed)
        plain_line = _plain(lined)
        if plain_box or plain_line:
            non_ink_u8 = np.where(~is_ink, np.uint8(255), np.uint8(0))
            num_paper, paper_labels = cv2.connectedComponents(non_ink_u8, connectivity=4)
            bx_l, by_t = max(boxed[0] - left, 0), max(boxed[1] - top, 0)
            bx_r, by_b = min(boxed[2] - left, width), min(boxed[3] - top, height)
            own_paper = 0
            if num_paper > 1 and bx_r > bx_l and by_b > by_t:
                counts = np.bincount(paper_labels[by_t:by_b, bx_l:bx_r].ravel(), minlength=num_paper)
                counts[0] = 0
                if counts.max() > 0:
                    own_paper = int(counts.argmax())

            # Stats directly from connectedComponentsWithStats for speed.
            _, pieces, stats, _ = cv2.connectedComponentsWithStats(all_ink_u8, connectivity=8)
            in_boxed_mask = np.zeros((height, width), dtype=bool)
            in_boxed_mask[by_t:by_b, bx_l:bx_r] = True
            lx_l, ly_t = max(lined[0] - left, 0), max(lined[1] - top, 0)
            lx_r, ly_b = min(lined[2] - left, width), min(lined[3] - top, height)
            in_lined_mask = np.zeros((height, width), dtype=bool)
            in_lined_mask[ly_t:ly_b, lx_l:lx_r] = True

            leaves_box = np.zeros(num_pieces, dtype=bool)
            for pid in np.unique(pieces[~in_boxed_mask]):
                if pid != 0:
                    leaves_box[pid] = True
            held = np.zeros(num_pieces, dtype=bool)
            for pid in np.unique(pieces[in_boxed_mask & inside]):
                if pid != 0:
                    held[pid] = True
            leaves_line = np.zeros(num_pieces, dtype=bool)
            for pid in np.unique(pieces[~in_lined_mask]):
                if pid != 0:
                    leaves_line[pid] = True

            on_own = np.zeros(num_pieces, dtype=bool)
            if own_paper > 0:
                own_dilated = cv2.dilate(
                    np.where(paper_labels == own_paper, np.uint8(255), np.uint8(0)),
                    np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8),
                ) != 0
                for pid in np.unique(pieces[own_dilated]):
                    if pid != 0:
                        on_own[pid] = True

            for pid in range(1, num_pieces):
                px = int(stats[pid, cv2.CC_STAT_LEFT])
                py = int(stats[pid, cv2.CC_STAT_TOP])
                pw = int(stats[pid, cv2.CC_STAT_WIDTH])
                ph = int(stats[pid, cv2.CC_STAT_HEIGHT])
                is_glyph_sized = max(pw, ph) <= line
                whole = is_glyph_sized and plain_box and bool(held[pid])
                lettering[pid] = whole or (
                    is_glyph_sized
                    and ((plain_box and not leaves_box[pid]) or (plain_line and not leaves_line[pid] and bool(on_own[pid])))
                )
                if whole:
                    x0, y0, x1, y1 = px, py, px + pw - 1, py + ph - 1
                    if held_extent is None:
                        held_extent = (x0, y0, x1, y1)
                    else:
                        held_extent = (
                            min(held_extent[0], x0),
                            min(held_extent[1], y0),
                            max(held_extent[2], x1),
                            max(held_extent[3], y1),
                        )

    cut_off = joins & ~runs_on
    ink_bool = (inside & is_ink) | cut_off[ring_parts] | lettering[pieces]
    if not np.any(ink_bool):
        return None
    ink_u8 = np.where(ink_bool, np.uint8(255), np.uint8(0))
    page_held = (
        (held_extent[0] + left, held_extent[1] + top, held_extent[2] + left + 1, held_extent[3] + top + 1)
        if held_extent is not None
        else None
    )
    return ink_u8, (left, top), page_held


def glyph_mask(
    mask: LayoutMask,
    bbox: tuple[float, float, float, float],
    page: np.ndarray,
) -> tuple[LayoutMask, tuple[float, float, float, float]]:
    """Fits ``mask`` and ``bbox`` to the lettering's glyphs on ``page`` (RGB uint8)."""
    page_height, page_width = page.shape[:2]
    if not valid_mask(mask) or page_width <= 0 or page_height <= 0:
        return mask, bbox

    solid_box = _is_solid_box_mask(mask, bbox)
    reach = scaled(6.0, page_width, page_height)
    left_b, top_b, right_b, bottom_b = (float(v) for v in bbox)
    width_b, height_b = right_b - left_b, bottom_b - top_b
    across, down = (float(reach), width_b) if height_b >= width_b else (height_b, float(reach))

    pixels = np.asarray(mask.pixels)
    xs = (mask.x + np.arange(mask.width, dtype=np.float32))[None, :]
    ys = (mask.y + np.arange(mask.height, dtype=np.float32))[:, None]
    kept = (
        (pixels != 0)
        & (xs >= left_b - across)
        & (xs < right_b + across)
        & (ys >= top_b - down)
        & (ys < bottom_b + down)
    )
    clipped = np.where(kept, np.uint8(255), np.uint8(0))
    num_parts, parts = cv2.connectedComponents(clipped, connectivity=8)
    if num_parts > 1:
        near_box = (
            (clipped != 0)
            & (xs >= left_b - reach)
            & (xs < right_b + reach)
            & (ys >= top_b - reach)
            & (ys < bottom_b + reach)
        )
        near_ids = np.zeros(num_parts, dtype=bool)
        for pid in np.unique(parts[near_box]):
            if pid != 0:
                near_ids[pid] = True
        clipped = np.where(near_ids[parts], np.uint8(255), np.uint8(0))

    clipped_mask = _crop_mask(clipped, mask.x, mask.y, page_width, page_height)
    if not valid_mask(clipped_mask):
        return mask, bbox

    block = _block_mask(clipped_mask, page_width, page_height)
    extracted = _extract_ink(block, page, reach, bbox)
    if extracted is None:
        return clipped_mask, bbox

    ink, (ink_left, ink_top), held = extracted
    if held is not None:
        bbox = (
            min(left_b, float(held[0])),
            min(top_b, float(held[1])),
            max(right_b, float(held[2])),
            max(bottom_b, float(held[3])),
        )

    margin = scaled(2.0, page_width, page_height)
    c_left = ink_left - margin
    c_top = ink_top - margin
    canvas = np.zeros((ink.shape[0] + 2 * margin, ink.shape[1] + 2 * margin), dtype=np.uint8)
    canvas[margin : margin + ink.shape[0], margin : margin + ink.shape[1]] = ink

    # Instance-mask detectors (RF-DETR, CTD, DBNet) hug strokes and outlines; keep their strokes too.
    # Box-only detectors pass a solid filled rectangle, which would fill the whole box if unioned back.
    if not solid_box:
        mx0 = clipped_mask.x - c_left
        my0 = clipped_mask.y - c_top
        mx1 = mx0 + clipped_mask.width
        my1 = my0 + clipped_mask.height
        sx0, sy0 = max(mx0, 0), max(my0, 0)
        sx1, sy1 = min(mx1, canvas.shape[1]), min(my1, canvas.shape[0])
        if sx1 > sx0 and sy1 > sy0:
            sub = np.asarray(clipped_mask.pixels)[sy0 - my0 : sy1 - my0, sx0 - mx0 : sx1 - mx0]
            canvas[sy0:sy1, sx0:sx1] = np.maximum(canvas[sy0:sy1, sx0:sx1], np.where(sub != 0, np.uint8(255), np.uint8(0)))

    # Fill enclosed glyph counters / outlined interiors inside bbox.
    enclosed = _fill_holes(canvas)
    c_xs = (c_left + np.arange(canvas.shape[1], dtype=np.float32))[None, :]
    c_ys = (c_top + np.arange(canvas.shape[0], dtype=np.float32))[:, None]
    in_box = (c_xs >= bbox[0]) & (c_xs < bbox[2]) & (c_ys >= bbox[1]) & (c_ys < bbox[3])
    canvas = np.where((enclosed != 0) & in_box, np.uint8(255), canvas)

    fitted = _dilate_l2(canvas, margin)
    result = _crop_mask(fitted, c_left, c_top, page_width, page_height)
    return (result if valid_mask(result) else clipped_mask), bbox


def _box_distance_sq(bbox: Sequence[float], xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    px = xs + np.float32(0.5)
    py = ys + np.float32(0.5)
    dx = np.maximum(np.maximum(np.float32(bbox[0]) - px, px - np.float32(bbox[2])), np.float32(0.0))
    dy = np.maximum(np.maximum(np.float32(bbox[1]) - py, py - np.float32(bbox[3])), np.float32(0.0))
    return dx * dx + dy * dy


def disjoint_glyphs(detections: list[LayoutDetection], labels: Sequence[str] = ("text", "onomatopoeia")) -> None:
    """Gives each glyph pixel shared by two lettering masks to the nearer box, and inside both, to
    the smaller box (Koharu ``suppress::disjoint``)."""
    indices = [
        i
        for i, d in enumerate(detections)
        if d.label in labels and valid_mask(d.mask)
    ]
    indices.sort(key=lambda i: max(detections[i].bbox[2] - detections[i].bbox[0], 0.0) * max(detections[i].bbox[3] - detections[i].bbox[1], 0.0))

    for rank, small_idx in enumerate(indices):
        small = detections[small_idx]
        s_mask = small.mask
        s_pixels = np.asarray(s_mask.pixels).copy()
        for large_idx in indices[rank + 1 :]:
            large = detections[large_idx]
            l_mask = large.mask
            x0 = max(s_mask.x, l_mask.x)
            y0 = max(s_mask.y, l_mask.y)
            x1 = min(s_mask.x + s_mask.width, l_mask.x + l_mask.width)
            y1 = min(s_mask.y + s_mask.height, l_mask.y + l_mask.height)
            if x1 <= x0 or y1 <= y0:
                continue
            s_sub = s_pixels[y0 - s_mask.y : y1 - s_mask.y, x0 - s_mask.x : x1 - s_mask.x]
            l_pixels = np.asarray(l_mask.pixels)
            l_sub = l_pixels[y0 - l_mask.y : y1 - l_mask.y, x0 - l_mask.x : x1 - l_mask.x]
            shared = (s_sub != 0) & (l_sub != 0)
            if not np.any(shared):
                continue
            xs = np.arange(x0, x1, dtype=np.float32)[None, :]
            ys = np.arange(y0, y1, dtype=np.float32)[:, None]
            d_large = _box_distance_sq(large.bbox, xs, ys)
            d_small = _box_distance_sq(small.bbox, xs, ys)
            large_wins = shared & (d_large < d_small)
            small_wins = shared & ~large_wins
            if np.any(large_wins):
                s_sub[large_wins] = 0
            if np.any(small_wins):
                l_copy = l_pixels.copy()
                l_copy[y0 - l_mask.y : y1 - l_mask.y, x0 - l_mask.x : x1 - l_mask.x][small_wins] = 0
                detections[large_idx] = replace(
                    large,
                    mask=LayoutMask(x=l_mask.x, y=l_mask.y, width=l_mask.width, height=l_mask.height, pixels=l_copy),
                    area=int(np.count_nonzero(l_copy)),
                )
        detections[small_idx] = replace(
            small,
            mask=LayoutMask(x=s_mask.x, y=s_mask.y, width=s_mask.width, height=s_mask.height, pixels=s_pixels),
            area=int(np.count_nonzero(s_pixels)),
        )


def fit_page_glyphs(
    detections: list[LayoutDetection],
    page_rgb: np.ndarray,
    labels: Sequence[str] = ("text", "onomatopoeia"),
) -> None:
    """Fits ``glyph_mask`` on each lettering detection of ``detections`` in place, then enforces ``disjoint_glyphs``."""
    for i, d in enumerate(detections):
        if d.label in labels and valid_mask(d.mask):
            fitted, bbox = glyph_mask(d.mask, d.bbox, page_rgb)
            detections[i] = replace(d, bbox=bbox, mask=fitted, area=int(np.count_nonzero(fitted.pixels)))
    disjoint_glyphs(detections, labels=labels)


def union_masks(masks: Sequence[LayoutMask], page_size: tuple[int, int]) -> LayoutMask:
    """Tight ``LayoutMask`` covering the union of ``masks`` on a ``(width, height)`` page."""
    valid = [m for m in masks if valid_mask(m)]
    if not valid:
        return LayoutMask(x=0, y=0, width=0, height=0, pixels=np.zeros((0, 0), dtype=np.uint8))
    page_w, page_h = page_size
    x0 = max(min(m.x for m in valid), 0)
    y0 = max(min(m.y for m in valid), 0)
    x1 = min(max(m.x + m.width for m in valid), page_w)
    y1 = min(max(m.y + m.height for m in valid), page_h)
    if x1 <= x0 or y1 <= y0:
        return LayoutMask(x=0, y=0, width=0, height=0, pixels=np.zeros((0, 0), dtype=np.uint8))
    canvas = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    for m in valid:
        ix0, iy0 = max(m.x, x0), max(m.y, y0)
        ix1, iy1 = min(m.x + m.width, x1), min(m.y + m.height, y1)
        if ix1 > ix0 and iy1 > iy0:
            sub = np.asarray(m.pixels)[iy0 - m.y : iy1 - m.y, ix0 - m.x : ix1 - m.x]
            canvas[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = np.maximum(
                canvas[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0],
                np.where(sub != 0, np.uint8(255), np.uint8(0)),
            )
    return _crop_mask(canvas, x0, y0, page_w, page_h)


def write_glyph_mask(edit: Edit, region: str, mask: LayoutMask, page_size: tuple[int, int]) -> None:
    """Stores ``mask`` on ``region`` under ``GLYPH_MASK`` as a cropped grayscale PNG asset."""
    if not valid_mask(mask):
        return
    pixels = np.where(np.asarray(mask.pixels) != 0, np.uint8(255), np.uint8(0))
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(buffer, format="PNG", compress_level=1)
    page_w, page_h = page_size
    edit.set_asset(
        region,
        GLYPH_MASK,
        AssetInput(
            data=buffer.getvalue(),
            media_type="image/png",
            metadata=AssetMetadata(
                width=mask.width,
                height=mask.height,
                attributes={
                    "x": str(int(mask.x)),
                    "y": str(int(mask.y)),
                    "page_width": str(int(page_w)),
                    "page_height": str(int(page_h)),
                },
            ),
        ),
    )


def read_glyph_mask(scene: Snapshot, region: str, images: Optional[ImageCache] = None) -> Optional[LayoutMask]:
    """Reads ``region``'s ``GLYPH_MASK`` asset back as a ``LayoutMask`` in page coordinates, or ``None``."""
    asset = scene.asset(region, GLYPH_MASK)
    if asset is None:
        return None
    attrs = asset.metadata.attributes or {}
    try:
        x = int(attrs.get("x", "0"))
        y = int(attrs.get("y", "0"))
    except ValueError:
        return None
    if images is not None:
        img = images.get(scene, region, GLYPH_MASK)
    else:
        raw = scene.asset_bytes(region, GLYPH_MASK)
        img = Image.open(io.BytesIO(raw)) if raw is not None else None
    if img is None:
        return None
    pixels = np.asarray(img.convert("L"), dtype=np.uint8)
    if pixels.size == 0:
        return None
    return LayoutMask(x=x, y=y, width=pixels.shape[1], height=pixels.shape[0], pixels=pixels)


def page_glyph_masks(scene: Snapshot, page: str, images: Optional[ImageCache] = None) -> list[tuple[str, LayoutMask]]:
    """Every ``(region_id, LayoutMask)`` stored on ``page``'s region entities."""
    out: list[tuple[str, LayoutMask]] = []
    for entity in scene.descendants(page):
        mask = read_glyph_mask(scene, entity, images)
        if mask is not None and valid_mask(mask):
            out.append((entity, mask))
    return out


def crop_glyph_mask(mask: Optional[LayoutMask], box: tuple[int, int, int, int]) -> Optional[np.ndarray]:
    """Slices ``mask`` onto ``box = (left, top, right, bottom)`` in page pixel coordinates."""
    left, top, right, bottom = box
    if right <= left or bottom <= top or mask is None or not valid_mask(mask):
        return None
    out = np.zeros((bottom - top, right - left), dtype=np.uint8)
    ix0, iy0 = max(left, mask.x), max(top, mask.y)
    ix1, iy1 = min(right, mask.x + mask.width), min(bottom, mask.y + mask.height)
    if ix1 > ix0 and iy1 > iy0:
        sub = np.asarray(mask.pixels)[iy0 - mask.y : iy1 - mask.y, ix0 - mask.x : ix1 - mask.x]
        out[iy0 - top : iy1 - top, ix0 - left : ix1 - left] = np.where(sub != 0, np.uint8(255), np.uint8(0))
    return out


def blank_other_glyphs(
    crop_rgb: np.ndarray,
    crop_origin: tuple[int, int],
    own_region: str,
    masks: Sequence[tuple[str, LayoutMask]],
) -> np.ndarray:
    """Blanks pixels in ``crop_rgb`` (at ``crop_origin = (left, top)``) that belong to another
    region's glyph mask and not ``own_region``'s, replacing them with ``crop_rgb``'s median colour
    (Koharu ``stages::recognize::blank``)."""
    if crop_rgb.size == 0 or not masks:
        return crop_rgb
    h, w = crop_rgb.shape[:2]
    left, top = crop_origin
    box = (left, top, left + w, top + h)

    others = np.zeros((h, w), dtype=bool)
    mine = np.zeros((h, w), dtype=bool)
    for region_id, mask in masks:
        sliced = crop_glyph_mask(mask, box)
        if sliced is None or not np.any(sliced):
            continue
        if region_id == own_region:
            mine |= sliced != 0
        else:
            others |= sliced != 0

    erase = others & ~mine
    if not np.any(erase):
        return crop_rgb
    out = crop_rgb.copy()
    fill = np.median(crop_rgb.reshape(-1, crop_rgb.shape[-1]), axis=0).astype(np.uint8)
    out[erase] = fill
    return out


def resample_glyph_asset(data: bytes, metadata: AssetMetadata, old_size: tuple[int, int], new_size: tuple[int, int]) -> AssetInput:
    """Scales a cropped ``GLYPH_MASK`` asset when its page changes from ``old_size`` to ``new_size``."""
    old_w, old_h = old_size
    new_w, new_h = new_size
    attrs = dict(metadata.attributes or {})
    x = int(attrs.get("x", "0"))
    y = int(attrs.get("y", "0"))
    sx = new_w / max(old_w, 1)
    sy = new_h / max(old_h, 1)
    img = Image.open(io.BytesIO(data)).convert("L")
    new_x = min(max(int(round(x * sx)), 0), max(new_w - 1, 0))
    new_y = min(max(int(round(y * sy)), 0), max(new_h - 1, 0))
    scaled_w = max(1, min(int(round(img.width * sx)), max(new_w - new_x, 1)))
    scaled_h = max(1, min(int(round(img.height * sy)), max(new_h - new_y, 1)))
    resized = img.resize((scaled_w, scaled_h), Image.NEAREST)
    buf = io.BytesIO()
    resized.save(buf, format="PNG", compress_level=1)
    attrs.update({"x": str(new_x), "y": str(new_y), "page_width": str(new_w), "page_height": str(new_h)})
    return AssetInput(
        data=buf.getvalue(),
        media_type="image/png",
        metadata=AssetMetadata(width=scaled_w, height=scaled_h, attributes=attrs),
    )
