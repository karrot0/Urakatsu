"""Rich-text multi-color span detection, inline ``<s1>`` tag serialization, and post-translation parsing.

When a block's source lettering contains words or characters in distinct colours (common in manhwa
system windows like ``스킬 [그림자 추출] 획득!`` and manhua emphasis spans):

1. ``extract_source_spans`` reads the glyph pixels (or StyleNet's unmixed OKLab fill map) along the
   reading axis, clusters distinct glyph colours in OKLab space, keeps the dominant cluster as the
   block's base fill, and attaches minority clusters as ``TextStyle`` spans on ``SourceText.styles``.
2. ``serialize_styled_segment`` wraps those spans in ``<s1>...</s1>``, ``<s2>...</s2>`` inline tags
   for the translation request.
3. ``parse_styled_translation`` strips the tags from the translated reply (even if the model left an
   unclosed or unknown ``<sN>`` tag) and rebuilds ``Translation.styles`` over the translated spans.
"""

from __future__ import annotations

import math
import re
from typing import Optional

import numpy as np

from urakatsu.core.oklab import oklab_to_srgb_u8, srgb_to_oklab
from urakatsu.scene import components as c

STYLE_TAG_INSTRUCTION = (
    "Preserve inline style tags such as <s1>...</s1> around the corresponding translated words "
    "without translating, adding, or altering tag names."
)

_TAG_RE = re.compile(r"<(/?)s(\d+)\s*>")

# Perceptual colour separation in OKLab (L in 0..1, a/b in ~-0.4..0.4) required to split a span.
OKLAB_SPLIT_THRESHOLD = 0.11
MIN_SPAN_INK_SHARE = 0.07


def serialize_styled_segment(text: str, styles: list[c.TextStyle]) -> tuple[str, dict[str, c.TextStyle]]:
    """Wraps styled runs of ``text`` in ``<s1>...</s1>`` tags and returns ``(tagged_text, palette)``."""
    normalized = c.normalize_text_styles(styles, len(text))
    if not normalized:
        return text, {}

    palette: dict[str, c.TextStyle] = {}
    key_to_tag: dict[tuple, str] = {}
    for style in normalized:
        fmt = style.formatting()
        if fmt not in key_to_tag:
            tag = f"s{len(key_to_tag) + 1}"
            key_to_tag[fmt] = tag
            palette[tag] = style.model_copy(update={"start": 0, "end": 0})

    out: list[str] = []
    cursor = 0
    for style in normalized:
        if style.start > cursor:
            out.append(text[cursor : style.start])
        tag = key_to_tag[style.formatting()]
        out.append(f"<{tag}>{text[style.start : style.end]}</{tag}>")
        cursor = style.end
    if cursor < len(text):
        out.append(text[cursor:])
    return "".join(out), palette


def parse_styled_translation(reply: str, palette: dict[str, c.TextStyle]) -> tuple[str, list[c.TextStyle]]:
    """Strips ``<sN>...</sN>`` tags from ``reply`` and builds normalized ``TextStyle`` spans."""
    if not reply:
        return reply, []
    if "<s" not in reply and "</s" not in reply:
        return reply, []

    clean_parts: list[str] = []
    clean_len = 0
    open_tags: list[tuple[str, int]] = []
    spans: list[tuple[int, int, str]] = []
    last = 0

    for match in _TAG_RE.finditer(reply):
        piece = reply[last : match.start()]
        if piece:
            clean_parts.append(piece)
            clean_len += len(piece)
        closing = match.group(1) == "/"
        tag = f"s{match.group(2)}"
        if not closing:
            if tag in palette:
                open_tags.append((tag, clean_len))
        else:
            for idx in range(len(open_tags) - 1, -1, -1):
                if open_tags[idx][0] == tag:
                    _, start_pos = open_tags.pop(idx)
                    if clean_len > start_pos:
                        spans.append((start_pos, clean_len, tag))
                    break
        last = match.end()

    tail = reply[last:]
    if tail:
        clean_parts.append(tail)
        clean_len += len(tail)

    # Close any unclosed tags at the end of the reply so styles still survive truncated closing tags.
    for tag, start_pos in open_tags:
        if clean_len > start_pos:
            spans.append((start_pos, clean_len, tag))

    clean_text = "".join(clean_parts)
    built: list[c.TextStyle] = []
    for start_pos, end_pos, tag in spans:
        template = palette.get(tag)
        if template is not None and end_pos > start_pos:
            built.append(template.model_copy(update={"start": start_pos, "end": end_pos}))
    return clean_text, c.normalize_text_styles(built, len(clean_text))


def merge_instructions(existing: Optional[str], extra: str) -> str:
    base = (existing or "").strip()
    return f"{base}\n\n{extra}" if base else extra


def extract_source_spans(
    crop_rgb: np.ndarray,
    glyph_mask: np.ndarray,
    text: str,
    vertical: bool = False,
    unmixed_oklab: Optional[np.ndarray] = None,
) -> tuple[Optional[tuple[int, int, int, int]], list[c.TextStyle]]:
    """Clusters per-character colours inside ``glyph_mask`` along the reading axis.

    Returns ``(dominant_rgba, minority_spans)``. When the block is uniform in colour, ``minority_spans``
    is ``[]``. Erodes ``glyph_mask`` by 1 px when thick enough so stroke/anti-aliased rims do not
    masquerade as a second text colour.
    """
    visible_indices = [i for i, ch in enumerate(text) if not ch.isspace()]
    if len(visible_indices) < 2 or crop_rgb.size == 0 or glyph_mask.size == 0:
        return None, []
    if crop_rgb.shape[:2] != glyph_mask.shape[:2]:
        return None, []

    import cv2

    mask_bool = glyph_mask > 127
    if int(mask_bool.sum()) < 24:
        return None, []
    eroded = cv2.erode(mask_bool.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    core = eroded if int(eroded.sum()) >= max(16, int(mask_bool.sum()) // 4) else mask_bool

    if unmixed_oklab is not None and unmixed_oklab.shape[:2] == crop_rgb.shape[:2]:
        lab_img = unmixed_oklab.astype(np.float32)
    else:
        lab_img = srgb_to_oklab(crop_rgb[..., :3])
        # Strip enclosed paper/background counters & soft glow halos inside hole-filled detector masks.
        outside = ~mask_bool
        if int(outside.sum()) >= 16:
            bg_lab = np.median(lab_img[outside], axis=0)
        else:
            rim = np.concatenate([lab_img[0, :], lab_img[-1, :], lab_img[:, 0], lab_img[:, -1]], axis=0)
            bg_lab = np.median(rim, axis=0)
        dist_bg = np.linalg.norm(lab_img - bg_lab, axis=-1)
        p85 = float(np.percentile(dist_bg[core], 85))
        ink_keep = core & (dist_bg >= max(0.10, 0.50 * p85))
        if int(ink_keep.sum()) >= 16:
            core = ink_keep

    ys, xs = np.nonzero(core)
    coords = ys.astype(np.float32) if vertical else xs.astype(np.float32)
    c_min, c_max = float(coords.min()), float(coords.max())
    if c_max - c_min < 4.0:
        med_rgb = oklab_to_srgb_u8(np.median(lab_img[core], axis=0))
        return (int(med_rgb[0]), int(med_rgb[1]), int(med_rgb[2]), 255), []

    n_chars = len(visible_indices)
    bins = np.clip(((coords - c_min) / max(c_max - c_min, 1e-5) * n_chars).astype(np.int32), 0, n_chars - 1)
    pixel_labs = lab_img[ys, xs]

    char_labs = np.zeros((n_chars, 3), dtype=np.float32)
    char_valid = np.zeros(n_chars, dtype=bool)
    for idx in range(n_chars):
        sel = bins == idx
        if int(sel.sum()) >= 3:
            char_labs[idx] = np.median(pixel_labs[sel], axis=0)
            char_valid[idx] = True
    if int(char_valid.sum()) < 2:
        med_rgb = oklab_to_srgb_u8(np.median(pixel_labs, axis=0))
        return (int(med_rgb[0]), int(med_rgb[1]), int(med_rgb[2]), 255), []

    # Fill any empty bin from its nearest valid neighbour.
    valid_pos = np.flatnonzero(char_valid)
    for idx in range(n_chars):
        if not char_valid[idx]:
            nearest = valid_pos[int(np.argmin(np.abs(valid_pos - idx)))]
            char_labs[idx] = char_labs[nearest]

    # Greedy medoid clustering up to 3 clusters at OKLAB_SPLIT_THRESHOLD.
    centers: list[np.ndarray] = []
    assignments = np.zeros(n_chars, dtype=np.int32)
    for idx in range(n_chars):
        v = char_labs[idx]
        if not centers:
            centers.append(v.copy())
            assignments[idx] = 0
            continue
        dists = [float(np.linalg.norm(v - c_lab)) for c_lab in centers]
        best = int(np.argmin(dists))
        if dists[best] <= OKLAB_SPLIT_THRESHOLD or len(centers) >= 3:
            assignments[idx] = best
            members = char_labs[: idx + 1][assignments[: idx + 1] == best]
            centers[best] = np.median(members, axis=0)
        else:
            assignments[idx] = len(centers)
            centers.append(v.copy())

    if len(centers) <= 1:
        rgb = oklab_to_srgb_u8(centers[0])
        return (int(rgb[0]), int(rgb[1]), int(rgb[2]), 255), []

    counts = np.bincount(assignments, minlength=len(centers))
    dominant = int(counts.argmax())
    # Recompute cluster medians cleanly and drop tiny noise clusters.
    final_centers = [np.median(char_labs[assignments == k], axis=0) for k in range(len(centers))]
    dom_lab = final_centers[dominant]
    dom_rgb = oklab_to_srgb_u8(dom_lab)
    base_rgba = (int(dom_rgb[0]), int(dom_rgb[1]), int(dom_rgb[2]), 255)

    spans: list[c.TextStyle] = []
    for idx, ch_pos in enumerate(visible_indices):
        cid = int(assignments[idx])
        if cid == dominant:
            continue
        if counts[cid] < max(1, math.ceil(MIN_SPAN_INK_SHARE * n_chars)):
            continue
        full_dist = float(np.linalg.norm(final_centers[cid] - dom_lab))
        chroma_dist = float(math.hypot(float(final_centers[cid][1] - dom_lab[1]), float(final_centers[cid][2] - dom_lab[2])))
        luma_dist = abs(float(final_centers[cid][0] - dom_lab[0]))
        if full_dist < OKLAB_SPLIT_THRESHOLD or (chroma_dist < 0.075 and luma_dist < 0.45):
            continue
        rgb = oklab_to_srgb_u8(final_centers[cid])
        end_pos = visible_indices[idx + 1] if idx + 1 < n_chars and assignments[idx + 1] == cid else ch_pos + 1
        spans.append(
            c.TextStyle(
                start=ch_pos,
                end=end_pos,
                color=(int(rgb[0]), int(rgb[1]), int(rgb[2]), 255),
            )
        )
    return base_rgba, c.normalize_text_styles(spans, len(text))
