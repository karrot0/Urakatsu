"""Lettering stage: letter each translation in its source's kind of face.

For each text region on the page, the font reader (``providers/lettering``) says how likely each
lettering style is to be the face its text is lettered in, and how heavy the fonts it named are;
the glyph stroke is measured from the page. The region keeps that as ``LetteringAnalysis``. The
text's layer then takes a style, and bold when its source is heavier than the book's dialogue
(``pipeline/lettering.py``), kept as its ``LetteringStyle``, which the renderer sets in that
style's font (``core/styles.py``) wherever the layer's typography sets none of its own.

Koharu 0.100 reads the faces inside detection and picks the style inside translation. As a stage
of its own it runs on pages that are already detected, so a project made before it gets styles
without being detected again (Koharu: "run Detect again, then Translate"), the font reader is a
provider like any other, and it can be turned off (``LetteringConfig``).

Each lettering is read in five crops, its box with 0, 3, 7, 12 and 20% more on each side, and the
readings are averaged, as Koharu does: YuzuMarker trains on 7%, and its reading moves with the
margin (Koharu, on Manga109: moving one crop's margin changed the style of 8% of balloon texts
and 18% of sound effects; the mean of five, 1% and 2%).

A page's styles are placed from the readings the project has when the page runs, its own
included. The typography, detection's or the user's, is not touched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image

from urakatsu.core.styles import STYLES
from urakatsu.pipeline import lettering
from urakatsu.pipeline.glyphs import blank_other_glyphs, crop_glyph_mask, page_glyph_masks
from urakatsu.pipeline.rich_text import extract_source_spans
from urakatsu.pipeline.scope import geometry_extents
from urakatsu.providers.base import FontReading, LetteringProvider, Provider
from urakatsu.scene import Relations, Snapshot
from urakatsu.scene import components as c

from .base import StageInput, StageProcessor, finish, generation, same_model
from .ocr import VERTICAL_ASPECT
from .sound_effects import ROLE as SOUND_EFFECT_ROLE
from .watermarks import page_image

PRODUCER = "dev.urakatsu.pipeline.lettering"
# The margins a lettering's font is read under, as shares of its box on each side.
MARGINS = (0.0, 0.03, 0.07, 0.12, 0.2)
# The least probability a region keeps of a style: none under it changes a choice of lettering.
MIN_KEPT = 0.01


@dataclass
class _Target:
    region: str
    content: str
    layer: Optional[str]
    box: tuple[float, float, float, float]


def _targets(input: StageInput) -> list[_Target]:
    """The page's text regions in scope, each with the content read from it and that content's layer."""
    targets: list[_Target] = []
    for region in input.scene.descendants(input.page):
        if not input.contains_entity(region):
            continue
        value = input.scene.component(region, c.Region)
        if value is None or value.kind != c.RegionKinds.TEXT:
            continue
        geometry = input.scene.component(region, c.Geometry)
        box = geometry_extents(geometry) if geometry is not None else None
        if box is None:
            continue
        for relation in input.scene.relations_to(region, Relations.RECOGNIZED_FROM):
            presents = input.scene.relations_to(relation.source, Relations.PRESENTS)
            targets.append(_Target(region=region, content=relation.source, layer=presents[0].source if presents else None, box=box))
            break
    return targets


def crop_boxes(
    width: int,
    height: int,
    box: tuple[float, float, float, float],
    margins: tuple[float, ...] = MARGINS,
) -> list[tuple[int, int, int, int]]:
    """``layers::crops`` bounds: ``box`` with each of ``margins`` more on each side, clamped to the page."""
    x0, y0, x1, y1 = box
    result = []
    for margin in margins:
        across, down = (x1 - x0) * margin, (y1 - y0) * margin
        left, top = max(int(x0 - across), 0), max(int(y0 - down), 0)
        right, bottom = min(int(math.ceil(x1 + across)), width), min(int(math.ceil(y1 + down)), height)
        if right > left and bottom > top:
            result.append((left, top, right, bottom))
    return result


def crops(image: Image.Image, box: tuple[float, float, float, float]) -> list[Image.Image]:
    """``layers::crops``: a lettering's box with each of the ``MARGINS`` more on each side."""
    return [image.crop(bounds) for bounds in crop_boxes(image.width, image.height, box)]


def mean_reading(readings: list[FontReading]) -> FontReading:
    """A lettering's readings, one a crop, averaged (single-crop providers keep their rich fields)."""
    if len(readings) == 1:
        return readings[0]
    kernels: dict[str, float] = {}
    for item in readings:
        for style, probability in item.kernels.items():
            kernels[style] = kernels.get(style, 0.0) + probability / len(readings)
    weights = [item.weight for item in readings if item.weight is not None]
    base = readings[0] if readings else FontReading()
    return base.model_copy(
        update={
            "kernels": kernels,
            "weight": sum(weights) / len(weights) if weights else None,
        }
    )


def block_kind(scene: Snapshot, region: str, content: str) -> str:
    """What a block is: a sound effect, a text in a box, a text in a speech balloon, or a text outside both."""
    role = scene.component(content, c.TextRole)
    if role is not None and role.role == SOUND_EFFECT_ROLE:
        return lettering.SOUND_EFFECT
    inside = scene.relation_from(region, Relations.INSIDE)
    if inside is None:
        return lettering.FREE
    outline = scene.component(inside.target, c.Geometry)
    points = [(point.x, point.y) for point in outline.points] if outline is not None else []
    return lettering.BOXED if lettering.boxed(points) else lettering.BALLOON


def _source_text(scene: Snapshot, content: str) -> str:
    source = scene.component(content, c.SourceText)
    return source.text.value if source is not None else ""


def project_readings(scene: Snapshot) -> dict[str, lettering.Reading]:
    """Every read text region of the project, by region."""
    scene = scene.borrowed()
    readings: dict[str, lettering.Reading] = {}
    for page in scene.pages():
        for region in scene.descendants(page):
            analysis = scene.component(region, c.LetteringAnalysis)
            if analysis is None:
                continue
            relations = scene.relations_to(region, Relations.RECOGNIZED_FROM)
            if not relations:
                continue
            content = relations[0].source
            readings[region] = lettering.reading(analysis.kernels, _source_text(scene, content), block_kind(scene, region, content), analysis.stroke, analysis.weight)
    return readings


def _vertical(scene: Snapshot, target: _Target) -> bool:
    analysis = scene.component(target.region, c.OcrAnalysis)
    if analysis is not None and analysis.direction is not c.TextDirection.AUTO:
        return analysis.direction is c.TextDirection.VERTICAL
    x0, y0, x1, y1 = target.box
    return (y1 - y0) >= (x1 - x0) * VERTICAL_ASPECT


class LetteringStage(StageProcessor):
    def done(self, input: StageInput) -> bool:
        targets = _targets(input)
        return bool(targets) and all(input.scene.has(target.region, c.LetteringAnalysis) for target in targets)

    def skip(self, input: StageInput, provider: Provider) -> bool:
        # A page that is already read is not read again, unless the run is forced (Redo)
        # or a different lettering model is selected.
        targets = _targets(input)
        if not targets:
            return True
        if input.force or not self.done(input):
            return False
        return all(same_model(input.scene.component(target.region, c.LetteringAnalysis), provider) for target in targets)

    async def process(self, input: StageInput, provider: Provider):
        if not isinstance(provider, LetteringProvider):
            raise TypeError(f"lettering stage cannot run provider {provider.id!r}")
        image = page_image(input)
        if image is None:
            raise ValueError(f"page {input.page} has no source image")
        image = image.convert("RGB")

        targets = _targets(input)
        pixels = np.asarray(image, dtype=np.uint8)
        glyphs = page_glyph_masks(input.scene, input.page, input.images) if targets else []
        glyph_by_region = dict(glyphs)
        want_masks = getattr(provider, "uses_glyph_masks", False)
        single_margin = getattr(provider, "single_crop_margin", None)
        margins = (float(single_margin),) if single_margin is not None else MARGINS

        batches: list[list[Image.Image]] = []
        batch_bounds: list[list[tuple[int, int, int, int]]] = []
        flat: list[Image.Image] = []
        flat_masks: list[Optional[Image.Image]] = []
        for target in targets:
            batch: list[Image.Image] = []
            t_bounds = crop_boxes(image.width, image.height, target.box, margins=margins)
            own_mask = glyph_by_region.get(target.region)
            for bounds in t_bounds:
                left, top, right, bottom = bounds
                sub = pixels[top:bottom, left:right]
                if glyphs:
                    sub = blank_other_glyphs(sub, (left, top), target.region, glyphs)
                crop_img = Image.fromarray(sub, mode="RGB")
                batch.append(crop_img)
                flat.append(crop_img)
                if want_masks:
                    sliced = crop_glyph_mask(own_mask, bounds)
                    flat_masks.append(Image.fromarray(sliced, mode="L") if sliced is not None else None)
            batches.append(batch)
            batch_bounds.append(t_bounds)

        if not flat:
            read = []
        elif want_masks:
            read = await provider.read_fonts_with_masks(flat, flat_masks)
        else:
            read = await provider.read_fonts(flat)
        if len(read) != len(flat):
            raise ValueError(f"{provider.id} read {len(read)} fonts for {len(flat)} crops")

        gen = generation(PRODUCER, provider.id)
        edit = input.scene.edit_as(gen)
        edit.observe_assets(input.page)
        readings = project_readings(input.scene)
        rich_by_region: dict[str, tuple[FontReading, float, list[c.TextStyle]]] = {}
        start = 0
        for target, batch, t_bounds in zip(targets, batches, batch_bounds):
            edit.observe(target.region, c.Region)
            edit.observe(target.region, c.Geometry)
            edit.observe(target.content, c.SourceText)
            font = mean_reading(read[start : start + len(batch)]) if batch else FontReading()
            start += len(batch)
            kernels = {style: round(font.kernels[style], 3) for style in STYLES if font.kernels.get(style, 0.0) >= MIN_KEPT}
            x0, y0, x1, y1 = target.box
            wx0, wy0 = max(int(x0), 0), max(int(y0), 0)
            wx1, wy1 = min(max(int(math.ceil(x1)), 0), image.width), min(max(int(math.ceil(y1)), 0), image.height)
            window = pixels[wy0:wy1, wx0:wx1]
            window_mask = crop_glyph_mask(glyph_by_region.get(target.region), (wx0, wy0, wx1, wy1))
            vertical = _vertical(input.scene, target)
            stroke = lettering.measure_stroke(window, vertical, glyph_mask=window_mask) if window.size else None
            em_px = lettering.glyph_em_size(window, vertical, glyph_mask=window_mask) if window.size else 16.0
            weight = round(font.weight, 1) if font.weight is not None else None
            edit.set(target.region, c.LetteringAnalysis(origin=c.generated(gen), kernels=kernels, weight=weight, stroke=stroke))
            source_str = _source_text(input.scene, target.content)
            readings[target.region] = lettering.reading(
                kernels, source_str, block_kind(input.scene, target.region, target.content), stroke, weight
            )

            spans: list[c.TextStyle] = []
            if (font.is_multicolor or want_masks) and source_str.strip() and window.size:
                # Map unmixed OKLab map from crop bounds onto the tight box window if present.
                unmix_win = None
                if font.is_multicolor and font.unmixed_oklab is not None and t_bounds:
                    cx0, cy0, cx1, cy1 = t_bounds[0]
                    umap = np.asarray(font.unmixed_oklab, dtype=np.float32)
                    if umap.shape[:2] == (cy1 - cy0, cx1 - cx0):
                        sx0, sy0 = max(wx0 - cx0, 0), max(wy0 - cy0, 0)
                        sx1, sy1 = sx0 + (wx1 - wx0), sy0 + (wy1 - wy0)
                        if sx1 <= umap.shape[1] and sy1 <= umap.shape[0]:
                            unmix_win = umap[sy0:sy1, sx0:sx1]
                eff_mask = window_mask if window_mask is not None and np.any(window_mask) else np.full(window.shape[:2], 255, dtype=np.uint8)
                dom_rgba, spans = extract_source_spans(window, eff_mask, source_str, vertical=vertical, unmixed_oklab=unmix_win)
                if spans and dom_rgba is not None and font.fill_gradient is None and font.color is not None:
                    # Preserve predicted fill alpha with the dominant cluster's RGB when rich spans split.
                    font = font.model_copy(update={"color": (dom_rgba[0], dom_rgba[1], dom_rgba[2], font.color[3])})
            rich_by_region[target.region] = (font, em_px, spans)

        placement = lettering.Placement(readings)
        for target in targets:
            if target.layer is None:
                continue
            style, weight = placement.of(target.region)
            font, em_px, spans = rich_by_region[target.region]
            shadow = None
            if font.drop_shadow_em is not None:
                dx_em, dy_em, blur_em, sh_col = font.drop_shadow_em
                shadow = c.DropShadow(
                    dx=round(dx_em * em_px, 2),
                    dy=round(dy_em * em_px, 2),
                    blur=round(blur_em * em_px, 2),
                    color=sh_col,
                )
            glow = None
            if font.outer_glow_em is not None:
                rad_em, gl_col = font.outer_glow_em
                glow = c.OuterGlow(radius=round(rad_em * em_px, 2), color=gl_col)
            edit.set(
                target.layer,
                c.LetteringStyle(
                    origin=c.generated(gen),
                    style=style,
                    font_weight=weight,
                    color=font.color,
                    fill_gradient=font.fill_gradient,
                    stroke_color=font.stroke_color,
                    stroke_width=round(font.stroke_width_em * em_px, 2) if font.stroke_width_em is not None else None,
                    stroke_gradient=font.stroke_gradient,
                    outer_stroke_color=font.outer_stroke_color,
                    outer_stroke_width=round(font.outer_stroke_width_em * em_px, 2) if font.outer_stroke_width_em is not None else None,
                    outer_stroke_gradient=font.outer_stroke_gradient,
                    drop_shadow=shadow,
                    outer_glow=glow,
                    source_em_px=round(em_px, 2),
                    source_styles=spans,
                ),
            )
        return finish(edit)
