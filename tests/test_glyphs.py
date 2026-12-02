"""Glyph masks: ink fitting (instance and box-only detectors), disjoint ownership, scene assets,
neighbour blanking in OCR and lettering, mask-aware lettering providers, and page resampling."""

from __future__ import annotations

import asyncio
import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from urakatsu.core.results import LayoutDetection, LayoutDetections, LayoutMask
from urakatsu.pipeline.glyphs import (
    GLYPH_MASK,
    blank_other_glyphs,
    disjoint_glyphs,
    glyph_mask,
    read_glyph_mask,
    write_glyph_mask,
)
from urakatsu.pipeline.images import ImageCache
from urakatsu.pipeline.lettering import measure_stroke
from urakatsu.pipeline.projects import ProjectStore
from urakatsu.pipeline.stages.base import StageInput
from urakatsu.pipeline.stages.detection import DetectionStage
from urakatsu.pipeline.stages.lettering import MARGINS, LetteringStage
from urakatsu.pipeline.stages.ocr import OcrStage
from urakatsu.providers.base import FontReading, LetteringProvider, OcrProvider
from urakatsu.scene import AssetInput, AssetMetadata, At, Authored, Page, Session, SourceText
from urakatsu.scene import components as c


def _mask(x: int, y: int, pixels: np.ndarray) -> LayoutMask:
    h, w = pixels.shape
    return LayoutMask(x=x, y=y, width=w, height=h, pixels=pixels.astype(np.uint8))


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeDetector:
    id = "fake-detector"

    def __init__(self, detections: list[LayoutDetection], width: int, height: int):
        self._out = LayoutDetections(image_width=width, image_height=height, detections=detections)

    async def detect(self, image: Image.Image) -> LayoutDetections:
        return self._out


class _RecordingOcr(OcrProvider):
    id = "recording-ocr"
    name = "Recording OCR"

    def __init__(self):
        super().__init__()
        self.crops: list[np.ndarray] = []

    def _recognize(self, crops: list[Image.Image]) -> list[str]:
        self.crops = [np.asarray(crop.convert("RGB")).copy() for crop in crops]
        return [f"line-{i}" for i in range(len(crops))]


class _MaskAwareLettering(LetteringProvider):
    id = "mask-aware-reader"
    name = "Mask-aware reader"
    uses_glyph_masks = True

    def __init__(self, answer: FontReading):
        super().__init__()
        self.answer = answer
        self.crops: list[np.ndarray] = []
        self.masks: list[np.ndarray | None] = []

    def _read_fonts_with_masks(self, crops, masks):
        self.crops = [np.asarray(crop.convert("RGB")).copy() for crop in crops]
        self.masks = [np.asarray(mask.convert("L")).copy() if mask is not None else None for mask in masks]
        return [self.answer.model_copy(deep=True) for _ in crops]


def test_glyph_mask_extracts_glyphs_from_solid_box_and_keeps_paper_out():
    page = Image.new("RGB", (200, 200), "white")
    draw = ImageDraw.Draw(page)
    # Two spaced glyph bars inside a box, so paper sits between them.
    draw.rectangle((40, 40, 47, 90), fill="black")
    draw.rectangle((70, 40, 77, 90), fill="black")
    rgb = np.asarray(page, dtype=np.uint8)

    solid = _mask(35, 35, np.full((65, 50), 255, dtype=np.uint8))
    fitted, bbox = glyph_mask(solid, (35.0, 35.0, 85.0, 100.0), rgb)
    plane = np.zeros((200, 200), dtype=np.uint8)
    plane[fitted.y : fitted.y + fitted.height, fitted.x : fitted.x + fitted.width] = fitted.pixels

    # Both glyph bars are covered, while the paper gap at x=58 remains unmasked.
    assert plane[65, 43] == 255
    assert plane[65, 73] == 255
    assert plane[65, 58] == 0
    assert bbox == (35.0, 35.0, 85.0, 100.0)


def test_glyph_mask_clips_distant_specks_fills_counters_and_expands_cutoff_bbox():
    page = Image.new("RGB", (240, 240), "white")
    draw = ImageDraw.Draw(page)
    # Hollow square glyph with an enclosed white counter, plus a glyph extending slightly below bbox.
    draw.rectangle((60, 50, 84, 74), outline="black", width=4)
    draw.rectangle((68, 82, 76, 112), fill="black")
    # Distant speck in another panel/balloon.
    draw.rectangle((190, 190, 200, 200), fill="black")
    rgb = np.asarray(page, dtype=np.uint8)

    raw = np.zeros((240, 240), dtype=np.uint8)
    raw[50:75, 60:85] = np.where(rgb[50:75, 60:85, 0] == 0, 255, 0)  # stroke only, counter is 0
    raw[82:100, 68:77] = 255  # cut short at y=100 while ink continues to y=112
    raw[190:201, 190:201] = 255  # stray far speck
    fitted, bbox = glyph_mask(_mask(0, 0, raw), (56.0, 46.0, 88.0, 100.0), rgb)

    plane = np.zeros((240, 240), dtype=np.uint8)
    plane[fitted.y : fitted.y + fitted.height, fitted.x : fitted.x + fitted.width] = fitted.pixels

    assert plane[62, 72] == 255  # enclosed counter filled
    assert plane[110, 72] == 255  # cut-off glyph tail recovered
    assert plane[195, 195] == 0  # distant speck clipped
    assert bbox[3] >= 112.0  # bbox expanded over held cut-off glyph


def test_disjoint_glyphs_gives_shared_pixels_to_smaller_or_nearer_box():
    # Port of Koharu's suppress::tests::a_larger_box_gives_a_smaller_lettering_its_glyphs.
    def rect_glyphs(x0: int, y0: int, x1: int, y1: int) -> LayoutMask:
        p = np.zeros((100, 100), dtype=np.uint8)
        p[y0:y1, x0:x1] = 255
        return _mask(0, 0, p)

    detections = [
        LayoutDetection(0, "text", 0.9, (10.0, 10.0, 90.0, 90.0), 6400, rect_glyphs(10, 10, 90, 90)),
        LayoutDetection(0, "text", 0.5, (70.0, 5.0, 90.0, 95.0), 1800, rect_glyphs(70, 5, 90, 95)),
    ]
    disjoint_glyphs(detections)

    assert detections[0].mask.pixels[50, 50] == 255
    assert detections[0].mask.pixels[50, 80] == 0
    assert detections[1].mask.pixels[50, 80] == 255


def test_measure_stroke_ignores_thick_balloon_border_when_glyph_mask_is_given():
    image = Image.new("RGB", (140, 160), "white")
    draw = ImageDraw.Draw(image)
    # Thin 3px vertical crosses (size=24), plus a thick 18px black border bar inside the crop box.
    for row in range(4):
        x, y = 20, 16 + row * 30
        draw.rectangle((x, y + 11, x + 23, y + 13), fill="black")
        draw.rectangle((x + 11, y, x + 13, y + 23), fill="black")
    draw.rectangle((95, 10, 125, 150), fill="black")
    rgb = np.asarray(image, dtype=np.uint8)

    gmask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    gmask[12:140, 16:48] = 255

    unmasked = measure_stroke(rgb, vertical=True)
    masked = measure_stroke(rgb, vertical=True, glyph_mask=gmask)
    assert masked == pytest.approx(3 / 24, abs=0.03)
    assert unmasked is not None and unmasked > masked * 1.8


def test_pipeline_writes_glyph_masks_blanks_neighbours_in_ocr_and_passes_masks_to_lettering(tmp_path):
    # Page with two overlapping text boxes: left block has dark ink at x=30..36,
    # right remark reaches into left block's box at x=62..68.
    page_img = Image.new("RGB", (160, 160), "white")
    draw = ImageDraw.Draw(page_img)
    for row in range(4):
        y = 24 + row * 28
        draw.rectangle((28, y, 48, y + 4), fill=(10, 10, 10))
        draw.rectangle((36, y - 6, 40, y + 14), fill=(10, 10, 10))
    # Neighbouring remark whose glyphs sit inside the first block's wide bbox (x=64..70).
    draw.rectangle((64, 30, 70, 120), fill=(20, 20, 20))

    session = Session(tmp_path)
    edit = session.snapshot().edit()
    page = edit.add_page(Page(label="p1", width=160.0, height=160.0), At.END)
    edit.set_asset(
        page,
        "source",
        AssetInput(data=_png_bytes(page_img), media_type="image/png", metadata=AssetMetadata(width=160, height=160)),
    )
    snap = session.commit(edit.finish())

    d1 = LayoutDetection(0, "text", 0.95, (20.0, 16.0, 76.0, 140.0), 1, _mask(20, 16, np.full((124, 56), 255, np.uint8)))
    d2 = LayoutDetection(0, "text", 0.85, (60.0, 24.0, 110.0, 128.0), 1, _mask(60, 24, np.full((104, 50), 255, np.uint8)))
    detector = _FakeDetector([d1, d2], 160, 160)

    snap = session.commit(asyncio.run(DetectionStage().process(StageInput(snap, page, None, None, ImageCache()), detector)))
    text_regions = [
        e for e in snap.descendants(page)
        if (r := snap.component(e, c.Region)) is not None and r.kind == c.RegionKinds.TEXT
    ]
    assert len(text_regions) == 2
    for region in text_regions:
        gm = read_glyph_mask(snap, region)
        assert gm is not None and gm.width > 0 and gm.height > 0

    # OCR blanks d2's glyph column (x=64..70) inside d1's crop (which spans x=20..76).
    ocr = _RecordingOcr()
    snap = session.commit(asyncio.run(OcrStage().process(StageInput(snap, page, None, None, ImageCache()), ocr)))
    assert len(ocr.crops) == 2
    wide_crop = max(ocr.crops, key=lambda arr: arr.shape[1])
    # x=67 in page coords -> x = 67 - 20 = 47 in wide_crop; should be blanked to white median, while own ink at x=38-20=18 stays dark.
    assert wide_crop[60, 47, 0] > 200
    assert wide_crop[10, 18, 0] < 50 or wide_crop[:, :25, 0].min() < 50

    # Mask-aware LetteringProvider receives aligned RGB crops (with neighbour blanked) + glyph masks.
    reader = _MaskAwareLettering(FontReading(kernels={"gothic": 0.95}, weight=700.0))
    snap = session.commit(asyncio.run(LetteringStage().process(StageInput(snap, page, None, None, ImageCache()), reader)))
    assert len(reader.crops) == 2 * len(MARGINS)
    assert len(reader.masks) == 2 * len(MARGINS)
    for crop_arr, mask_arr in zip(reader.crops, reader.masks):
        assert mask_arr is not None
        assert mask_arr.shape == crop_arr.shape[:2]
        assert np.any(mask_arr != 0)


def test_swap_page_source_scales_region_glyph_masks_and_undoes(tmp_path):
    store = ProjectStore(tmp_path)
    project = store.create("p")
    page = store.import_page(project, "a.png", _png_bytes(Image.new("RGB", (100, 100), "white")))
    session = store.session(project)
    edit = session.snapshot().edit()
    region = edit.add_analysis_region(page, At.END, c.RegionKinds.TEXT, c.Geometry.rectangle(10, 20, 30, 40))
    write_glyph_mask(edit, region, _mask(10, 20, np.full((40, 30), 255, dtype=np.uint8)), (100, 100))
    session.commit(edit.finish())

    store.swap_page_source(project, page, _png_bytes(Image.new("RGB", (200, 300), "white")))
    scaled = read_glyph_mask(session.snapshot(), region)
    assert scaled is not None
    assert (scaled.x, scaled.y, scaled.width, scaled.height) == (20, 60, 60, 120)

    session.undo()
    restored = read_glyph_mask(session.snapshot(), region)
    assert restored is not None
    assert (restored.x, restored.y, restored.width, restored.height) == (10, 20, 30, 40)
