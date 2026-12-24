"""Text layers of an exported PSD: Photoshop has to find type it can edit, not only pixels."""

from __future__ import annotations

import io
import math
import re
import struct

import numpy as np
import pytest
from PIL import Image

from urakatsu.core.config import TypesettingConfig
from urakatsu.renderer import Renderer
from urakatsu.renderer.fonts import FontSystem
from urakatsu.renderer.psd import frame_psd
from urakatsu.renderer.psd_type import _photoshop_warp, engine_data, type_layer
from urakatsu.renderer.warp import Distortion
from urakatsu.scene import (
    AssetInput,
    AssetMetadata,
    At,
    Authored,
    Geometry,
    Page,
    Session,
    TextLayout,
    TextLayoutKind,
    Translation,
    Typography,
)
from urakatsu.scene import components as c


@pytest.fixture(scope="module")
def renderer():
    return Renderer(TypesettingConfig())


@pytest.fixture(scope="module")
def latin() -> str:
    system = FontSystem()
    for name in ("Arial", "Liberation Sans", "DejaVu Sans"):
        if system.family_exists(name):
            return name
    pytest.skip("no usable Latin font installed")


@pytest.fixture()
def render(tmp_path, renderer, latin):
    """The frame of a page with one text on it."""

    def one(text="Hello there", box=(40, 40, 320, 160), layout=None, styles=(), **typography):
        session = Session(tmp_path)
        edit = session.snapshot().edit()
        page = edit.add_page(Page(label="p", width=400, height=240))
        buffer = io.BytesIO()
        Image.new("RGB", (400, 240), (190, 200, 210)).save(buffer, "PNG")
        metadata = AssetMetadata(width=400, height=240)
        edit.set_asset(page, "source", AssetInput(data=buffer.getvalue(), media_type="image/png", metadata=metadata))
        content = edit.add_text_content(page)
        edit.set(content, Translation(text=Authored.user(text), language="en", styles=list(styles)))
        layer = edit.add_text_layer(page, At.END, content, TextLayout(kind=TextLayoutKind.PARAGRAPH, **(layout or {})))
        edit.set(layer, Geometry.rectangle(*box))
        settings = {"preferred_font": latin, "auto_fit": False, "size": 30, "stroke_width": 0.0, "origin": c.user()}
        edit.set(layer, Typography(**{**settings, **typography}))
        session.commit(edit.finish())
        rendered = renderer.render(session.snapshot(), page)
        return getattr(rendered, "frame", rendered)

    return one


def _text_layer(frame):
    return next(layer for layer in frame.layers if layer.setting is not None)


def _type(frame):
    return type_layer(_text_layer(frame), 0)


def _strings(block: bytes, key: str) -> list[str]:
    """The text engine's strings called ``key``, which are UTF-16 with brackets escaped."""
    found = re.findall(rb"/" + key.encode() + rb" \(\xfe\xff((?:\\.|[^\\)])*)\)", block, re.S)
    return [re.sub(rb"\\(.)", rb"\1", raw, flags=re.S).decode("utf-16-be") for raw in found]


def _lengths(block: bytes) -> list[list[int]]:
    """The run lengths of the paragraphs, then of the character styles."""
    return [[int(n) for n in found.split()] for found in re.findall(rb"/RunLengthArray \[([ \d]*)\]", block)]


def _transform(block: bytes) -> tuple[float, ...]:
    return struct.unpack(">6d", block[2:50])


def test_text_is_editable_type_with_the_page_s_line_breaks(render):
    made = _type(render("One (1) \\ é\nand 😀 two", alignment=c.TextAlignment.CENTER))
    keys = [key for key, _ in made.blocks]
    assert keys == [b"TySh"]  # nothing around the letters, so no layer style
    block = made.blocks[0][1]
    text = _strings(block, "Text")[0]
    assert text == "One (1) \\ é\rand 😀 two\r"
    paragraphs, styles = _lengths(block)
    assert paragraphs == [12, 11]  # an emoji counts as two, like in Photoshop
    assert sum(styles) == sum(paragraphs) == len(text.encode("utf-16-le")) // 2
    fonts = _strings(block, "Name")
    assert "AdobeInvisFont" in fonts and len(fonts) > 2


def test_the_base_style_says_everything_a_character_can_have(render):
    # Editors look a property up in the run, then here. One found in neither stops the text being set.
    block = _type(render()).blocks[0][1]
    base = block[block.index(b"/StyleSheetSet") : block.index(b"/FontSet")]
    for key in (b"FontCaps", b"FontBaseline", b"HorizontalScale", b"VerticalScale", b"BaselineShift", b"BaselineDirection", b"Ligatures"):
        assert b"/" + key + b" " in base


def test_each_character_keeps_its_own_style(render):
    styles = [c.TextStyle(start=4, end=7, color=(255, 0, 0, 255)), c.TextStyle(start=8, end=11, underline=True)]
    block = _type(render("one two six", styles=styles)).blocks[0][1]
    assert _lengths(block)[1] == [4, 3, 1, 4]
    assert b"/Values [ 1.0 1.0 0.0 0.0 ]" in block and b"/Underline true" in block


def test_borders_and_shadow_are_effects_and_the_pixels_are_bare_letters(render):
    plain = _type(render("BORDER", color=(0, 0, 0, 255)))
    shadow = c.DropShadow(dx=6, dy=4, blur=5, color=(0, 0, 0, 200))
    border = {"color": (0, 0, 0, 255), "stroke_color": (255, 255, 255, 255), "stroke_width": 5}
    one = _type(render("BORDER", drop_shadow=shadow, **border))
    assert [key for key, _ in one.blocks] == [b"TySh", b"lfx2"]
    style = one.blocks[1][1]
    assert b"FrFX" in style and b"DrSh" in style
    drawn = [np.asarray(made.image.crop(made.image.getchannel("A").getbbox())) for made in (one, plain)]
    assert np.array_equal(*drawn)  # or Photoshop would draw the border twice

    two = _type(render("BORDER", outer_stroke_color=(0, 0, 0, 255), outer_stroke_width=4, **border))
    assert [key for key, _ in two.blocks] == [b"TySh", b"lmfx"]
    sizes = [struct.unpack(">d", raw)[0] for raw in re.findall(rb"Sz  UntF#Pxl(.{8})", two.blocks[1][1], re.S)]
    assert len(sizes) == 2 and sizes[0] < sizes[1]  # the inner one first, on top


def test_see_through_letters_show_the_border_under_them(render):
    alone = _type(render("GHOST", color=(0, 0, 0, 102)))
    assert (b"iOpa", b"\x66\0\0\0") in alone.blocks
    bordered = _type(render("GHOST", color=(0, 0, 0, 102), stroke_color=(255, 255, 255, 255), stroke_width=5))
    assert b"iOpa" not in dict(bordered.blocks)
    assert b"/Values [ 1.0 0.6 0.6 0.6 ]" in bordered.blocks[0][1]


def test_perspective_stays_pixels_and_a_slant_does_not(render):
    corners = lambda *points: {"distort": [c.Point(x=x, y=y) for x, y in points]}  # noqa: E731
    assert _type(render(layout=corners((0, 0), (1, 0.25), (1, 0.75), (0, 1)))) is None
    slanted = _type(render(layout=corners((0.2, 0), (1.2, 0), (1, 1), (0, 1))))
    a, b, shear, d, _, _ = _transform(slanted.blocks[0][1])
    assert (a, b, d) == pytest.approx((1, 0, 1)) and shear == pytest.approx(-0.2 * 320 / 160)


def test_vertical_text_is_vertical_type(render):
    block = _type(render("縦書き", writing_mode=c.WritingMode.VERTICAL)).blocks[0][1]
    assert b"Vrtc" in block and b"/Procession 1" in block


def test_the_file_holds_type_for_the_text_and_none_for_the_page(render):
    data = frame_psd(render())
    assert data.count(b"8BIMTySh") == 1


def _photoshop_arc(bounds, value, x, y):
    """Where Photoshop's arc puts a point: round a circle whose inner edge's chord is the text's width."""
    left, top, right, bottom = bounds
    half = abs(value) * math.pi / 2
    radius = (right - left) / 2 / math.sin(half)
    angle = (x - (left + right) / 2) / ((right - left) / 2) * half
    if value > 0:
        out = radius + bottom - y
        return (left + right) / 2 + out * math.sin(angle), bottom + radius * math.cos(half) - out * math.cos(angle)
    out = radius + y - top
    return (left + right) / 2 + out * math.sin(angle), top - radius * math.cos(half) + out * math.cos(angle)


@pytest.mark.parametrize("bend", [0.5, -0.35])
@pytest.mark.parametrize("origin", [(200.0, 90.0), (120.0, 60.0)])  # in the middle of the layer, and off it
def test_an_arc_puts_the_letters_where_the_page_has_them(bend, origin):
    bent = Distortion.make(400.0, 160.0, "arc", bend, None)
    bounds = (-90.0, -40.0, 90.0, 12.0)
    warp = _photoshop_warp(bent, bounds, origin, False)
    assert warp.style == "warpArc" and warp.value * bend > 0
    scaled = (bounds[0] * warp.wide, bounds[1], bounds[2] * warp.wide, bounds[3])
    a, b, c_, d, e, f = warp.placement
    for x, y in ((-90, -40), (-30, 0), (0, 12), (75, -20), (90, 12)):
        u, v = _photoshop_arc(scaled, warp.value, x * warp.wide, y)
        assert (a * u + c_ * v + e, b * u + d * v + f) == pytest.approx(bent.warp(x + origin[0], y + origin[1]), abs=1e-6)


def test_the_other_warps_have_photoshop_s_names_and_directions():
    bounds, origin = (-90.0, -40.0, 90.0, 12.0), (200.0, 90.0)
    made = {
        style: _photoshop_warp(Distortion.make(400.0, 160.0, style, 0.4, None), bounds, origin, False)
        for style in ("arch", "bulge", "flag", "rise")
    }
    assert [made[style].style for style in ("arch", "bulge", "flag")] == ["warpArch", "warpBulge", "warpFlag"]
    assert made["arch"].value > 0 and made["bulge"].value > 0
    assert made["flag"].value < 0  # Photoshop's flag waves the other way
    assert made["rise"].value == 0 and made["rise"].placement[1] == pytest.approx(-0.4 * 160 / 400)  # a plain slant
    # Text in vertical columns can't be narrowed along its arc, so it stays pixels.
    assert _photoshop_warp(Distortion.make(400.0, 160.0, "arc", 0.4, None), bounds, origin, True) is None


def test_engine_data_escapes_and_nests():
    assert engine_data({"A": 1, "B": 0.5, "C": True, "D": "(\\"}) == (
        b"\n\n<<\n\t/A 1\n\t/B 0.5\n\t/C true\n\t/D (\xfe\xff\0\\(\0\\\\)\n>>"
    )
