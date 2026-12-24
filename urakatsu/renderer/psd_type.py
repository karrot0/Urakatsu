"""Text layers a PSD keeps editable: Photoshop's type tool block and layer styles.

``type_layer`` turns a rendered text ``Layer`` into what makes Photoshop treat it as type:

- ``TySh``, the type itself: the text, its fonts, sizes, colours and leading as Photoshop's text
  engine reads them ("EngineData"), the transform that places it, and its warp;
- ``lfx2`` / ``lmfx``, the layer style: borders become Stroke effects, a gradient a Gradient
  Overlay, and the shadow and glow Drop Shadow and Outer Glow. The layer's pixels then hold the
  bare letters, as Photoshop's own files do, or each border would be drawn twice.

The text is written as point type with a line break where the page breaks each line, so Photoshop
sets the lines where the page has them instead of wrapping them again by its own rules. Justified
text is box type, which is the only kind Photoshop justifies. Until the text is edited, Photoshop
shows the layer's stored pixels.

Warps are Photoshop's own (``_photoshop_warp``). It has no perspective for type, so text in
perspective has no type layer (``type_layer`` returns ``None``) and stays pixels. A gradient on some of the characters is only in the pixels: the
characters themselves are the gradient's first colour.

Adobe documents the blocks but not the text engine's data. The field names, their order and the
default resources follow ag-psd (MIT, Agamnentzar), and were compared with files Photoshop saved.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from .frame import Affine, affine_apply, affine_mul, affine_translate
from .types import TextAlign

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image

    from .fonts import Font
    from .frame import Layer
    from .text_renderer import GradientSpec, Rgba, TextSetting
    from .warp import Distortion

# ---- descriptors (the "Descriptor structure" of Adobe's file format specification) ---------------

# Class ids of four letters Photoshop still writes with their length, unlike its other four-letter ones.
_SPELLED_OUT = ("warp", "time", "hold", "list")


@dataclass
class Obj:
    kind: str
    items: dict[str, Any]


@dataclass
class Enumerated:
    kind: str
    value: str


@dataclass
class Unit:
    unit: str  # "#Pxl", "#Prc", "#Ang" or "#Pnt"
    value: float


def _key(name: str) -> bytes:
    raw = name.encode("ascii")
    if len(raw) == 4 and name not in _SPELLED_OUT:
        return struct.pack(">I", 0) + raw
    return struct.pack(">I", len(raw)) + raw


def _unicode(text: str) -> bytes:
    raw = (text + "\0").encode("utf-16-be", "surrogatepass")
    return struct.pack(">I", len(raw) // 2) + raw


def _object(value: Obj) -> bytes:
    body = _unicode("") + _key(value.kind) + struct.pack(">I", len(value.items))
    return body + b"".join(_key(name) + _value(item) for name, item in value.items.items())


def _value(value: Any) -> bytes:
    if isinstance(value, bool):
        return b"bool" + struct.pack(">?", value)
    if isinstance(value, int):
        return b"long" + struct.pack(">i", value)
    if isinstance(value, float):
        return b"doub" + struct.pack(">d", value)
    if isinstance(value, str):
        return b"TEXT" + _unicode(value)
    if isinstance(value, bytes):
        return b"tdta" + struct.pack(">I", len(value)) + value
    if isinstance(value, Unit):
        return b"UntF" + value.unit.encode("ascii") + struct.pack(">d", value.value)
    if isinstance(value, Enumerated):
        return b"enum" + _key(value.kind) + _key(value.value)
    if isinstance(value, Obj):
        return b"Objc" + _object(value)
    if isinstance(value, list):
        return b"VlLs" + struct.pack(">I", len(value)) + b"".join(_value(item) for item in value)
    raise TypeError(f"no descriptor type for {type(value).__name__}")


def descriptor(value: Obj) -> bytes:
    """``value`` as a descriptor with its version, the way the tagged blocks hold one."""
    return struct.pack(">I", 16) + _object(value)


# ---- text engine data ------------------------------------------------------------------------------


def engine_data(value: dict[str, Any]) -> bytes:
    """``value`` in the text engine's PDF-like notation: ``<< /Key value >>``."""
    out = bytearray(b"\n\n")
    _engine_value(out, value, 0)
    return bytes(out)


def _number(value: float) -> bytes:
    if isinstance(value, int):
        return str(value).encode("ascii")
    text = f"{value if math.isfinite(value) else 0.0:.5f}".rstrip("0")
    return (text + "0" if text.endswith(".") else text).encode("ascii")


def _engine_value(out: bytearray, value: Any, indent: int) -> None:
    tabs = b"\t" * indent
    if isinstance(value, dict):
        out += tabs + b"<<\n"
        for key, item in value.items():
            out += tabs + b"\t/" + key.encode("ascii")
            nested = isinstance(item, dict)
            out += b"\n" if nested else b" "
            _engine_value(out, item, indent + 1 if nested or isinstance(item, list) else 0)
            out += b"\n"
        out += tabs + b">>"
    elif isinstance(value, list):
        if all(isinstance(item, (int, float)) for item in value):
            out += b"[" + b"".join(b" " + _number(item) for item in value) + b" ]"
            return
        out += b"[\n"
        for item in value:
            _engine_value(out, item, indent)
            out += b"\n"
        out += tabs + b"]"
    elif isinstance(value, bool):
        out += b"true" if value else b"false"
    elif isinstance(value, str):
        raw = b"\xfe\xff" + value.encode("utf-16-be", "surrogatepass")
        for special in (b"\\", b"(", b")"):
            raw = raw.replace(special, b"\\" + special)
        out += b"(" + raw + b")"
    else:
        out += _number(value)


def _engine_color(color: "Rgba") -> dict[str, Any]:
    r, g, b, a = color
    return {"Type": 1, "Values": [a / 255.0, r / 255.0, g / 255.0, b / 255.0]}


# Photoshop's own line breaking rules for Japanese, which every type layer carries.
_KINSOKU = [
    {
        "Name": "PhotoshopKinsokuHard",
        "NoStart": "、。，．・：；？！ー―’”）〕］｝〉》」』】ヽヾゝゞ々ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ゛゜?!)]},.:;℃℉¢％‰",
        "NoEnd": "‘“（〔［｛〈《「『【([{￥＄£＠§〒＃",
        "Keep": "―‥",
        "Hanging": "、。.,",
    },
    {
        "Name": "PhotoshopKinsokuSoft",
        "NoStart": "、。，．・：；？！’”）〕］｝〉》」』】ヽヾゝゞ々",
        "NoEnd": "‘“（〔［｛〈《「『【",
        "Keep": "―‥",
        "Hanging": "、。.,",
    },
]

_LEFT, _RIGHT, _CENTER, _JUSTIFY_ALL = 0, 1, 2, 6
# How far Photoshop's own text bounds reach above the first baseline and below the last, in font sizes
# (as saved in its files; it is about the same for every font).
_ABOVE, _BELOW = 0.86, 0.26


@dataclass(frozen=True)
class _Style:
    """How one character is set. ``leading`` is ``None`` for the paragraph's automatic leading."""

    font: str
    size: float
    faux_bold: bool
    faux_italic: bool
    color: "Rgba"
    underline: bool
    strikethrough: bool
    leading: Optional[float] = None


@dataclass
class _Type:
    text: str = ""  # each line ends with \r, the last one included
    styles: list[_Style] = field(default_factory=list)  # one per character
    justification: list[int] = field(default_factory=list)  # one per line
    auto_leading: float = 1.2  # times the font size
    tracking: int = 0
    vertical: bool = False
    box: Optional[tuple[float, float]] = None  # the size of box type; None is point type
    bounds: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # left, top, right, bottom, from the origin
    wide: float = 1.0  # the letters' horizontal scale


def _units(text: str) -> int:
    """How long ``text`` is to Photoshop, which counts UTF-16 units."""
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def _encode_type(spec: _Type) -> bytes:
    fonts = ["AdobeInvisFont"]  # always Photoshop's first font

    def sheet(style: _Style) -> dict[str, Any]:
        if style.font not in fonts:
            fonts.append(style.font)
        data: dict[str, Any] = {
            "Font": fonts.index(style.font),
            "FontSize": float(style.size),
            "FauxBold": style.faux_bold,
            "FauxItalic": style.faux_italic,
            "AutoLeading": style.leading is None,
        }
        if style.leading is not None:
            data["Leading"] = float(style.leading)
        data |= {"HorizontalScale": float(spec.wide), "Tracking": spec.tracking, "AutoKerning": True, "Kerning": 0}
        data |= {"Underline": style.underline, "Strikethrough": style.strikethrough}
        data["FillColor"] = _engine_color(style.color)
        return data

    def base_sheet(style: _Style) -> dict[str, Any]:
        """``style`` with everything else a character can have. The runs only say what they change, and
        an editor that looks up a property found nowhere fails to set the text at all."""
        return {
            "Leading": 0.0,
            "VerticalScale": 1.0,
            "BaselineShift": 0.0,
            "FontCaps": 0,
            "FontBaseline": 0,
            "Ligatures": True,
            "DLigatures": False,
            "BaselineDirection": 2,
            "Tsume": 0.0,
            "StyleRunAlignment": 2,
            "Language": 0,
            "NoBreak": False,
            "StrokeColor": _engine_color((0, 0, 0, 255)),
            "FillFlag": True,
            "StrokeFlag": False,
            "FillFirst": True,
            "YUnderline": 1,
            "OutlineWidth": 1.0,
            "CharacterDirection": 0,
            "HindiNumbers": False,
            "Kashida": 1,
            "DiacriticPos": 2,
        } | sheet(style)

    runs: list[tuple[_Style, int]] = []
    for character, style in zip(spec.text, spec.styles):
        if runs and runs[-1][0] == style:
            runs[-1] = (style, runs[-1][1] + _units(character))
        else:
            runs.append((style, _units(character)))
    style_runs = [{"StyleSheet": {"StyleSheetData": sheet(style)}} for style, _ in runs]

    def paragraph(justification: int) -> dict[str, Any]:
        return {
            "Justification": justification,
            "FirstLineIndent": 0.0,
            "StartIndent": 0.0,
            "EndIndent": 0.0,
            "SpaceBefore": 0.0,
            "SpaceAfter": 0.0,
            "AutoHyphenate": False,  # the page's own hyphens are in the text
            "HyphenatedWordSize": 6,
            "PreHyphen": 2,
            "PostHyphen": 2,
            "ConsecutiveHyphens": 8,
            "Zone": 36.0,
            "WordSpacing": [0.8, 1.0, 1.33],
            "LetterSpacing": [0.0, 0.0, 0.0],
            "GlyphSpacing": [1.0, 1.0, 1.0],
            "AutoLeading": float(spec.auto_leading),
            "LeadingType": 0,
            "Hanging": False,
            "Burasagari": False,
            "KinsokuOrder": 0,
            "EveryLineComposer": False,
        }

    adjustments = {"Axis": [1.0, 0.0, 1.0], "XY": [0.0, 0.0]}
    lines = spec.text.split("\r")[:-1]
    paragraph_runs = [
        {"ParagraphSheet": {"DefaultStyleSheet": 0, "Properties": paragraph(value)}, "Adjustments": adjustments}
        for value in spec.justification
    ]
    direction = 2 if spec.vertical else 0
    shape = 0 if spec.box is None else 1
    cookie: dict[str, Any] = {"ShapeType": shape}
    if spec.box is None:
        cookie["PointBase"] = [0.0, 0.0]
    else:
        cookie["BoxBounds"] = [0.0, 0.0, float(spec.box[0]), float(spec.box[1])]
    cookie["Base"] = {"ShapeType": shape, "TransformPoint0": [1.0, 0.0], "TransformPoint1": [0.0, 1.0], "TransformPoint2": [0.0, 0.0]}
    grid_color = _engine_color((0, 0, 255, 255))
    resources = {
        "KinsokuSet": _KINSOKU,
        "MojiKumiSet": [{"InternalName": f"Photoshop6MojiKumiSet{index}"} for index in (1, 2, 3, 4)],
        "TheNormalStyleSheet": 0,
        "TheNormalParagraphSheet": 0,
        "ParagraphSheetSet": [{"Name": "Normal RGB", "DefaultStyleSheet": 0, "Properties": paragraph(_LEFT)}],
        "StyleSheetSet": [{"Name": "Normal RGB", "StyleSheetData": base_sheet(spec.styles[0])}],
        "FontSet": [{"Name": name, "Script": 0, "FontType": 0, "Synthetic": 0} for name in fonts],
        "SuperscriptSize": 0.583,
        "SuperscriptPosition": 0.333,
        "SubscriptSize": 0.583,
        "SubscriptPosition": 0.333,
        "SmallCapSize": 0.7,
    }
    return engine_data(
        {
            "EngineDict": {
                "Editor": {"Text": spec.text},
                "ParagraphRun": {
                    "DefaultRunData": {"ParagraphSheet": {"DefaultStyleSheet": 0, "Properties": {}}, "Adjustments": adjustments},
                    "RunArray": paragraph_runs,
                    "RunLengthArray": [_units(line) + 1 for line in lines],
                    "IsJoinable": 1,
                },
                "StyleRun": {
                    "DefaultRunData": {"StyleSheet": {"StyleSheetData": {}}},
                    "RunArray": style_runs,
                    "RunLengthArray": [length for _, length in runs],
                    "IsJoinable": 2,
                },
                "GridInfo": {
                    "GridIsOn": False,
                    "ShowGrid": False,
                    "GridSize": 18.0,
                    "GridLeading": 22.0,
                    "GridColor": grid_color,
                    "GridLeadingFillColor": grid_color,
                    "AlignLineHeightToGridFlags": False,
                },
                "AntiAlias": 4,
                "UseFractionalGlyphWidths": True,
                "Rendered": {
                    "Version": 1,
                    "Shapes": {
                        "WritingDirection": direction,
                        "Children": [
                            {
                                "ShapeType": shape,
                                "Procession": 1 if spec.vertical else 0,
                                "Lines": {"WritingDirection": direction, "Children": []},
                                "Cookie": {"Photoshop": cookie},
                            }
                        ],
                    },
                },
            },
            "ResourceDict": resources,
            "DocumentResources": resources,
        }
    )


# ---- from the page's layout to type ----------------------------------------------------------------


def photoshop_font_name(font: "Font") -> str:
    """The PostScript name Photoshop finds ``font`` by. A variable font set at a weight goes by its
    named instance nearest to it (``NotoSans-Black``), since the file's own name is its default one."""
    tt = font._tt
    if not font.variations or "fvar" not in tt or not tt["fvar"].instances:
        return font.post_script_name
    axes = {axis.axisTag: max(axis.maxValue - axis.minValue, 1e-6) for axis in tt["fvar"].axes}
    defaults = {axis.axisTag: axis.defaultValue for axis in tt["fvar"].axes}

    def distance(instance) -> float:
        wanted = defaults | font.variations
        return sum(abs(instance.coordinates.get(tag, defaults[tag]) - wanted[tag]) / span for tag, span in axes.items())

    nearest = min(tt["fvar"].instances, key=distance)
    names = tt["name"]
    known = nearest.postscriptNameID
    if known not in (None, 0xFFFF) and names.getDebugName(known):
        return names.getDebugName(known)
    # Unnamed instances are called after the family's prefix and their style (Adobe Technical Note 5902).
    prefix = names.getDebugName(25) or names.getDebugName(16) or names.getDebugName(1)
    style = names.getDebugName(nearest.subfamilyNameID)
    if not prefix or not style:
        return font.post_script_name
    clean = ["".join(ch for ch in part if ch.isascii() and ch.isalnum()) for part in (prefix, style)]
    return "-".join(clean)


def _letter_height(font: "Font", size: float) -> float:
    """How far below the top of box type Photoshop stands the first baseline: the height of a "d"."""
    glyph = font.hb_font.get_nominal_glyph(ord("d"))
    bounds = font.glyph_bounds(glyph, size) if glyph is not None else None
    return bounds[3] if bounds is not None else font.metrics(size)[0]


def _set_type(setting: "TextSetting", text: str, align: TextAlign, vertical: bool) -> tuple[_Type, tuple[float, float]]:
    """The layout as type, and where its origin stands in the layout: the start, middle or end of the
    first line's baseline by its alignment, or the top left corner of box type."""
    layout, options = setting.layout, setting.options
    justified = align is TextAlign.JUSTIFY and not vertical
    spec = _Type(vertical=vertical, tracking=round(setting.tracking))
    names: dict[int, str] = {}
    fallback: Optional[_Style] = None
    lines: list[tuple[str, list[Optional[_Style]]]] = []
    extents: list[tuple[float, float]] = []  # where each line starts along itself, and how long it is
    for line in layout.lines:
        start, end = line.range
        words = text[start:end].rstrip()
        styles: list[Optional[_Style]] = [None] * len(words)
        hyphen: Optional[_Style] = None
        advance = 0.0
        for glyph in line.glyphs:
            rich = setting.styles[min(max(glyph.cluster, 0), len(setting.styles) - 1)] if setting.styles else None
            color = options.color
            if rich is not None and rich.gradient is not None:
                color = rich.gradient.stops[0][1]
            elif rich is not None and rich.color is not None:
                color = rich.color
            style = _Style(
                font=names.setdefault(id(glyph.font), photoshop_font_name(glyph.font)),
                size=round(layout.font_size * glyph.scale, 2),
                faux_bold=glyph.font.synthetic_bold(),
                faux_italic=glyph.font.synthetic_skew() is not None,
                color=color,
                underline=rich is not None and rich.underline,
                strikethrough=rich is not None and rich.strikethrough,
            )
            fallback = fallback or style
            at = glyph.cluster - start
            if 0 <= at < len(words):
                styles[at] = styles[at] or style
            elif glyph.cluster >= end and words:
                hyphen = style  # the break's own hyphen stands past the line's text
            else:
                continue  # a space the line ends with
            advance += abs(glyph.y_advance if vertical else glyph.x_advance)
        if hyphen is not None:
            words += "-"
            styles.append(styles[-1] or hyphen)
        lines.append((words, styles))
        extents.append((line.baseline[1] if vertical else line.baseline[0], advance))
    assert fallback is not None  # the caller has checked that something is drawn

    # Leading. Lines a constant number of sizes apart get automatic leading, which follows the size
    # when it is changed in Photoshop; others get their own distance from the line above.
    across = [line.baseline[0] if vertical else line.baseline[1] for line in layout.lines]
    gaps = [abs(b - a) for a, b in zip(across, across[1:])]
    size = max((style.size for _, styles in lines for style in styles if style is not None), default=fallback.size)
    same_size = all(style.size == size for _, styles in lines for style in styles if style is not None)
    automatic = same_size and all(abs(gap - gaps[0]) < 0.01 * size for gap in gaps)
    if gaps and automatic:
        spec.auto_leading = round(gaps[0] / size, 4)
    elif not gaps:
        spec.auto_leading = setting.line_height

    current = next((style for _, styles in lines for style in styles if style is not None), fallback)
    last = len(lines) - 1
    for index, (words, styles) in enumerate(lines):
        leading = None if automatic or not gaps else round(gaps[max(index - 1, 0)], 2)
        for style in [*styles, None]:  # the line break is set like the character before it
            current = style or current
            spec.styles.append(replace(current, leading=leading))
        spec.text += words + "\r"
        # A justified paragraph's last line stands at its start, like the page's.
        ends = index == last or text[layout.lines[index].range[1] :][:1] in ("\n", "\r", "\u0085")
        spec.justification.append({TextAlign.CENTER: _CENTER, TextAlign.RIGHT: _RIGHT}.get(align, _JUSTIFY_ALL if justified and not ends else _LEFT))

    widest = max(range(len(extents)), key=lambda index: extents[index][1])
    along, length = extents[widest]
    x, y = setting.origin
    if justified:
        ascent = max((_letter_height(glyph.font, layout.font_size * glyph.scale) for glyph in layout.lines[0].glyphs), default=size)
        spec.box = (length, max(layout.height, across[-1] - across[0] + ascent + size))
        spec.bounds = (0.0, 0.0, *spec.box)
        return spec, (x + along, y + across[0] - ascent)
    along += {TextAlign.CENTER: length / 2, TextAlign.RIGHT: length}.get(align, 0.0)
    near = min(start for start, _ in extents) - along
    far = max(start + advance for start, advance in extents) - along
    if vertical:  # the origin stands in the middle of the first column, and the columns go left
        spec.bounds = (across[-1] - across[0] - size / 2, near, size / 2, far)
    else:
        spec.bounds = (near, -_ABOVE * size, far, across[-1] - across[0] + _BELOW * size)
    return spec, ((x + across[0], y + along) if vertical else (x + along, y + across[0]))


# ---- layer styles ----------------------------------------------------------------------------------


def _rgb(color: "Rgba") -> Obj:
    return Obj("RGBC", {"Rd  ": float(color[0]), "Grn ": float(color[1]), "Bl  ": float(color[2])})


def _percent(alpha: int) -> Unit:
    return Unit("#Prc", alpha / 255.0 * 100.0)


def _effect(kind: str, items: dict[str, Any]) -> Obj:
    return Obj(kind, {"enab": True, "present": True, "showInDialog": True, **items})


_NORMAL = Enumerated("BlnM", "Nrml")


def _contour() -> Obj:
    points = [Obj("CrPt", {"Hrzn": value, "Vrtc": value}) for value in (0.0, 255.0)]
    return Obj("ShpC", {"Nm  ": "Linear", "Crv ": points})


def _gradient(spec: "GradientSpec", turned: float) -> dict[str, Any]:
    """A gradient's fields in an effect. ``turned`` is the layer's rotation in degrees (clockwise),
    which Photoshop does not apply to a style's angle."""
    stops = [(min(max(offset, 0.0), 1.0), color) for offset, color in sorted(spec.stops, key=lambda stop: stop[0])]
    if len(stops) == 1:
        stops *= 2
    colors = [
        Obj("Clrt", {"Clr ": _rgb(color), "Type": Enumerated("Clry", "UsrS"), "Lctn": round(offset * 4096), "Mdpn": 50})
        for offset, color in stops
    ]
    opacities = [Obj("TrnS", {"Opct": _percent(color[3]), "Lctn": round(offset * 4096), "Mdpn": 50}) for offset, color in stops]
    return {
        "Grad": Obj("Grdn", {"Nm  ": "Custom", "GrdF": Enumerated("GrdF", "CstS"), "Intr": 4096.0, "Clrs": colors, "Trns": opacities}),
        "Angl": Unit("#Ang", (spec.angle - turned + 180.0) % 360.0 - 180.0),
        "Type": Enumerated("GrdT", "Rdl " if spec.kind == "radial" else "Lnr "),
        "Rvrs": False,
        "Dthr": False,
        "Algn": True,
        "Scl ": Unit("#Prc", 100.0),
        "Ofst": Obj("Pnt ", {"Hrzn": Unit("#Prc", 0.0), "Vrtc": Unit("#Prc", 0.0)}),
    }


def _stroke(color: "Rgba", width: float, gradient: Optional["GradientSpec"], turned: float) -> Obj:
    paint = Enumerated("FrFl", "SClr" if gradient is None else "GrFl")
    items: dict[str, Any] = {"Styl": Enumerated("FStl", "OutF"), "PntT": paint, "Md  ": _NORMAL}
    items |= {"Opct": _percent(color[3] if gradient is None else 255), "Sz  ": Unit("#Pxl", width), "Clr ": _rgb(color)}
    if gradient is not None:
        items |= _gradient(gradient, turned)
    return _effect("FrFX", items)


def _spread(solid: float, soft: float) -> dict[str, Any]:
    """An effect's size and spread: a silhouette grown by ``solid`` pixels, then blurred by ``soft``."""
    size = solid + soft
    return {"Ckmt": Unit("#Pxl", round(solid / size * 100.0) if size > 0 else 0.0), "blur": Unit("#Pxl", size)}


def _style(setting: "TextSetting", linear: Affine, scale: float, gradient: Optional["GradientSpec"]) -> Optional[tuple[bytes, bytes]]:
    """The layer style that draws the text's borders, shadow, glow and ``gradient``, or ``None``."""
    options = setting.options
    turned = math.degrees(math.atan2(linear[1], linear[0]))

    inner = max(options.stroke.width_px, 0.0) * scale if options.stroke is not None else 0.0
    outer = max(options.outer_stroke.width_px, 0.0) * scale if options.outer_stroke is not None else 0.0
    effects: dict[str, Any] = {}
    shadow = options.drop_shadow
    if shadow is not None and shadow.color[3] > 0:
        dx, dy = affine_apply((*linear[:4], 0.0, 0.0), shadow.dx, shadow.dy)
        items = {"Md  ": _NORMAL, "Clr ": _rgb(shadow.color), "Opct": _percent(shadow.color[3]), "uglg": False}
        # The angle is where the light comes from: the side away from the shadow.
        items |= {"lagl": Unit("#Ang", math.degrees(math.atan2(dy, -dx))), "Dstn": Unit("#Pxl", math.hypot(dx, dy))}
        items |= _spread(inner + outer, max(shadow.blur_px, 0.0) * scale)
        items |= {"Nose": Unit("#Prc", 0.0), "AntA": False, "TrnS": _contour(), "layerConceals": False}
        effects["DrSh"] = _effect("DrSh", items)
    glow = options.outer_glow
    if glow is not None and glow.radius_px > 0.0 and glow.color[3] > 0:
        items = {"Md  ": _NORMAL, "Clr ": _rgb(glow.color), "Opct": _percent(glow.color[3]), "GlwT": Enumerated("BETE", "SfBL")}
        items |= _spread(inner + outer + glow.radius_px * 0.35 * scale, glow.radius_px * scale)
        items |= {"Nose": Unit("#Prc", 0.0), "ShdN": Unit("#Prc", 0.0), "AntA": False, "TrnS": _contour(), "Inpr": Unit("#Prc", 50.0)}
        effects["OrGl"] = _effect("OrGl", items)
    if gradient is not None:
        effects["GrFl"] = _effect("GrFl", {"Md  ": _NORMAL, "Opct": Unit("#Prc", 100.0), **_gradient(gradient, turned)})
    # Both borders grow from the letters' edge, the first in the list on top.
    strokes = []
    if options.stroke is not None and inner > 0.0 and (options.stroke.color[3] > 0 or options.stroke_gradient):
        strokes.append(_stroke(options.stroke.color, inner, options.stroke_gradient, turned))
    if options.outer_stroke is not None and outer > 0.0 and (options.outer_stroke.color[3] > 0 or options.outer_stroke_gradient):
        strokes.append(_stroke(options.outer_stroke.color, inner + outer, options.outer_stroke_gradient, turned))
    if len(strokes) == 1:
        effects["FrFX"] = strokes[0]
    elif strokes:
        effects["frameFXMulti"] = strokes
    if not effects:
        return None
    count = len(effects) - 1 + max(len(strokes), 1)
    body = Obj("null", {"Scl ": Unit("#Prc", 100.0), "masterFXSwitch": True, **effects, "numModifyingFX": count})
    # A style that has an effect twice goes in a block of its own, since Photoshop CC 2015.
    return (b"lmfx" if len(strokes) > 1 else b"lfx2", struct.pack(">I", 0) + descriptor(body))


# ---- the layer -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Warp:
    """One of Photoshop's warps standing in for the page's."""

    placement: Affine  # from the type's own axes, its origin at (0, 0), to the layer's
    style: str = "warpNone"
    value: float = 0.0  # -1..1
    wide: float = 1.0  # the letters' horizontal scale


def _bow(rise: float, width: float) -> float:
    """The value at which Photoshop bows an edge ``width`` long by ``rise`` at its middle: it follows
    a circle through the edge's ends, whose half angle at the full value is a right angle."""
    return 4.0 / math.pi * math.atan(2.0 * rise / width)


def _photoshop_warp(bent: "Distortion", bounds: tuple[float, float, float, float], origin: tuple[float, float], vertical: bool) -> Optional[_Warp]:
    """``bent``'s warp as Photoshop makes it, or ``None`` when Photoshop has none like it.

    The page bends the layer's whole box and Photoshop the text's ``bounds`` alone, each with curves
    of its own, so the value that gives the same letters is worked out here, and the placement takes
    up what a plain transform can."""
    plain = affine_translate(*origin)
    left, top, right, bottom = (edge + origin[index % 2] for index, edge in enumerate(bounds))
    width, height = right - left, bottom - top
    w, h, bend = bent.width, bent.height, bent.bend
    if bent.style is None or width <= 0.0 or height <= 0.0:
        return _Warp(plain)

    if bent.style == "arc":
        # Both set the text round a circle. Photoshop keeps the inner edge's chord as long as the text
        # is wide, the page its middle line's length, so the letters are made narrower to match.
        radius = w / (abs(bend) * math.pi)
        half = width / 2.0 / radius
        inner = radius + h / 2.0 - (bottom if bend > 0.0 else h - top)
        wide = 2.0 * math.sin(half) * inner / width
        if vertical or half > math.pi / 2.0 or wide < 0.1:
            return None
        down = 1.0 if bend > 0.0 else -1.0
        # The circle's centre, in the type's axes and on the page, and how far round the text's middle is.
        edge = bounds[3] if bend > 0.0 else bounds[1]
        center = ((bounds[0] + bounds[2]) / 2.0 * wide, edge + down * inner * math.cos(half))
        turn = down * ((left + right) / 2.0 - w / 2.0) / radius
        cos, sin = math.cos(turn), math.sin(turn)
        placement = affine_mul((cos, sin, -sin, cos, w / 2.0, h / 2.0 + down * radius), affine_translate(-center[0], -center[1]))
        return _Warp(placement, "warpArc", down * half / (math.pi / 2.0), wide)

    if bent.style == "bulge":

        def growth(x: float) -> float:
            return bent.warp(x, h / 2.0 + 1.0)[1] - h / 2.0

        ends = (growth(left) + growth(right)) / 2.0
        if ends < 0.1:
            return None
        rise = height / 2.0 * (growth((left + right) / 2.0) - ends) / ends
        return _Warp(affine_mul((1.0, 0.0, 0.0, ends, 0.0, h / 2.0 * (1.0 - ends)), plain), "warpBulge", _bow(rise, width))

    # The others move the letters up and down only: by a slant, which the placement takes, and a curve.
    along = np.linspace(0.0, 1.0, 33)
    moved = np.array([bent.warp(left + width * t, 0.0)[1] for t in along])
    curve = along * (1.0 - along) * (4.0 if bent.style == "arch" else 1.0 - 2.0 * along)
    (amount, slant, shift), *_ = np.linalg.lstsq(np.stack([curve, along, np.ones_like(along)], axis=1), moved, rcond=None)
    placement = affine_mul((1.0, float(slant) / width, 0.0, 1.0, 0.0, float(shift - slant * left / width)), plain)
    if bent.style == "arch":
        return _Warp(placement, "warpArch", _bow(-float(amount), width))
    if bent.style == "flag":  # Photoshop's waves the other way, by up to 6 heights times the curve
        return _Warp(placement, "warpFlag", max(-1.0, min(1.0, -float(amount) / (6.0 * height))))
    return _Warp(placement)  # a rise is all slant


@dataclass
class TypeLayer:
    image: "Image.Image"  # the bare letters, cropped to the layer's bounds
    blocks: list[tuple[bytes, bytes]]  # tagged blocks: key and data


def type_layer(layer: "Layer", index: int) -> Optional[TypeLayer]:
    """``layer`` as editable type, the ``index``-th of its file, or ``None`` when it can only be pixels:
    in perspective, bent in a way Photoshop has no warp for, or with nothing drawn."""
    from .text_renderer import TextRenderer, TextScene, translate

    setting = layer.setting
    if setting is None or layer.scene is None or not any(line.glyphs for line in setting.layout.lines):
        return None
    transform = layer.placement
    bent = layer.distortion
    if bent is not None:
        if bent.homography is not None:
            a, b, c, d, e, f, g, h = bent.homography
            if abs(g) > 1e-6 or abs(h) > 1e-6:
                return None
            # The corners moved to a parallelogram, which is a plain transform.
            wide, high = bent.width, bent.height
            transform = affine_mul(transform, (a, d * high / wide, b * wide / high, e, c * wide, f * high))
    options = setting.options
    metadata = layer.kind

    # The layer's pixels: the letters alone, since the layer style draws the rest around them.
    colored = any(style is not None and (style.color is not None or style.gradient is not None) for style in setting.styles)
    gradient = options.fill_gradient if not colored else None
    # Text see-through all over gets the layer's Fill opacity, which leaves its border and shadow alone.
    see_through = options.color[3] < 255 and options.fill_gradient is None and not colored
    border = options.stroke or options.outer_stroke
    if see_through and border is not None and border.width_px > 0.0 and border.color[3] == 255 and options.stroke_gradient is None:
        # The page shows the border through the letters, but a layer style's stops at their edge.
        share = options.color[3] / 255.0
        mixed = tuple(round(over * share + under * (1.0 - share)) for over, under in zip(options.color[:3], border.color[:3]))
        options = replace(options, color=(*mixed, 255))
        see_through = False
    bare = replace(options, stroke=None, outer_stroke=None, drop_shadow=None, outer_glow=None)
    if see_through or gradient is not None:
        bare = replace(bare, color=(*options.color[:3], 255), fill_gradient=None)
    scene = TextScene()
    TextRenderer().render(scene, setting.layout, metadata.writing_mode, bare, translate(*setting.origin), setting.styles)
    letters = replace(layer, scene=scene)

    spec, origin = _set_type(replace(setting, options=bare), metadata.text, metadata.alignment, metadata.writing_mode.is_vertical())
    warp: Optional[_Warp] = _Warp(affine_translate(*origin))
    if bent is not None:
        warp = _photoshop_warp(bent, spec.bounds, origin, spec.vertical)
        if warp is None:
            return None
    spec.wide = warp.wide
    box = (spec.bounds[0] * warp.wide, spec.bounds[1], spec.bounds[2] * warp.wide, spec.bounds[3])
    if spec.box is not None:
        spec.box = (spec.box[0] * warp.wide, spec.box[1])
    placed = affine_mul(transform, warp.placement)
    edges = {name: Unit("#Pnt", value) for name, value in zip(("Left", "Top ", "Rght", "Btom"), box)}
    orientation = Enumerated("Ornt", "Vrtc" if spec.vertical else "Hrzn")
    type_ = Obj(
        "TxLr",
        {
            "Txt ": spec.text[:-1],
            "textGridding": Enumerated("textGridding", "None"),
            "Ornt": orientation,
            "AntA": Enumerated("Annt", "AnSm"),
            "bounds": Obj("bounds", edges),
            "boundingBox": Obj("boundingBox", edges),
            "TextIndex": index,
            "EngineData": _encode_type(spec),
        },
    )
    warped = Obj(
        "warp",
        {
            "warpStyle": Enumerated("warpStyle", warp.style),
            "warpValue": warp.value * 100.0,
            "warpPerspective": 0.0,
            "warpPerspectiveOther": 0.0,
            "warpRotate": Enumerated("Ornt", "Hrzn"),
        },
    )
    data = struct.pack(">H6d", 1, *placed) + struct.pack(">H", 50) + descriptor(type_)
    data += struct.pack(">H", 1) + descriptor(warped) + struct.pack(">4f", *(box if warp.value else (0.0, 0.0, 0.0, 0.0)))
    blocks = [(b"TySh", data)]
    scale = math.sqrt(abs(transform[0] * transform[3] - transform[1] * transform[2]))
    style = _style(setting, transform, scale, gradient)
    if style is not None:
        blocks.append(style)
    if see_through:
        blocks.append((b"iOpa", struct.pack(">B3x", options.color[3])))
    return TypeLayer(image=letters.image(), blocks=blocks)
