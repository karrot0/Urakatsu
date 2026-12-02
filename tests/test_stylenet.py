"""Tests for rich layer effects (DropShadow, OuterGlow, double stroke, Korean script),
rich-text <s1> span transfer across translation, and 4-channel StyleNet model + provider."""

from __future__ import annotations

import asyncio
import io
import json
import math

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from urakatsu.core.registry import registry
from urakatsu.core.stage import Stage
from urakatsu.core.styles import SCRIPTS, default_styles, face, script_of
from urakatsu.pipeline.glyphs import write_glyph_mask
from urakatsu.pipeline.images import ImageCache
from urakatsu.pipeline.rich_text import (
    extract_source_spans,
    parse_styled_translation,
    serialize_styled_segment,
)
from urakatsu.pipeline.stages.base import StageInput
from urakatsu.pipeline.stages.lettering import LetteringStage
from urakatsu.pipeline.stages.translation import TranslationStage
from urakatsu.providers.base import ProviderSettings, TranslationProvider
from urakatsu.providers.lettering.stylenet import (
    StyleNetLetteringProvider,
    refine_reading_from_parts,
)
from urakatsu.providers.lettering.stylenet_network import (
    FILL_LINEAR,
    FILL_SOLID,
    PART_BG,
    PART_FILL,
    PART_STROKE1,
    PART_STROKE2,
    StyleNetConfig,
    build_stylenet,
    letterbox_crop_and_mask,
)
from urakatsu.renderer.renderer import Renderer
from urakatsu.scene import (
    AssetInput,
    AssetMetadata,
    At,
    Authored,
    DropShadow,
    Geometry,
    Gradient,
    GradientKind,
    GradientStop,
    LetteringStyle,
    OuterGlow,
    Page,
    RegionKinds,
    Relations,
    Session,
    SourceText,
    TextLayout,
    TextLayoutKind,
    Translation,
    Typography,
)
from urakatsu.scene import components as c


def _write_test_bundle(model, cfg: StyleNetConfig, bundle_dir) -> None:
    from safetensors.torch import save_file

    bundle_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(bundle_dir / "stylenet_config.json")
    kernels = ["gothic", "mincho", "rounded", "brush", "antique", "pop", "design", "handwriting"][: cfg.num_fonts]
    fonts = [{"path": f"f{i}.ttf", "weight": 400 + i * 50} for i in range(cfg.num_fonts)]
    (bundle_dir / "kernels.json").write_text(json.dumps(kernels), encoding="utf-8")
    (bundle_dir / "fonts.json").write_text(json.dumps(fonts), encoding="utf-8")
    tensors = {}
    for name, tensor in model.state_dict().items():
        t = tensor.detach().cpu()
        if t.is_floating_point():
            t = t.to(torch.bfloat16 if t.ndim >= 2 else torch.float32)
        tensors[name] = t.contiguous()
    save_file(tensors, str(bundle_dir / "model.safetensors"))


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_korean_script_is_supported_in_styles_and_script_detection():
    assert "Kore" in SCRIPTS
    styles = default_styles()
    assert face(styles, "antique", "Kore").family == "Adobe 고딕 Std"
    assert face(styles, "mincho", "Kore").family == "Adobe 명조 Std"
    assert script_of("스킬 그림자 추출!", None) == "Kore"
    assert script_of("Level Up", "ko-KR") == "Kore"


def test_renderer_draws_drop_shadow_outer_glow_and_double_stroke_without_clipping(tmp_path):
    session = Session(tmp_path)
    edit = session.snapshot().edit()
    page = edit.add_page(Page(label="p1", width=260, height=160), At.END)
    edit.set_asset(
        page,
        "source",
        AssetInput(data=_png_bytes(Image.new("RGB", (260, 160), (20, 24, 38))), media_type="image/png", metadata=AssetMetadata(width=260, height=160)),
    )
    content = edit.add_text_content(page)
    layer = edit.add_text_layer(page, At.END, content, TextLayout(kind=TextLayoutKind.PARAGRAPH))
    edit.set(layer, Geometry.rectangle(30, 30, 200, 100))
    edit.set(content, Translation(text=Authored.user("LEVEL UP!"), language="en-US"))
    edit.set(
        layer,
        Typography(
            size=28.0,
            auto_fit=False,
            color=(255, 255, 255, 220),
            stroke_color=(0, 40, 80, 255),
            stroke_width=3.0,
            outer_stroke_color=(0, 220, 255, 255),
            outer_stroke_width=3.0,
            drop_shadow=DropShadow(dx=6.0, dy=8.0, blur=6.0, color=(0, 0, 0, 200)),
            outer_glow=OuterGlow(radius=8.0, color=(0, 200, 255, 210)),
        ),
    )
    snap = session.commit(edit.finish())

    frame = Renderer().render(snap, page)
    text_layer = [ly for ly in frame.layers if ly.is_text()][0]
    layer_img = np.asarray(text_layer.image())
    assert layer_img.shape[2] == 4
    # Blurred shadow/glow produces intermediate soft alpha pixels (0 < alpha < 255) and cyan glow pixels.
    alphas = layer_img[:, :, 3]
    assert np.any((alphas > 15) & (alphas < 220))
    cyan_pixels = (layer_img[:, :, 2] > 180) & (layer_img[:, :, 0] < 60) & (alphas > 40)
    assert int(cyan_pixels.sum()) > 20


def test_rich_text_span_tags_round_trip_and_survive_translation_stage(tmp_path):
    gold = c.TextStyle(start=3, end=11, color=(255, 215, 0, 255), bold=True)
    tagged, palette = serialize_styled_segment("스킬 [그림자 추출] 획득!", [gold])
    assert tagged == "스킬 <s1>[그림자 추출]</s1> 획득!"
    assert "s1" in palette

    # Even if an LLM forgets a closing tag or reorders words, parsing strips tags cleanly and maps spans.
    clean, spans = parse_styled_translation("You gained <s1>[Shadow Extraction]</s1>!", palette)
    assert clean == "You gained [Shadow Extraction]!"
    assert len(spans) == 1
    assert clean[spans[0].start : spans[0].end] == "[Shadow Extraction]"
    assert spans[0].color == (255, 215, 0, 255) and spans[0].bold is True

    # Unclosed tag fallback: never leaks literal <s1> into bubble text.
    clean_unclosed, spans_unclosed = parse_styled_translation("Skill: <s1>[Shadow Extraction]", palette)
    assert "<s1>" not in clean_unclosed
    assert clean_unclosed[spans_unclosed[0].start : spans_unclosed[0].end] == "[Shadow Extraction]"

    # Full TranslationStage integration reading spans from LetteringStyle.source_styles.
    class _FakeTransSettings(ProviderSettings):
        pass

    class _EchoTagTranslator(TranslationProvider):
        id = "echo-tag-translator"
        name = "Echo Tag Translator"

        def __init__(self):
            super().__init__()
            from urakatsu.core.config import PipelineConfig

            self.settings = PipelineConfig()
            self.seen_segments: list[str] = []
            self.seen_instructions: str | None = None

        def vision_enabled(self) -> bool:
            return False

        async def translate(self, request) -> list[str]:
            self.seen_segments = list(request.segments)
            self.seen_instructions = request.instructions
            return ["Acquired <s1>[Shadow Extraction]</s1>!"]

    session = Session(tmp_path)
    edit = session.snapshot().edit()
    page = edit.add_page(Page(label="p1", width=200, height=100), At.END)
    edit.set_asset(page, "source", AssetInput(data=_png_bytes(Image.new("RGB", (200, 100), "white")), media_type="image/png"))
    region = edit.add_analysis_region(page, At.END, RegionKinds.TEXT, Geometry.rectangle(10, 10, 180, 60))
    content = edit.add_text_content(page)
    layer = edit.add_text_layer(page, At.END, content, TextLayout(kind=TextLayoutKind.PARAGRAPH))
    edit.relate(Relations.RECOGNIZED_FROM, content, region)
    edit.set(content, SourceText(text=Authored.user("스킬 [그림자 추출] 획득!"), language="ko-KR"))
    edit.set(layer, LetteringStyle(style="gothic", source_styles=[gold]))
    snap = session.commit(edit.finish())

    translator = _EchoTagTranslator()
    snap = session.commit(asyncio.run(TranslationStage().process(StageInput(snap, page, None, None, ImageCache()), translator)))
    assert translator.seen_segments == ["스킬 <s1>[그림자 추출]</s1> 획득!"]
    assert translator.seen_instructions and "<s1>" in translator.seen_instructions
    tr = snap.component(content, Translation)
    assert tr.text.value == "Acquired [Shadow Extraction]!"
    assert len(tr.styles) == 1 and tr.text.value[tr.styles[0].start : tr.styles[0].end] == "[Shadow Extraction]"
    assert tr.styles[0].color == (255, 215, 0, 255)


def test_extract_source_spans_splits_multicolor_glyphs():
    # 6 characters horizontally: first 4 white, last 2 bright gold on dark background.
    crop = np.full((40, 120, 3), 20, dtype=np.uint8)
    mask = np.zeros((40, 120), dtype=np.uint8)
    for i in range(6):
        x0, x1 = 6 + i * 18, 18 + i * 18
        col = (245, 245, 245) if i < 4 else (255, 200, 10)
        crop[10:30, x0:x1] = col
        mask[10:30, x0:x1] = 255
    dom_rgba, spans = extract_source_spans(crop, mask, "스킬레벨+5", vertical=False)
    assert dom_rgba is not None and dom_rgba[0] > 220 and dom_rgba[2] > 220
    assert len(spans) == 1
    assert "스킬레벨+5"[spans[0].start : spans[0].end] == "+5"
    assert spans[0].color[0] > 220 and spans[0].color[2] < 60


def test_stylenet_v1_forward_and_provider_end_to_end(tmp_path):
    assert registry.get(Stage.LETTERING, "urakatsu-styler") is StyleNetLetteringProvider
    assert registry.get(Stage.LETTERING, "urakatsu-styler").weight_sources()[0].repository == "Karrot/urakatsu-styler"

    cfg = StyleNetConfig(schema_version=1, image_size=128, num_fonts=8, dims=(16, 32, 64, 128), depths=(1, 1, 1, 1), neck_dim=32)
    model = build_stylenet(torch, cfg)

    rgb = np.full((60, 120, 3), 240, dtype=np.uint8)
    rgb[15:45, 20:100] = (20, 80, 220)
    gmask = np.zeros((60, 120), dtype=np.uint8)
    gmask[15:45, 20:100] = 255
    arr4, _ = letterbox_crop_and_mask(rgb, gmask, size=128)

    x = torch.from_numpy(np.stack([arr4, arr4], axis=0))
    out = model(x)
    s8 = 128 // 8
    assert out["font_logits"].shape == (2, 8)
    assert out["unmix_oklab"].shape == (2, 3, s8, s8)
    loss = sum(v.float().square().mean() for v in out.values())
    loss.backward()
    assert math.isfinite(float(loss.item()))

    # Simulate large BatchNorm running_var (>65504) to ensure bundle export stays finite in bfloat16/float32.
    model.neck[1].running_var.fill_(200000.0)
    bundle_dir = tmp_path / "bundle"
    _write_test_bundle(model, cfg, bundle_dir)

    from safetensors.torch import load_file

    exported_sd = load_file(str(bundle_dir / "model.safetensors"))
    assert all(torch.isfinite(v.float()).all() for v in exported_sd.values())
    assert exported_sd["neck.1.running_var"].dtype == torch.float32

    provider = StyleNetLetteringProvider({"weights_dir": str(bundle_dir)})
    provider._load()

    session = Session(tmp_path / "proj")
    edit = session.snapshot().edit()
    page = edit.add_page(Page(label="p1", width=200, height=120), At.END)
    page_img = Image.new("RGB", (200, 120), "white")
    draw = ImageDraw.Draw(page_img)
    draw.rectangle((30, 30, 150, 70), fill=(30, 100, 240))
    edit.set_asset(page, "source", AssetInput(data=_png_bytes(page_img), media_type="image/png", metadata=AssetMetadata(width=200, height=120)))
    region = edit.add_analysis_region(page, At.END, RegionKinds.TEXT, Geometry.rectangle(25, 25, 130, 50))
    from urakatsu.core.results import LayoutMask

    write_glyph_mask(edit, region, LayoutMask(x=30, y=30, width=120, height=40, pixels=np.full((40, 120), 255, np.uint8)), (200, 120))
    content = edit.add_text_content(page)
    layer = edit.add_text_layer(page, At.END, content, TextLayout(kind=TextLayoutKind.PARAGRAPH))
    edit.relate(Relations.RECOGNIZED_FROM, content, region)
    edit.set(content, SourceText(text=Authored.user("레벨 업!"), language="ko-KR"))
    snap = session.commit(edit.finish())

    snap = session.commit(asyncio.run(LetteringStage().process(StageInput(snap, page, None, None, ImageCache()), provider)))
    placed = snap.component(layer, LetteringStyle)
    assert placed is not None
    assert placed.color is not None


def test_stylenet_v2_forward_warmstart_and_provider(tmp_path):
    cfg_v1 = StyleNetConfig(schema_version=1, image_size=128, num_fonts=8, dims=(16, 32, 64, 128), depths=(1, 1, 1, 1), neck_dim=32)
    cfg_v2 = StyleNetConfig(schema_version=2, image_size=128, num_fonts=8, dims=(16, 32, 64, 128), depths=(1, 1, 1, 1), neck_dim=32)
    model_v1 = build_stylenet(torch, cfg_v1)
    model_v2 = build_stylenet(torch, cfg_v2)

    # Warm-start compatible backbone + font/kernel weights from v1 state dict.
    src_sd = model_v1.state_dict()
    dst_sd = model_v2.state_dict()
    compatible = {k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape}
    assert "stem.0.weight" in compatible and "head_font.weight" in compatible and "head_kernel.weight" in compatible
    model_v2.load_state_dict(compatible, strict=False)

    rgb = np.full((60, 360, 3), 240, dtype=np.uint8)
    rgb[15:45, 20:340] = (220, 60, 30)
    gmask = np.zeros((60, 360), dtype=np.uint8)
    gmask[15:45, 20:340] = 255
    arr4, _ = letterbox_crop_and_mask(rgb, gmask, size=128)

    x = torch.from_numpy(np.stack([arr4, arr4], axis=0))
    out = model_v2(x)
    s4 = 128 // 4
    assert out["part_logits"].shape == (2, 6, s4, s4)
    assert out["unmix_oklab"].shape == (2, 3, s4, s4)

    loss = sum(v.float().square().mean() for v in out.values())
    loss.backward()
    assert math.isfinite(float(loss.item()))

    bundle_dir = tmp_path / "bundle_v2"
    _write_test_bundle(model_v2, cfg_v2, bundle_dir)

    from safetensors.torch import load_file

    exported_sd = load_file(str(bundle_dir / "model.safetensors"))
    assert all(torch.isfinite(v.float()).all() for v in exported_sd.values())

    provider = StyleNetLetteringProvider({"weights_dir": str(bundle_dir)})
    provider._load()
    # Wide 6:1 crop triggers multi-tile zoomed inference + S/4 stitching cleanly.
    readings = provider._read_fonts_with_masks([Image.fromarray(rgb)], [Image.fromarray(gmask)])
    assert len(readings) == 1
    assert readings[0].color is not None


def test_pixel_gradient_and_stroke_refinement_exact():
    # Render #FF2414 (bottom) -> #FFE114 (top) 90-degree linear gradient + #FFFFFF s1 + #121216 s2.
    h, w = 120, 320
    crop = np.full((h, w, 3), (232, 228, 218), dtype=np.uint8)
    part_probs = np.zeros((h, w, 6), dtype=np.float32)
    part_probs[..., PART_BG] = 1.0

    # Outer border (#121216)
    crop[18:102, 28:292] = (18, 18, 22)
    part_probs[18:102, 28:292, PART_BG] = 0.0
    part_probs[18:102, 28:292, PART_STROKE2] = 0.95

    # Inner border (#FFFFFF)
    crop[26:94, 36:284] = (255, 255, 255)
    part_probs[26:94, 36:284, PART_STROKE2] = 0.0
    part_probs[26:94, 36:284, PART_STROKE1] = 0.95

    # Fill (#FF2414 at y=85 bottom -> #FFE114 at y=34 top => 90 deg Photoshop gradient)
    y0, y1 = 34, 86
    for y in range(y0, y1):
        t = (y1 - 1 - y) / max(y1 - 1 - y0, 1)  # 0 at bottom -> 1 at top
        col = tuple(int(round((1.0 - t) * a + t * b)) for a, b in zip((255, 36, 20), (255, 225, 20)))
        crop[y, 44:276] = col
    part_probs[y0:y1, 44:276, PART_STROKE1] = 0.0
    part_probs[y0:y1, 44:276, PART_FILL] = 0.98

    # Pass intentionally drifted neural fill/stroke predictions (beige fill, green stroke1, purple stroke2).
    from urakatsu.core.oklab import srgb_to_oklab

    beige = srgb_to_oklab(np.array((206, 177, 145), dtype=np.uint8))
    green = srgb_to_oklab(np.array((43, 98, 59), dtype=np.uint8))
    purple = srgb_to_oklab(np.array((90, 40, 110), dtype=np.uint8))

    fill_params = np.array([beige[0], beige[1], beige[2], beige[0], beige[1], beige[2], 0.0, 1.0, 5.0], dtype=np.float32)
    s1_params = np.array([-4.0, 0.14, green[0], green[1], green[2], green[0], green[1], green[2], 0.0, 1.0, 5.0], dtype=np.float32)
    s2_params = np.array([-4.0, 0.12, purple[0], purple[1], purple[2], purple[0], purple[1], purple[2], 0.0, 1.0, 5.0], dtype=np.float32)
    fk_probs = np.array([0.05, 0.90, 0.03, 0.02], dtype=np.float32)

    final_fk, color, fill_grad, s_col, _, _, os_col, _, _ = refine_reading_from_parts(
        crop_rgb=crop,
        part_probs=part_probs,
        fill_kind=FILL_LINEAR,
        fill_kind_probs=fk_probs,
        fill_params=fill_params,
        stroke_count=2,
        s1_params=s1_params,
        s2_params=s2_params,
    )
    assert final_fk == FILL_LINEAR and fill_grad is not None
    assert abs(fill_grad.angle - 90.0) <= 4.0
    c0, c1 = fill_grad.stops[0].color, fill_grad.stops[1].color
    assert max(abs(c0[i] - (255, 36, 20, 255)[i]) for i in range(4)) <= 8
    assert max(abs(c1[i] - (255, 225, 20, 255)[i]) for i in range(4)) <= 8
    assert s_col is not None and max(abs(s_col[i] - (255, 255, 255, 255)[i]) for i in range(4)) <= 6
    assert os_col is not None and max(abs(os_col[i] - (18, 18, 22, 255)[i]) for i in range(4)) <= 6


def test_renderer_scales_fx_proportionally_to_fitted_font_size(tmp_path):
    from urakatsu.core.config import TypesettingConfig
    from urakatsu.scene import LetteringStyle, OuterGlow, Page, TextLayout, TextLayoutKind, Translation

    session = Session(tmp_path)
    edit = session.snapshot().edit()
    page = edit.add_page(Page(label="p", width=260, height=140), At.END)
    edit.set_asset(
        page,
        "source",
        AssetInput(data=_png_bytes(Image.new("RGB", (260, 140), (240, 240, 240))), media_type="image/png", metadata=AssetMetadata(width=260, height=140)),
    )
    content = edit.add_text_content(page)
    edit.set(content, Translation(text=Authored.user("Vol. 1-26 Out Now from Dengeki Bunko!"), language="en-US"))
    layer = edit.add_text_layer(page, At.END, content, TextLayout(kind=TextLayoutKind.PARAGRAPH))
    edit.set(layer, Geometry.rectangle(20, 20, 220, 90))
    # Simulate large 150px source CJK text (~24px stroke, ~30px glow) fitted into small English (~22px).
    edit.set(
        layer,
        LetteringStyle(
            style="gothic",
            color=(255, 255, 255, 255),
            stroke_color=(20, 70, 160, 255),
            stroke_width=24.0,
            outer_glow=OuterGlow(radius=30.0, color=(0, 140, 255, 210)),
            source_em_px=150.0,
        ),
    )
    snap = session.commit(edit.finish())

    frame = Renderer(TypesettingConfig()).render(snap, page)
    text_layer = next(l for l in frame.layers if l.is_text())
    fitted_fs = text_layer.kind.font_size
    assert fitted_fs < 40.0
    # Glow pass should be scaled proportionally to fitted_fs (not bloated 30px on <28px text!).
    glow_passes = [p for p in text_layer.scene.passes if p.blur_px > 0.0]
    assert glow_passes and glow_passes[0].blur_px <= fitted_fs * 0.45 + 1e-3
    # Stroke pass dilation must stay crisp relative to fitted font size.
    stroke_passes = [p for p in text_layer.scene.passes if p.blur_px == 0.0 and p.runs and p.runs[0].embolden > 0.0]
    assert stroke_passes and stroke_passes[0].runs[0].embolden <= fitted_fs * 0.24 + 1e-3
