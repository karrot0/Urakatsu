"""StyleNet lettering provider: 4-channel ``[RGB, Glyph_Mask]`` font & layer-effect reader.

Reads typeface style kernels, font weight, solid/gradient fills, fill opacity, single/double
borders (solid or gradient), drop shadows, outer glows, and per-pixel unmixed OKLab colours for
rich-text multi-color span splitting in a single forward pass per text block.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Optional

import cv2
import numpy as np
from PIL import Image
from pydantic import Field

from urakatsu.core.errors import ModelLoadError, ProcessingError
from urakatsu.core.oklab import oklab_to_srgb_u8, srgb_to_oklab
from urakatsu.core.registry import register
from urakatsu.core.styles import STYLES
from urakatsu.providers.base import FontReading, LetteringProvider, ProviderSettings
from urakatsu.runtimes.store import HuggingFaceFile, WeightSource
from urakatsu.scene import components as c

from .font_names import weight_of
from .stylenet_network import (
    FILL_HOLLOW,
    FILL_LINEAR,
    FILL_RADIAL,
    FILL_SOLID,
    PART_FILL,
    PART_STROKE1,
    PART_STROKE2,
    StyleNetConfig,
    angle_from_cos_sin,
    build_stylenet,
    letterbox_crop_and_mask,
    unletterbox_map,
)

log = logging.getLogger(__name__)

DEFAULT_REPOSITORY = "Karrot/urakatsu-styler"
CONFIG_FILE = "stylenet_config.json"
WEIGHTS_FILE = "model.safetensors"
KERNELS_FILE = "kernels.json"
FONTS_FILE = "fonts.json"

BATCH = 8
SHADOW_THRESHOLD = 0.5
GLOW_THRESHOLD = 0.5
MULTICOLOR_THRESHOLD = 0.5
GRADIENT_STROKE_THRESHOLD = 0.5


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _oklab_rgba(lab3: np.ndarray, alpha_logit: float) -> tuple[int, int, int, int]:
    rgb = oklab_to_srgb_u8(np.asarray(lab3, dtype=np.float32))
    alpha = int(round(min(max(_sigmoid(float(alpha_logit)), 0.0), 1.0) * 255.0))
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]), alpha)


def _build_gradient_from_angle(
    kind: c.GradientKind,
    stop0_lab: np.ndarray,
    stop1_lab: np.ndarray,
    angle: float,
    alpha_logit: float,
) -> c.Gradient:
    c0 = _oklab_rgba(stop0_lab, alpha_logit)
    c1 = _oklab_rgba(stop1_lab, alpha_logit)
    return c.Gradient(
        kind=kind,
        angle=angle if kind is c.GradientKind.LINEAR else 0.0,
        stops=[c.GradientStop(offset=0.0, color=c0), c.GradientStop(offset=1.0, color=c1)],
    )


def _build_gradient(kind: c.GradientKind, stop0_lab: np.ndarray, stop1_lab: np.ndarray, cos_a: float, sin_a: float, alpha_logit: float) -> c.Gradient:
    angle = angle_from_cos_sin(cos_a, sin_a) if kind is c.GradientKind.LINEAR else 0.0
    return _build_gradient_from_angle(kind, stop0_lab, stop1_lab, angle, alpha_logit)


def fit_linear_gradient_from_pixels(
    lab_img: np.ndarray,
    mask_bool: np.ndarray,
    hint_cos: float = 0.0,
    hint_sin: float = -1.0,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Fits ``Lab(x, y)`` via 2D OLS over ``mask_bool`` pixels to extract exact stops, angle, R^2, and delta."""
    ys, xs = np.nonzero(mask_bool)
    if xs.size < 12:
        med = np.median(lab_img[mask_bool], axis=0).astype(np.float32) if xs.size > 0 else np.zeros(3, dtype=np.float32)
        return med, med, angle_from_cos_sin(hint_cos, hint_sin), 0.0, 0.0

    y_vals = lab_img[ys, xs].astype(np.float64)
    med = np.median(y_vals, axis=0).astype(np.float32)
    x_mid = 0.5 * (float(xs.min()) + float(xs.max()))
    y_mid = 0.5 * (float(ys.min()) + float(ys.max()))
    scale = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()), 1.0)
    u = (xs.astype(np.float64) - x_mid) / scale
    v = (ys.astype(np.float64) - y_mid) / scale

    design = np.column_stack((u, v, np.ones_like(u)))
    coef, _, _, _ = np.linalg.lstsq(design, y_vals, rcond=None)
    pred = design @ coef
    ss_res = float(np.sum((y_vals - pred) ** 2))
    ss_tot = float(np.sum((y_vals - y_vals.mean(axis=0)) ** 2))
    r2 = max(0.0, 1.0 - ss_res / max(ss_tot, 1e-8)) if ss_tot > 1e-8 else 0.0

    grad_w = coef[:2, :]
    if float(np.linalg.norm(grad_w)) < 1e-7:
        return med, med, angle_from_cos_sin(hint_cos, hint_sin), 0.0, 0.0
    u_svd, _, _ = np.linalg.svd(grad_w, full_matrices=False)
    ux, uy = float(u_svd[0, 0]), float(u_svd[1, 0])

    # Align orientation with neural hint when reliable (image space dir matches (cos, -sin)).
    if math.hypot(hint_cos, hint_sin) > 0.1:
        if (ux * hint_cos - uy * hint_sin) < 0.0:
            ux, uy = -ux, -uy
    elif uy > 0.1 or (abs(uy) <= 0.1 and ux < 0.0):
        ux, uy = -ux, -uy

    proj = u * ux + v * uy
    q_low, q_high = np.percentile(proj, (16.0, 84.0))
    low_sel = proj <= q_low
    high_sel = proj >= q_high
    m0 = np.median(y_vals[low_sel], axis=0).astype(np.float32) if np.any(low_sel) else med
    m1 = np.median(y_vals[high_sel], axis=0).astype(np.float32) if np.any(high_sel) else med
    if r2 >= 0.45 and np.any(low_sel) and np.any(high_sel):
        t0 = float(np.mean(proj[low_sel]))
        t1 = float(np.mean(proj[high_sel]))
        dt = t1 - t0
        if abs(dt) > 1e-6:
            p0, p1 = float(proj.min()), float(proj.max())
            # Skia / CSS gradients interpolate linearly in sRGB, so extrapolate stops in sRGB space.
            rgb0 = oklab_to_srgb_u8(m0).astype(np.float64)
            rgb1 = oklab_to_srgb_u8(m1).astype(np.float64)
            end0_rgb = np.clip(np.round(rgb0 + (rgb1 - rgb0) * ((p0 - t0) / dt)), 0, 255).astype(np.uint8)
            end1_rgb = np.clip(np.round(rgb0 + (rgb1 - rgb0) * ((p1 - t0) / dt)), 0, 255).astype(np.uint8)
            stop0 = srgb_to_oklab(end0_rgb)
            stop1 = srgb_to_oklab(end1_rgb)
        else:
            stop0, stop1 = m0, m1
    else:
        stop0, stop1 = m0, m1
    stop0[0] = float(np.clip(stop0[0], 0.0, 1.0))
    stop1[0] = float(np.clip(stop1[0], 0.0, 1.0))
    angle_deg = round(math.degrees(math.atan2(-uy, ux)) % 360.0, 1)
    delta_lab = float(np.linalg.norm(stop1 - stop0))
    return stop0, stop1, angle_deg, r2, delta_lab


def fit_radial_gradient_from_pixels(
    lab_img: np.ndarray,
    mask_bool: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fits radial distance from mask centre to OKLab over ``mask_bool`` pixels."""
    ys, xs = np.nonzero(mask_bool)
    if xs.size < 12:
        med = np.median(lab_img[mask_bool], axis=0).astype(np.float32) if xs.size > 0 else np.zeros(3, dtype=np.float32)
        return med, med, 0.0, 0.0

    y_vals = lab_img[ys, xs].astype(np.float64)
    med = np.median(y_vals, axis=0).astype(np.float32)
    cx = 0.5 * (float(xs.min()) + float(xs.max()))
    cy = 0.5 * (float(ys.min()) + float(ys.max()))
    rad_scale = max(0.5 * max(float(xs.max() - xs.min()), float(ys.max() - ys.min())), 1.0)
    r = np.hypot(xs.astype(np.float64) - cx, ys.astype(np.float64) - cy) / rad_scale

    design = np.column_stack((r, np.ones_like(r)))
    coef, _, _, _ = np.linalg.lstsq(design, y_vals, rcond=None)
    pred = design @ coef
    ss_res = float(np.sum((y_vals - pred) ** 2))
    ss_tot = float(np.sum((y_vals - y_vals.mean(axis=0)) ** 2))
    r2 = max(0.0, 1.0 - ss_res / max(ss_tot, 1e-8)) if ss_tot > 1e-8 else 0.0

    q_in, q_out = np.percentile(r, (20.0, 80.0))
    in_sel = r <= q_in
    out_sel = r >= q_out
    center_lab = np.median(y_vals[in_sel], axis=0).astype(np.float32) if np.any(in_sel) else med
    edge_lab = np.median(y_vals[out_sel], axis=0).astype(np.float32) if np.any(out_sel) else med
    delta_lab = float(np.linalg.norm(edge_lab - center_lab))
    return center_lab, edge_lab, r2, delta_lab


def refine_reading_from_parts(
    crop_rgb: np.ndarray,
    part_probs: np.ndarray,
    fill_kind: int,
    fill_kind_probs: np.ndarray,
    fill_params: np.ndarray,
    stroke_count: int,
    s1_params: np.ndarray,
    s2_params: np.ndarray,
    unmix_oklab: Optional[np.ndarray] = None,
) -> tuple[
    int,
    Optional[tuple[int, int, int, int]],
    Optional[c.Gradient],
    Optional[tuple[int, int, int, int]],
    Optional[float],
    Optional[c.Gradient],
    Optional[tuple[int, int, int, int]],
    Optional[float],
    Optional[c.Gradient],
]:
    """Refines opaque fill and border colours/gradients directly from RGB pixels inside predicted part masks."""
    lab_img = srgb_to_oklab(crop_rgb[..., :3])

    # Baseline neural fill decode.
    fk = int(fill_kind)
    fp = fill_params
    color: Optional[tuple[int, int, int, int]]
    fill_grad: Optional[c.Gradient] = None
    if fk == FILL_HOLLOW:
        rgb0 = oklab_to_srgb_u8(fp[0:3])
        color = (int(rgb0[0]), int(rgb0[1]), int(rgb0[2]), 0)
    elif fk in (FILL_LINEAR, FILL_RADIAL):
        gkind = c.GradientKind.LINEAR if fk == FILL_LINEAR else c.GradientKind.RADIAL
        fill_grad = _build_gradient(gkind, fp[0:3], fp[3:6], float(fp[6]), float(fp[7]), float(fp[8]))
        color = fill_grad.stops[0].color
    else:
        color = _oklab_rgba(fp[0:3], float(fp[8]))

    fill_alpha = _sigmoid(float(fp[8]))
    if fill_alpha >= 0.85 and fk != FILL_HOLLOW:
        raw_fill = part_probs[..., PART_FILL] >= 0.55
        if int(raw_fill.sum()) >= 24:
            eroded = cv2.erode(raw_fill.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
            fill_mask = eroded if int(eroded.sum()) >= 24 else raw_fill
            a_logit = 10.0 if fill_alpha >= 0.93 else float(fp[8])

            stop0_l, stop1_l, ang_l, r2_l, delta_l = fit_linear_gradient_from_pixels(
                lab_img, fill_mask, float(fp[6]), float(fp[7])
            )
            c_rad, e_rad, r2_r, delta_r = fit_radial_gradient_from_pixels(lab_img, fill_mask)
            p_linear = float(fill_kind_probs[FILL_LINEAR]) if len(fill_kind_probs) > FILL_LINEAR else 0.0
            p_radial = float(fill_kind_probs[FILL_RADIAL]) if len(fill_kind_probs) > FILL_RADIAL else 0.0

            use_linear = (fk == FILL_LINEAR and delta_l >= 0.055) or (
                p_linear >= 0.28 and r2_l >= 0.55 and delta_l >= 0.10 and r2_l > r2_r + 0.08
            )
            use_radial = (not use_linear) and (
                (fk == FILL_RADIAL and delta_r >= 0.055)
                or (p_radial >= 0.28 and r2_r >= 0.55 and delta_r >= 0.10)
            )
            if use_linear:
                fk = FILL_LINEAR
                fill_grad = _build_gradient_from_angle(c.GradientKind.LINEAR, stop0_l, stop1_l, ang_l, a_logit)
                color = fill_grad.stops[0].color
            elif use_radial:
                fk = FILL_RADIAL
                fill_grad = _build_gradient_from_angle(c.GradientKind.RADIAL, c_rad, e_rad, 0.0, a_logit)
                color = fill_grad.stops[0].color
            else:
                fk = FILL_SOLID
                med_lab = np.median(lab_img[fill_mask], axis=0).astype(np.float32)
                fill_grad = None
                color = _oklab_rgba(med_lab, a_logit)

    def _refine_stroke(
        sp: np.ndarray, part_idx: int
    ) -> tuple[tuple[int, int, int, int], float, Optional[c.Gradient]]:
        w_em = max(0.02, min(0.6, float(sp[1])))
        is_grad = _sigmoid(float(sp[0])) >= GRADIENT_STROKE_THRESHOLD
        s_alpha = _sigmoid(float(sp[10]))
        if is_grad:
            s_grad = _build_gradient(c.GradientKind.LINEAR, sp[2:5], sp[5:8], float(sp[8]), float(sp[9]), float(sp[10]))
            s_col = s_grad.stops[0].color
        else:
            s_grad = None
            s_col = _oklab_rgba(sp[2:5], float(sp[10]))

        if s_alpha >= 0.85:
            raw_s = part_probs[..., part_idx] >= 0.45
            if int(raw_s.sum()) >= 16:
                thresh = float(np.percentile(part_probs[..., part_idx][raw_s], 40.0))
                s_mask = raw_s & (part_probs[..., part_idx] >= thresh)
                if int(s_mask.sum()) >= 12:
                    a_logit = 10.0 if s_alpha >= 0.93 else float(sp[10])
                    if is_grad:
                        st0, st1, s_ang, _, s_delta = fit_linear_gradient_from_pixels(
                            lab_img, s_mask, float(sp[8]), float(sp[9])
                        )
                        if s_delta >= 0.055:
                            s_grad = _build_gradient_from_angle(c.GradientKind.LINEAR, st0, st1, s_ang, a_logit)
                            s_col = s_grad.stops[0].color
                            return s_col, w_em, s_grad
                    med_s = np.median(lab_img[s_mask], axis=0).astype(np.float32)
                    return _oklab_rgba(med_s, a_logit), w_em, None
        return s_col, w_em, s_grad

    s_color = s_w_em = s_grad = None
    os_color = os_w_em = os_grad = None
    if int(stroke_count) >= 1:
        s_color, s_w_em, s_grad = _refine_stroke(s1_params, PART_STROKE1)
    if int(stroke_count) >= 2:
        os_color, os_w_em, os_grad = _refine_stroke(s2_params, PART_STROKE2)

    return fk, color, fill_grad, s_color, s_w_em, s_grad, os_color, os_w_em, os_grad


@dataclass
class _TileView:
    crop_idx: int
    arr4: np.ndarray
    tf: Any
    box: Optional[tuple[int, int, int, int]]
    weight: float


class StyleNetSettings(ProviderSettings):
    weights_dir: Optional[str] = Field(
        default=None,
        description="Optional local folder holding stylenet_config.json, model.safetensors, kernels.json and fonts.json.",
    )
    apply_layer_effects: bool = Field(
        default=True,
        description="Apply detected fill/stroke gradients, opacity, double borders, drop shadows, glows and rich-text spans.",
    )


@register
class StyleNetLetteringProvider(LetteringProvider):
    id: ClassVar[str] = "urakatsu-styler"
    name: ClassVar[str] = "Urakatsu Styler"
    description: ClassVar[str] = (
        "Reads CJK & Korean typeface styles plus gradients, opacity, double strokes, drop shadows, "
        "outer glows and multi-color rich text from [RGB + Glyph Mask]."
    )
    runtimes: ClassVar[tuple[str, ...]] = ("torch",)
    requires: ClassVar[dict[str, tuple[str, ...]]] = {"torch": ("safetensors",)}
    Settings: ClassVar[type[ProviderSettings]] = StyleNetSettings
    uses_glyph_masks: ClassVar[bool] = True
    single_crop_margin: ClassVar[Optional[float]] = 0.20
    catalog_queries: ClassVar[tuple[str, ...]] = ("urakatsu-styler", "stylenet")

    @classmethod
    def accepts(cls, facts) -> Optional[str]:
        if facts.runtime == "torch" and facts.has_file(CONFIG_FILE) and facts.has_file(WEIGHTS_FILE):
            return "torch"
        return None

    def __init__(self, settings=None, runtimes=None, runtime=None):
        super().__init__(settings, runtimes, runtime)
        self._model = None
        self._config: Optional[StyleNetConfig] = None
        self._device = None
        self._dtype = None
        self._kernels = None
        self._font_weights = None
        self._weighed = None

    @classmethod
    def weight_sources(cls, runtime: Optional[str] = None) -> tuple[WeightSource, ...]:
        return (
            HuggingFaceFile(DEFAULT_REPOSITORY, CONFIG_FILE),
            HuggingFaceFile(DEFAULT_REPOSITORY, WEIGHTS_FILE),
            HuggingFaceFile(DEFAULT_REPOSITORY, KERNELS_FILE),
            HuggingFaceFile(DEFAULT_REPOSITORY, FONTS_FILE),
        )

    def _resolve_bundle(self) -> tuple[Path, Path, Path, Path]:
        local_dir = getattr(self.settings, "weights_dir", None)
        if local_dir:
            root = Path(local_dir).expanduser()
            files = (root / CONFIG_FILE, root / WEIGHTS_FILE, root / KERNELS_FILE, root / FONTS_FILE)
            missing = [str(p.name) for p in files if not p.is_file()]
            if missing:
                raise ModelLoadError(f"{self.id}: missing files in {root}: {', '.join(missing)}")
            return files
        resolved = self.resolve_weights()
        return resolved[0], resolved[1], resolved[2], resolved[3]

    def _load(self) -> None:
        import torch
        from safetensors.torch import load_file

        cfg_path, weights_path, kernels_path, fonts_path = self._resolve_bundle()
        cfg = StyleNetConfig.from_file(cfg_path)
        kernels = json.loads(kernels_path.read_text(encoding="utf-8"))
        fonts = json.loads(fonts_path.read_text(encoding="utf-8"))
        if len(kernels) != cfg.num_fonts or len(fonts) != cfg.num_fonts:
            raise ModelLoadError(
                f"{self.id}: config names {cfg.num_fonts} fonts, kernels has {len(kernels)}, fonts has {len(fonts)}"
            )
        unknown = sorted(set(kernels) - set(STYLES))
        if unknown:
            raise ModelLoadError(f"{self.id}: unknown style kernels: {unknown}")

        if self.runtimes is not None:
            runtime = self.runtime_instance()
            device, dtype = runtime.torch_device, runtime.dtype()
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

        model = build_stylenet(torch, cfg)
        model.load_state_dict(load_file(str(weights_path), device="cpu"), strict=True)
        # Keep parameters & BatchNorm running stats in float32; CUDA Tensor Cores run via autocast.
        model = model.to(device=device, dtype=torch.float32).eval()
        for p in model.parameters():
            p.requires_grad_(False)

        table = torch.zeros(cfg.num_fonts, len(STYLES), dtype=torch.float32)
        table[torch.arange(cfg.num_fonts), torch.tensor([STYLES.index(k) for k in kernels])] = 1.0
        parsed_w = [
            f.get("weight") if isinstance(f.get("weight"), (int, float)) else weight_of(str(f.get("path", "")))
            for f in fonts
        ]
        weighed = torch.tensor([w is not None for w in parsed_w], dtype=torch.float32, device=device)
        f_weights = torch.tensor([float(w or 0.0) for w in parsed_w], dtype=torch.float32, device=device)

        self._model = model
        self._config = cfg
        self._device = device
        self._dtype = dtype
        self._kernels = table.to(device)
        self._font_weights = f_weights
        self._weighed = weighed
        log.info("loaded %s (%d fonts) on %s (%s)", self.id, cfg.num_fonts, device, dtype)

    def _unload(self) -> None:
        self._model = self._config = self._kernels = self._font_weights = self._weighed = None
        if self._device is not None and getattr(self._device, "type", "") == "cuda":
            from urakatsu.runtimes.torch_runtime import release_cache

            release_cache(self._device)

    def _read_fonts(self, crops: list[Image.Image]) -> list[FontReading]:
        return self._read_fonts_with_masks(crops, [None] * len(crops))

    def _read_fonts_with_masks(
        self,
        crops: list[Image.Image],
        masks: list[Optional[Image.Image]],
    ) -> list[FontReading]:
        import torch

        if self._model is None or self._config is None:
            raise ProcessingError(f"{self.id} is not loaded")
        if len(crops) != len(masks):
            raise ProcessingError(f"expected {len(crops)} glyph masks, got {len(masks)}")

        cfg = self._config
        apply_fx = bool(getattr(self.settings, "apply_layer_effects", True))
        is_v2 = cfg.schema_version >= 2
        if not crops:
            return []

        crop_rgbs: list[np.ndarray] = []
        views: list[_TileView] = []
        for idx, (crop, mask) in enumerate(zip(crops, masks)):
            if crop.width <= 0 or crop.height <= 0:
                raise ProcessingError("cannot read the style of an empty crop")
            rgb = np.asarray(crop.convert("RGB"), dtype=np.uint8)
            m_arr = np.asarray(mask.convert("L"), dtype=np.uint8) if mask is not None else None
            crop_rgbs.append(rgb)

            arr4_g, tf_g = letterbox_crop_and_mask(rgb, m_arr, size=cfg.image_size)
            views.append(_TileView(crop_idx=idx, arr4=arr4_g, tf=tf_g, box=None, weight=1.0))

            if is_v2:
                w, h = crop.width, crop.height
                aspect = w / max(h, 1)
                tile_boxes: list[tuple[int, int, int, int]] = []
                if aspect > 2.4:
                    tile_w = min(w, max(int(round(h * 2.2)), int(math.ceil(w * 0.56))))
                    if tile_w < w:
                        tile_boxes = [(0, 0, tile_w, h), (w - tile_w, 0, w, h)]
                elif (1.0 / max(aspect, 1e-4)) > 2.4:
                    tile_h = min(h, max(int(round(w * 2.2)), int(math.ceil(h * 0.56))))
                    if tile_h < h:
                        tile_boxes = [(0, 0, w, tile_h), (0, h - tile_h, w, h)]
                for tx0, ty0, tx1, ty1 in tile_boxes:
                    sub_rgb = rgb[ty0:ty1, tx0:tx1]
                    sub_m = m_arr[ty0:ty1, tx0:tx1] if m_arr is not None else None
                    arr4_t, tf_t = letterbox_crop_and_mask(sub_rgb, sub_m, size=cfg.image_size)
                    views.append(_TileView(crop_idx=idx, arr4=arr4_t, tf=tf_t, box=(tx0, ty0, tx1, ty1), weight=0.75))

        use_amp = self._device.type == "cuda" and self._dtype in (torch.float16, torch.bfloat16)
        view_outs: list[dict[str, np.ndarray]] = []
        for start in range(0, len(views), BATCH):
            chunk = views[start : start + BATCH]
            with torch.inference_mode(), torch.amp.autocast(
                device_type=self._device.type,
                dtype=self._dtype if use_amp else torch.float32,
                enabled=use_amp,
            ):
                x = torch.from_numpy(np.stack([v.arr4 for v in chunk], axis=0)).to(device=self._device, dtype=torch.float32)
                out = self._model(x)

                font_probs = out["font_logits"].float().softmax(dim=1)
                kernel_probs = out["kernel_logits"].float().softmax(dim=1)
                summed_kernels = font_probs @ self._kernels
                blended_kernels = (0.5 * kernel_probs + 0.5 * summed_kernels).cpu().numpy()

                weighed_share = (font_probs * self._weighed).sum(dim=1)
                named_weight = ((font_probs * self._font_weights).sum(dim=1) / weighed_share.clamp_min(1e-6)).cpu().numpy()
                weighed_np = weighed_share.cpu().numpy()
                reg_weight = (100.0 + 800.0 * out["weight_reg"].float()).cpu().numpy()

                fk_probs = out["fill_kind_logits"].float().softmax(dim=1).cpu().numpy()
                fill_params = out["fill_params"].float().cpu().numpy()
                multi_logits = out["multicolor_logit"].float().cpu().numpy()
                sc_probs = out["stroke_count_logits"].float().softmax(dim=1).cpu().numpy()
                s1_params = out["stroke1_params"].float().cpu().numpy()
                s2_params = out["stroke2_params"].float().cpu().numpy()
                sh_params = out["shadow_params"].float().cpu().numpy()
                gl_params = out["glow_params"].float().cpu().numpy()
                unmix_maps = out["unmix_oklab"].float().cpu().numpy()
                part_probs = out["part_logits"].float().softmax(dim=1).cpu().numpy() if "part_logits" in out else None

            for j in range(len(chunk)):
                w_item = float(0.5 * named_weight[j] + 0.5 * reg_weight[j]) if weighed_np[j] >= 0.25 else float(reg_weight[j])
                item_dict: dict[str, np.ndarray] = {
                    "kernels": blended_kernels[j],
                    "weight": np.array([w_item], dtype=np.float32),
                    "fk_probs": fk_probs[j],
                    "fill_params": fill_params[j],
                    "multi_logit": np.array([multi_logits[j]], dtype=np.float32),
                    "sc_probs": sc_probs[j],
                    "s1_params": s1_params[j],
                    "s2_params": s2_params[j],
                    "sh_params": sh_params[j],
                    "gl_params": gl_params[j],
                    "unmix": unmix_maps[j],
                }
                if part_probs is not None:
                    item_dict["part_probs"] = part_probs[j]
                view_outs.append(item_dict)

        grouped: list[list[tuple[_TileView, dict[str, np.ndarray]]]] = [[] for _ in range(len(crops))]
        for vw, vout in zip(views, view_outs):
            grouped[vw.crop_idx].append((vw, vout))

        readings: list[FontReading] = []
        scalar_keys = (
            "kernels",
            "weight",
            "fk_probs",
            "fill_params",
            "multi_logit",
            "sc_probs",
            "s1_params",
            "s2_params",
            "sh_params",
            "gl_params",
        )
        for idx, rgb in enumerate(crop_rgbs):
            items = grouped[idx]
            w_tot = sum(vw.weight for vw, _ in items)
            agg = {
                key: sum(vout[key] * vw.weight for vw, vout in items) / max(w_tot, 1e-6)
                for key in scalar_keys
            }

            blended_k = agg["kernels"]
            k_dict = {STYLES[j]: float(blended_k[j]) for j in range(min(len(STYLES), len(blended_k)))}
            w_val = float(agg["weight"][0])
            if not apply_fx:
                readings.append(FontReading(kernels=k_dict, weight=w_val))
                continue

            fk_probs_c = agg["fk_probs"]
            fk = int(np.argmax(fk_probs_c))
            fp = agg["fill_params"]
            sc = int(np.argmax(agg["sc_probs"]))
            sp1 = agg["s1_params"]
            sp2 = agg["s2_params"]
            sh = agg["sh_params"]
            gl = agg["gl_params"]
            is_multi = _sigmoid(float(agg["multi_logit"][0])) >= MULTICOLOR_THRESHOLD

            h_crop, w_crop = rgb.shape[:2]
            stride = 4 if is_v2 else 8

            # Stitch unmixed OKLab map & S/4 part probabilities across global + zoomed views.
            unmix_sum = np.zeros((h_crop, w_crop, 3), dtype=np.float32)
            unmix_w = np.zeros((h_crop, w_crop, 1), dtype=np.float32)
            has_parts = is_v2 and all("part_probs" in vout for _, vout in items)
            part_sum = np.zeros((h_crop, w_crop, cfg.num_parts), dtype=np.float32) if has_parts else None
            part_w = np.zeros((h_crop, w_crop, 1), dtype=np.float32) if has_parts else None

            for vw, vout in items:
                sw = 0.6 if (vw.box is None and len(items) > 1) else (1.4 if vw.box is not None else 1.0)
                u_tile = unletterbox_map(vout["unmix"], vw.tf, stride=stride)
                if vw.box is None:
                    unmix_sum += u_tile * sw
                    unmix_w += sw
                else:
                    tx0, ty0, tx1, ty1 = vw.box
                    unmix_sum[ty0:ty1, tx0:tx1] += u_tile * sw
                    unmix_w[ty0:ty1, tx0:tx1] += sw

                if part_sum is not None and part_w is not None:
                    p_tile = unletterbox_map(vout["part_probs"], vw.tf, stride=4)
                    if vw.box is None:
                        part_sum += p_tile * sw
                        part_w += sw
                    else:
                        tx0, ty0, tx1, ty1 = vw.box
                        part_sum[ty0:ty1, tx0:tx1] += p_tile * sw
                        part_w[ty0:ty1, tx0:tx1] += sw

            stitched_unmix = unmix_sum / np.maximum(unmix_w, 1e-6)
            unmixed = stitched_unmix if is_multi else None

            if part_sum is not None and part_w is not None:
                stitched_parts = part_sum / np.maximum(part_w, 1e-6)
                fk, color, fill_grad, s_color, s_w_em, s_grad, os_color, os_w_em, os_grad = refine_reading_from_parts(
                    crop_rgb=rgb,
                    part_probs=stitched_parts,
                    fill_kind=fk,
                    fill_kind_probs=fk_probs_c,
                    fill_params=fp,
                    stroke_count=sc,
                    s1_params=sp1,
                    s2_params=sp2,
                    unmix_oklab=stitched_unmix,
                )
            else:
                color = None
                fill_grad = None
                if fk == FILL_HOLLOW:
                    rgb0 = oklab_to_srgb_u8(fp[0:3])
                    color = (int(rgb0[0]), int(rgb0[1]), int(rgb0[2]), 0)
                elif fk in (FILL_LINEAR, FILL_RADIAL):
                    gkind = c.GradientKind.LINEAR if fk == FILL_LINEAR else c.GradientKind.RADIAL
                    fill_grad = _build_gradient(gkind, fp[0:3], fp[3:6], float(fp[6]), float(fp[7]), float(fp[8]))
                    color = fill_grad.stops[0].color
                else:
                    color = _oklab_rgba(fp[0:3], float(fp[8]))

                s_color = s_w_em = s_grad = None
                os_color = os_w_em = os_grad = None
                if sc >= 1:
                    s_w_em = max(0.02, min(0.6, float(sp1[1])))
                    if _sigmoid(float(sp1[0])) >= GRADIENT_STROKE_THRESHOLD:
                        s_grad = _build_gradient(c.GradientKind.LINEAR, sp1[2:5], sp1[5:8], float(sp1[8]), float(sp1[9]), float(sp1[10]))
                        s_color = s_grad.stops[0].color
                    else:
                        s_color = _oklab_rgba(sp1[2:5], float(sp1[10]))
                if sc >= 2:
                    os_w_em = max(0.02, min(0.6, float(sp2[1])))
                    if _sigmoid(float(sp2[0])) >= GRADIENT_STROKE_THRESHOLD:
                        os_grad = _build_gradient(c.GradientKind.LINEAR, sp2[2:5], sp2[5:8], float(sp2[8]), float(sp2[9]), float(sp2[10]))
                        os_color = os_grad.stops[0].color
                    else:
                        os_color = _oklab_rgba(sp2[2:5], float(sp2[10]))

            shadow_em = None
            if _sigmoid(float(sh[0])) >= SHADOW_THRESHOLD:
                sh_rgba = _oklab_rgba(sh[4:7], float(sh[7]))
                if sh_rgba[3] >= 16:
                    shadow_em = (
                        max(-1.0, min(1.0, float(sh[1]))),
                        max(-1.0, min(1.0, float(sh[2]))),
                        max(0.0, min(1.5, float(sh[3]))),
                        sh_rgba,
                    )

            glow_em = None
            if _sigmoid(float(gl[0])) >= GLOW_THRESHOLD:
                gl_rgba = _oklab_rgba(gl[2:5], float(gl[5]))
                rad_em = max(0.02, min(1.5, float(gl[1])))
                if gl_rgba[3] >= 16:
                    glow_em = (rad_em, gl_rgba)

            readings.append(
                FontReading(
                    kernels=k_dict,
                    weight=w_val,
                    color=color,
                    fill_gradient=fill_grad,
                    stroke_color=s_color,
                    stroke_width_em=s_w_em,
                    stroke_gradient=s_grad,
                    outer_stroke_color=os_color,
                    outer_stroke_width_em=os_w_em,
                    outer_stroke_gradient=os_grad,
                    drop_shadow_em=shadow_em,
                    outer_glow_em=glow_em,
                    is_multicolor=is_multi,
                    unmixed_oklab=unmixed,
                )
            )
        return readings
