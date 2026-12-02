"""4-channel StyleNet network (``[R, G, B, Glyph_Mask]``) for stylized font & layer-effect detection.

Designed so a single ``model.safetensors`` + ``stylenet_config.json`` + ``kernels.json`` +
``fonts.json`` bundle runs identically in:
- Urakatsu (Python PyTorch / ONNX runtime)
- Koharu (Rust ``koharu-ml`` LibTorch ``nn::Conv2D``, ``nn::BatchNorm``, ``nn::Linear``)

Architecture:
- Input: aspect-preserved letterboxed ``[B, 4, S, S]`` float tensor in ``[0, 1]`` (RGB + glyph mask).
- Backbone: 4-stage ConvNeXt-style pure convolutional trunk (depthwise 7x7 conv + BatchNorm2d +
  pointwise 1x1 MLP with GELU) producing ``F2`` at ``S/8`` and ``F4`` at ``S/32``.
- Neck: fuses ``F2`` and upsampled ``F4`` into ``F_mid`` at ``S/8``.
- v2 adds a high-res ``S/4`` 6-part segmentation head (`bg`, `fill`, `stroke1`, `stroke2`, `shadow`,
  `glow`) and differentiable spatial-moment quadrant/radial pooling over those learned maps + RGB.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

FILL_SOLID = 0
FILL_LINEAR = 1
FILL_RADIAL = 2
FILL_HOLLOW = 3

PART_BG = 0
PART_FILL = 1
PART_STROKE1 = 2
PART_STROKE2 = 3
PART_SHADOW = 4
PART_GLOW = 5


@dataclass
class StyleNetConfig:
    schema_version: int = 2
    image_size: int = 384
    in_channels: int = 4
    num_fonts: int = 512
    num_kernels: int = 19
    num_parts: int = 6
    dims: tuple[int, int, int, int] = (96, 192, 384, 768)
    depths: tuple[int, int, int, int] = (3, 3, 9, 3)
    neck_dim: int = 256
    crop_margin: float = 0.20

    @classmethod
    def from_file(cls, path: Path | str) -> "StyleNetConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        raw["dims"] = tuple(int(v) for v in raw.get("dims", (96, 192, 384, 768)))
        raw["depths"] = tuple(int(v) for v in raw.get("depths", (3, 3, 9, 3)))
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})

    def save(self, path: Path | str) -> None:
        data = asdict(self)
        data["dims"] = list(self.dims)
        data["depths"] = list(self.depths)
        Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


@dataclass
class LetterboxTransform:
    scale: float
    pad_x: int
    pad_y: int
    resized_w: int
    resized_h: int
    orig_w: int
    orig_h: int


def letterbox_crop_and_mask(
    crop_rgb: np.ndarray,
    glyph_mask: Optional[np.ndarray],
    size: int = 384,
) -> tuple[np.ndarray, LetterboxTransform]:
    """Aspect-preserving resize of ``crop_rgb`` (HxWx3 uint8) + ``glyph_mask`` (HxW uint8) into a
    ``(4, size, size)`` float32 array in ``[0, 1]``."""
    h, w = crop_rgb.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("cannot preprocess an empty crop")

    if glyph_mask is None or glyph_mask.shape[:2] != (h, w) or not np.any(glyph_mask):
        # Fallback Otsu mask if a caller passed no mask.
        gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
        if int(gray.max()) - int(gray.min()) >= 12:
            _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            if (b > 0).mean() > 0.5:
                b = 255 - b
            mask_u8 = b
        else:
            mask_u8 = np.full((h, w), 255, dtype=np.uint8)
    else:
        mask_u8 = np.asarray(glyph_mask, dtype=np.uint8)

    scale = min(size / w, size / h)
    nw = max(1, min(size, int(round(w * scale))))
    nh = max(1, min(size, int(round(h * scale))))
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized_rgb = cv2.resize(crop_rgb, (nw, nh), interpolation=interp)
    resized_mask = cv2.resize(mask_u8, (nw, nh), interpolation=cv2.INTER_LINEAR)

    # Pad RGB with border median so letterbox bars do not introduce hard black/white edges.
    border_pixels = np.concatenate([crop_rgb[0, :], crop_rgb[-1, :], crop_rgb[:, 0], crop_rgb[:, -1]], axis=0)
    pad_rgb = np.median(border_pixels, axis=0).astype(np.uint8)

    canvas_rgb = np.broadcast_to(pad_rgb, (size, size, 3)).copy()
    canvas_rgb[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized_rgb
    canvas_mask = np.zeros((size, size), dtype=np.uint8)
    canvas_mask[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized_mask

    out = np.empty((4, size, size), dtype=np.float32)
    out[0] = canvas_rgb[:, :, 0] * (1.0 / 255.0)
    out[1] = canvas_rgb[:, :, 1] * (1.0 / 255.0)
    out[2] = canvas_rgb[:, :, 2] * (1.0 / 255.0)
    out[3] = canvas_mask * (1.0 / 255.0)
    return out, LetterboxTransform(scale=scale, pad_x=pad_x, pad_y=pad_y, resized_w=nw, resized_h=nh, orig_w=w, orig_h=h)


def unletterbox_map(feature_map: np.ndarray, tf: LetterboxTransform, stride: int = 8) -> np.ndarray:
    """Maps a ``[C, S/stride, S/stride]`` map back to ``[orig_h, orig_w, C]`` float32."""
    # Upsample to S x S, slice out [pad_y:pad_y+nh, pad_x:pad_x+nw], then resize to (orig_w, orig_h).
    hwc = np.transpose(feature_map, (1, 2, 0)).astype(np.float32)
    full_size = hwc.shape[0] * stride
    full = cv2.resize(hwc, (full_size, full_size), interpolation=cv2.INTER_LINEAR)
    sub = full[tf.pad_y : tf.pad_y + tf.resized_h, tf.pad_x : tf.pad_x + tf.resized_w]
    if sub.size == 0:
        return np.zeros((tf.orig_h, tf.orig_w, hwc.shape[2]), dtype=np.float32)
    return cv2.resize(sub, (tf.orig_w, tf.orig_h), interpolation=cv2.INTER_LINEAR)


def build_stylenet(torch_module: Any, config: StyleNetConfig):
    """Builds the ``StyleNet`` ``nn.Module`` lazily against ``torch_module``."""
    nn = torch_module.nn
    F = torch_module.nn.functional

    class ConvNeXtBlock(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
            self.norm = nn.BatchNorm2d(dim)
            self.pwconv1 = nn.Conv2d(dim, dim * 4, kernel_size=1)
            self.act = nn.GELU()
            self.pwconv2 = nn.Conv2d(dim * 4, dim, kernel_size=1)

        def forward(self, x):
            residual = x
            x = self.dwconv(x)
            x = self.norm(x)
            x = self.pwconv1(x)
            x = self.act(x)
            x = self.pwconv2(x)
            return residual + x

    class StyleNet(nn.Module):
        def __init__(self, cfg: StyleNetConfig) -> None:
            super().__init__()
            self.cfg = cfg
            d0, d1, d2, d3 = cfg.dims
            k0, k1, k2, k3 = cfg.depths
            mid = cfg.neck_dim

            self.stem = nn.Sequential(
                nn.Conv2d(cfg.in_channels, d0, kernel_size=4, stride=4),
                nn.BatchNorm2d(d0),
            )
            self.down1 = nn.Sequential(
                nn.BatchNorm2d(d0),
                nn.Conv2d(d0, d1, kernel_size=2, stride=2),
            )
            self.down2 = nn.Sequential(
                nn.BatchNorm2d(d1),
                nn.Conv2d(d1, d2, kernel_size=2, stride=2),
            )
            self.down3 = nn.Sequential(
                nn.BatchNorm2d(d2),
                nn.Conv2d(d2, d3, kernel_size=2, stride=2),
            )

            self.stage0 = nn.Sequential(*[ConvNeXtBlock(d0) for _ in range(k0)])
            self.stage1 = nn.Sequential(*[ConvNeXtBlock(d1) for _ in range(k1)])
            self.stage2 = nn.Sequential(*[ConvNeXtBlock(d2) for _ in range(k2)])
            self.stage3 = nn.Sequential(*[ConvNeXtBlock(d3) for _ in range(k3)])

            # Fuse S/8 (d1) + upsampled S/32 (d3) -> neck_dim at S/8.
            self.lat1 = nn.Conv2d(d1, mid, kernel_size=1)
            self.lat3 = nn.Conv2d(d3, mid, kernel_size=1)
            self.neck = nn.Sequential(
                nn.Conv2d(mid, mid, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.GELU(),
            )
            self.deep_norm = nn.BatchNorm1d(d3)

            # Heads reading zone-pooled features.
            typo_in = d3 + mid * 2  # deep + fill + ring
            self.head_font = nn.Linear(typo_in, cfg.num_fonts)
            self.head_kernel = nn.Linear(typo_in, cfg.num_kernels)
            self.head_weight = nn.Linear(typo_in, 1)

            fill_in = mid * 2 + d3  # fill + bg + deep
            self.head_fill_kind = nn.Linear(fill_in, 4)
            self.head_fill_params = nn.Linear(fill_in, 9)
            self.head_multicolor = nn.Linear(fill_in, 1)

            stroke_in = mid * 3 + d3  # ring + halo + bg + deep
            self.head_stroke_count = nn.Linear(stroke_in, 3)
            self.head_stroke1 = nn.Linear(stroke_in, 11)
            self.head_stroke2 = nn.Linear(stroke_in, 11)

            halo_in = mid * 2 + d3  # halo + bg + deep
            self.head_shadow = nn.Linear(halo_in, 8)
            self.head_glow = nn.Linear(halo_in, 6)

            # Spatial unmixed fill OKLab map at S/8.
            self.unmix_head = nn.Sequential(
                nn.Conv2d(mid + 1, mid // 2, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(mid // 2, 3, kernel_size=1),
            )

        @staticmethod
        def _masked_pool(feat, zone):
            denom = zone.sum(dim=(2, 3)).clamp_min(1.0)
            return (feat * zone).sum(dim=(2, 3)) / denom

        def forward(self, x):
            mask = x[:, 3:4]
            s0 = self.stage0(self.stem(x))
            s1 = self.stage1(self.down1(s0))  # S/8
            s2 = self.stage2(self.down2(s1))  # S/16
            s3 = self.stage3(self.down3(s2))  # S/32

            deep = s3.mean(dim=(2, 3))
            if deep.shape[0] > 1 or not self.training:
                deep = self.deep_norm(deep)

            up3 = F.interpolate(self.lat3(s3), size=s1.shape[-2:], mode="bilinear", align_corners=False)
            f_mid = self.neck(self.lat1(s1) + up3)

            m8 = F.avg_pool2d(mask, kernel_size=8, stride=8).clamp(0.0, 1.0)
            d3_m = F.max_pool2d(m8, kernel_size=3, stride=1, padding=1)
            d9_m = F.max_pool2d(m8, kernel_size=9, stride=1, padding=4)

            z_fill = m8
            z_ring = (d3_m - m8).clamp(0.0, 1.0)
            z_halo = (d9_m - d3_m).clamp(0.0, 1.0)
            z_bg = (1.0 - d9_m).clamp(0.0, 1.0)

            p_fill = self._masked_pool(f_mid, z_fill)
            p_ring = self._masked_pool(f_mid, z_ring)
            p_halo = self._masked_pool(f_mid, z_halo)
            p_bg = self._masked_pool(f_mid, z_bg)

            typo_feat = torch_module.cat([deep, p_fill, p_ring], dim=1)
            fill_feat = torch_module.cat([p_fill, p_bg, deep], dim=1)
            stroke_feat = torch_module.cat([p_ring, p_halo, p_bg, deep], dim=1)
            halo_feat = torch_module.cat([p_halo, p_bg, deep], dim=1)

            unmix = self.unmix_head(torch_module.cat([f_mid, m8], dim=1))

            return {
                "font_logits": self.head_font(typo_feat),
                "kernel_logits": self.head_kernel(typo_feat),
                "weight_reg": self.head_weight(typo_feat).squeeze(-1).sigmoid(),
                "fill_kind_logits": self.head_fill_kind(fill_feat),
                "fill_params": self.head_fill_params(fill_feat),
                "multicolor_logit": self.head_multicolor(fill_feat).squeeze(-1),
                "stroke_count_logits": self.head_stroke_count(stroke_feat),
                "stroke1_params": self.head_stroke1(stroke_feat),
                "stroke2_params": self.head_stroke2(stroke_feat),
                "shadow_params": self.head_shadow(halo_feat),
                "glow_params": self.head_glow(halo_feat),
                "unmix_oklab": unmix,
            }

    class StyleNetV2(nn.Module):
        """StyleNet v2: adds high-res ``S/4`` 6-part segmentation & spatial-moment gradient pooling."""

        def __init__(self, cfg: StyleNetConfig) -> None:
            super().__init__()
            self.cfg = cfg
            d0, d1, d2, d3 = cfg.dims
            k0, k1, k2, k3 = cfg.depths
            mid = cfg.neck_dim
            s4_dim = max(32, mid // 2)
            c_col = s4_dim + 3

            # Backbone (identical parameter names/shapes to v1 for seamless warm-start).
            self.stem = nn.Sequential(
                nn.Conv2d(cfg.in_channels, d0, kernel_size=4, stride=4),
                nn.BatchNorm2d(d0),
            )
            self.down1 = nn.Sequential(
                nn.BatchNorm2d(d0),
                nn.Conv2d(d0, d1, kernel_size=2, stride=2),
            )
            self.down2 = nn.Sequential(
                nn.BatchNorm2d(d1),
                nn.Conv2d(d1, d2, kernel_size=2, stride=2),
            )
            self.down3 = nn.Sequential(
                nn.BatchNorm2d(d2),
                nn.Conv2d(d2, d3, kernel_size=2, stride=2),
            )

            self.stage0 = nn.Sequential(*[ConvNeXtBlock(d0) for _ in range(k0)])
            self.stage1 = nn.Sequential(*[ConvNeXtBlock(d1) for _ in range(k1)])
            self.stage2 = nn.Sequential(*[ConvNeXtBlock(d2) for _ in range(k2)])
            self.stage3 = nn.Sequential(*[ConvNeXtBlock(d3) for _ in range(k3)])

            self.lat1 = nn.Conv2d(d1, mid, kernel_size=1)
            self.lat3 = nn.Conv2d(d3, mid, kernel_size=1)
            self.neck = nn.Sequential(
                nn.Conv2d(mid, mid, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.GELU(),
            )
            self.deep_norm = nn.BatchNorm1d(d3)

            # Typography heads (same in-dim d3 + mid * 2 as v1 for direct font/kernel warm-start).
            typo_in = d3 + mid * 2
            self.head_font = nn.Linear(typo_in, cfg.num_fonts)
            self.head_kernel = nn.Linear(typo_in, cfg.num_kernels)
            self.head_weight = nn.Linear(typo_in, 1)

            # High-res S/4 layer-part decoder.
            self.lat0 = nn.Conv2d(d0, s4_dim, kernel_size=1)
            self.lat_mid_to_s4 = nn.Conv2d(mid, s4_dim, kernel_size=1)
            self.dec_s4 = nn.Sequential(
                nn.Conv2d(s4_dim, s4_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(s4_dim),
                nn.GELU(),
            )
            self.part_head = nn.Conv2d(s4_dim, cfg.num_parts, kernel_size=1)

            def _mlp(in_dim: int, out_dim: int) -> nn.Sequential:
                return nn.Sequential(
                    nn.Linear(in_dim, mid),
                    nn.GELU(),
                    nn.Linear(mid, out_dim),
                )

            n_fx = cfg.num_parts - 1  # 5 foreground/border/fx part ratios
            fill_in = c_col * 5 + n_fx + d3
            self.head_fill_kind_v2 = _mlp(fill_in, 4)
            self.head_fill_params_v2 = _mlp(fill_in, 9)
            self.head_multicolor_v2 = _mlp(fill_in, 1)

            stroke_in = c_col * 5 + n_fx + d3
            self.head_stroke_count_v2 = _mlp(stroke_in, 3)
            self.head_stroke1_v2 = _mlp(stroke_in, 11)
            self.head_stroke2_v2 = _mlp(stroke_in, 11)

            halo_in = c_col * 3 + n_fx + d3
            self.head_shadow_v2 = _mlp(halo_in, 8)
            self.head_glow_v2 = _mlp(halo_in, 6)

            self.unmix_head_v2 = nn.Sequential(
                nn.Conv2d(c_col + 1, s4_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(s4_dim, 3, kernel_size=1),
            )

        @staticmethod
        def _masked_pool(feat, weight):
            denom = weight.sum(dim=(2, 3)).clamp_min(1e-4)
            return (feat * weight).sum(dim=(2, 3)) / denom

        @classmethod
        def _spatial_pool_diffs(cls, f_col, p_weight):
            _, _, h4, w4 = f_col.shape
            gx = torch_module.linspace(-1.0, 1.0, w4, device=f_col.device, dtype=f_col.dtype).view(1, 1, 1, w4)
            gy = torch_module.linspace(-1.0, 1.0, h4, device=f_col.device, dtype=f_col.dtype).view(1, 1, h4, 1)

            w_sum = p_weight.sum(dim=(2, 3), keepdim=True).clamp_min(1e-4)
            cx = (p_weight * gx).sum(dim=(2, 3), keepdim=True) / w_sum
            cy = (p_weight * gy).sum(dim=(2, 3), keepdim=True) / w_sum
            vx = (p_weight * (gx - cx) ** 2).sum(dim=(2, 3), keepdim=True) / w_sum
            vy = (p_weight * (gy - cy) ** 2).sum(dim=(2, 3), keepdim=True) / w_sum
            sx = vx.sqrt().clamp_min(0.08)
            sy = vy.sqrt().clamp_min(0.08)

            nx = ((gx - cx) / sx).clamp(-3.0, 3.0)
            ny = ((gy - cy) / sy).clamp(-3.0, 3.0)

            w_top = p_weight * torch_module.sigmoid(-2.5 * ny)
            w_bot = p_weight * torch_module.sigmoid(2.5 * ny)
            w_left = p_weight * torch_module.sigmoid(-2.5 * nx)
            w_right = p_weight * torch_module.sigmoid(2.5 * nx)
            radial_core = torch_module.exp(-0.8 * (nx**2 + ny**2))
            w_center = p_weight * radial_core
            w_edge = p_weight * (1.0 - radial_core)

            q_mean = cls._masked_pool(f_col, p_weight)
            q_dy = cls._masked_pool(f_col, w_top) - cls._masked_pool(f_col, w_bot)
            q_dx = cls._masked_pool(f_col, w_left) - cls._masked_pool(f_col, w_right)
            q_rad = cls._masked_pool(f_col, w_center) - cls._masked_pool(f_col, w_edge)
            return q_mean, q_dy, q_dx, q_rad

        def forward(self, x):
            s0 = self.stage0(self.stem(x))     # S/4
            s1 = self.stage1(self.down1(s0))   # S/8
            s2 = self.stage2(self.down2(s1))   # S/16
            s3 = self.stage3(self.down3(s2))   # S/32

            deep = s3.mean(dim=(2, 3))
            if deep.shape[0] > 1 or not self.training:
                deep = self.deep_norm(deep)

            up3 = F.interpolate(self.lat3(s3), size=s1.shape[-2:], mode="bilinear", align_corners=False)
            f_mid = self.neck(self.lat1(s1) + up3)

            up_mid = F.interpolate(self.lat_mid_to_s4(f_mid), size=s0.shape[-2:], mode="bilinear", align_corners=False)
            f_s4 = self.dec_s4(self.lat0(s0) + up_mid)
            part_logits = self.part_head(f_s4)
            parts = part_logits.softmax(dim=1)

            p_bg = parts[:, PART_BG : PART_BG + 1]
            p_fill = parts[:, PART_FILL : PART_FILL + 1]
            p_s1 = parts[:, PART_STROKE1 : PART_STROKE1 + 1]
            p_s2 = parts[:, PART_STROKE2 : PART_STROKE2 + 1]
            p_sh = parts[:, PART_SHADOW : PART_SHADOW + 1]
            p_gl = parts[:, PART_GLOW : PART_GLOW + 1]

            x_s4 = F.avg_pool2d(x[:, :3], kernel_size=4, stride=4)
            f_col = torch_module.cat([f_s4, x_s4], dim=1)
            part_ratios = parts[:, 1:].mean(dim=(2, 3))

            m_fill8 = F.avg_pool2d((p_fill + 0.25 * p_s1).clamp(0.0, 1.0), kernel_size=2, stride=2)
            m_ring8 = F.avg_pool2d((p_s1 + p_s2).clamp(0.0, 1.0), kernel_size=2, stride=2)
            typo_feat = torch_module.cat(
                [deep, self._masked_pool(f_mid, m_fill8), self._masked_pool(f_mid, m_ring8)],
                dim=1,
            )

            q_fill, q_fill_dy, q_fill_dx, q_fill_rad = self._spatial_pool_diffs(f_col, p_fill)
            q_s1, q_s1_dy, q_s1_dx, _ = self._spatial_pool_diffs(f_col, p_s1)
            q_s2 = self._masked_pool(f_col, p_s2)
            q_sh = self._masked_pool(f_col, p_sh)
            q_gl = self._masked_pool(f_col, p_gl)
            q_bg = self._masked_pool(f_col, p_bg)

            fill_feat_v2 = torch_module.cat([q_fill, q_fill_dy, q_fill_dx, q_fill_rad, q_bg, part_ratios, deep], dim=1)
            stroke_feat_v2 = torch_module.cat([q_s1, q_s1_dy, q_s1_dx, q_s2, q_bg, part_ratios, deep], dim=1)
            halo_feat_v2 = torch_module.cat([q_sh, q_gl, q_bg, part_ratios, deep], dim=1)

            unmix = self.unmix_head_v2(torch_module.cat([f_col, p_fill], dim=1))

            return {
                "font_logits": self.head_font(typo_feat),
                "kernel_logits": self.head_kernel(typo_feat),
                "weight_reg": self.head_weight(typo_feat).squeeze(-1).sigmoid(),
                "fill_kind_logits": self.head_fill_kind_v2(fill_feat_v2),
                "fill_params": self.head_fill_params_v2(fill_feat_v2),
                "multicolor_logit": self.head_multicolor_v2(fill_feat_v2).squeeze(-1),
                "stroke_count_logits": self.head_stroke_count_v2(stroke_feat_v2),
                "stroke1_params": self.head_stroke1_v2(stroke_feat_v2),
                "stroke2_params": self.head_stroke2_v2(stroke_feat_v2),
                "shadow_params": self.head_shadow_v2(halo_feat_v2),
                "glow_params": self.head_glow_v2(halo_feat_v2),
                "unmix_oklab": unmix,
                "part_logits": part_logits,
            }

    return StyleNetV2(config) if config.schema_version >= 2 else StyleNet(config)


def angle_from_cos_sin(cos_val: float, sin_val: float) -> float:
    """Converts ``(cos θ, sin θ)`` to Photoshop's ``[0, 360)`` counter-clockwise angle in degrees."""
    deg = math.degrees(math.atan2(float(sin_val), float(cos_val))) % 360.0
    return round(deg, 1)
