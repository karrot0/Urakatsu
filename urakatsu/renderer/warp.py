"""Warped and freely transformed text: the editor's warp text and free transform / perspective.

Both bend a text layer inside its own layout box (local axes, origin at the box's top-left, y down,
``width`` by ``height``), before the layer's affine placement puts the box on the page:

- the warp (Photoshop's warp text) moves each point of the laid-out text. ``arc`` wraps the lines
  round a circle so the letters fan out (the sound-effect arch); ``arch``, ``bulge``, ``flag`` and
  ``rise`` move points up and down only, so the letters stay upright;
- the free transform moves the box's four corners (as fractions of its size) and everything inside
  follows the projective map between the two quadrilaterals, which is a perspective when the moved
  corners are not a parallelogram.

Neither is affine, so the glyph outlines are flattened into short lines and each point is mapped
(``Distortion.path``); the raster and the SVG drawing both draw those mapped outlines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import skia

Point = tuple[float, float]
Homography = tuple[float, float, float, float, float, float, float, float]

# Largest step between mapped points along an outline, in layout pixels: a warp bends straight
# glyph edges, so even lines are split; at this size the curve reads as smooth at any zoom.
STEP = 2.0
UNIT_SQUARE: tuple[Point, Point, Point, Point] = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


def square_to_quad(corners: Sequence[Point]) -> Optional[Homography]:
    """The projective map taking the unit square's corners (0,0) (1,0) (1,1) (0,1) to ``corners``
    (Heckbert's square-to-quadrilateral), as ``(a, b, c, d, e, f, g, h)`` with
    ``x = (a u + b v + c) / (g u + h v + 1)`` and ``y = (d u + e v + f) / (g u + h v + 1)``.
    ``None`` when the corners are degenerate (three on a line)."""
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = corners
    dx3 = x0 - x1 + x2 - x3
    dy3 = y0 - y1 + y2 - y3
    if abs(dx3) < 1e-12 and abs(dy3) < 1e-12:
        return (x1 - x0, x3 - x0, x0, y1 - y0, y3 - y0, y0, 0.0, 0.0)
    dx1, dx2 = x1 - x2, x3 - x2
    dy1, dy2 = y1 - y2, y3 - y2
    denominator = dx1 * dy2 - dx2 * dy1
    if abs(denominator) < 1e-12:
        return None
    g = (dx3 * dy2 - dx2 * dy3) / denominator
    h = (dx1 * dy3 - dx3 * dy1) / denominator
    return (x1 - x0 + g * x1, x3 - x0 + h * x3, x0, y1 - y0 + g * y1, y3 - y0 + h * y3, y0, g, h)


def _convex(corners: Sequence[Point]) -> bool:
    """Whether the quadrilateral is convex and not folded (every turn the same way)."""
    signs = []
    for index in range(4):
        (ax, ay), (bx, by), (cx, cy) = corners[index], corners[(index + 1) % 4], corners[(index + 2) % 4]
        cross = (bx - ax) * (cy - by) - (by - ay) * (cx - bx)
        if abs(cross) < 1e-12:
            return False
        signs.append(cross > 0)
    return all(signs) or not any(signs)


@dataclass(frozen=True)
class Distortion:
    """A layer's warp and corner map inside its ``width`` by ``height`` layout box."""

    width: float
    height: float
    style: Optional[str] = None  # arc | arch | bulge | flag | rise; None for no warp
    bend: float = 0.0  # -1..1
    homography: Optional[Homography] = None  # unit square to the moved corners (fractions of the box)

    @staticmethod
    def make(width: float, height: float, style: Optional[str], bend: float, corners: Optional[Sequence[Point]]) -> Optional["Distortion"]:
        """The distortion a layer's settings ask for, or ``None`` when they leave the text as it is
        (no bend, no moved corners, a box with no area, or corners folded over each other)."""
        if width <= 0.0 or height <= 0.0 or not (math.isfinite(width) and math.isfinite(height)):
            return None
        warp = style if style and bend and math.isfinite(bend) else None
        homography = None
        if corners and len(corners) == 4 and any(abs(a - b) > 1e-9 for p, q in zip(corners, UNIT_SQUARE) for a, b in zip(p, q)):
            if _convex(corners):
                homography = square_to_quad(corners)
        if warp is None and homography is None:
            return None
        return Distortion(width=width, height=height, style=warp, bend=max(-1.0, min(1.0, bend)) if warp else 0.0, homography=homography)

    # -- points ----------------------------------------------------------------------------------

    def warp(self, x: float, y: float) -> Point:
        w, h, bend = self.width, self.height, self.bend
        if self.style is None:
            return x, y
        u = x / w - 0.5  # -0.5 at the left edge, 0.5 at the right
        if self.style == "arc":
            # Round a circle whose arc through the box's middle line is the box's width, so the
            # middle keeps its length; a full bend is a half circle. Downward bends mirror upward.
            flip = bend < 0.0
            if flip:
                y = h - y
            angle = abs(bend) * math.pi
            radius = w / angle
            theta = (x - w * 0.5) / radius
            r = radius + (h * 0.5 - y)
            cx, cy = w * 0.5, h * 0.5 + radius
            nx, ny = cx + r * math.sin(theta), cy - r * math.cos(theta)
            return nx, (h - ny if flip else ny)
        if self.style == "arch":
            return x, y - bend * h * 0.5 * (1.0 - 4.0 * u * u)
        if self.style == "bulge":
            return x, h * 0.5 + (y - h * 0.5) * (1.0 + bend * (1.0 - 4.0 * u * u))
        if self.style == "flag":
            return x, y - bend * h * 0.25 * math.sin(2.0 * math.pi * u)
        if self.style == "rise":
            return x, y - bend * h * u
        return x, y

    def point(self, x: float, y: float) -> Point:
        """A layout point's place in the box's axes after the warp and the corner map."""
        x, y = self.warp(x, y)
        if self.homography is not None:
            a, b, c, d, e, f, g, h = self.homography
            u, v = x / self.width, y / self.height
            q = g * u + h * v + 1.0
            if abs(q) < 1e-9:
                q = 1e-9 if q >= 0 else -1e-9
            x, y = (a * u + b * v + c) / q * self.width, (d * u + e * v + f) / q * self.height
        return x, y

    def scale(self) -> float:
        """Rough local scale of the map (for stroke widths): the moved box's area against its own."""
        if self.homography is None:
            return 1.0
        corners = [self.point(x * self.width, y * self.height) for x, y in UNIT_SQUARE]
        area = abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1]))) * 0.5
        return math.sqrt(area / (self.width * self.height)) if area > 0 else 1.0

    def bounds(self, x0: float, y0: float, x1: float, y1: float) -> tuple[float, float, float, float]:
        """Bounding box, in the box's axes, of the rectangle (x0, y0)-(x1, y1) after the map. The map
        is continuous and one to one, so the rectangle's mapped edge encloses its mapped inside."""
        samples = 32
        xs, ys = [], []
        for index in range(samples + 1):
            t = index / samples
            for px, py in ((x0 + (x1 - x0) * t, y0), (x0 + (x1 - x0) * t, y1), (x0, y0 + (y1 - y0) * t), (x1, y0 + (y1 - y0) * t)):
                mx, my = self.point(px, py)
                xs.append(mx)
                ys.append(my)
        return min(xs), min(ys), max(xs), max(ys)

    # -- outlines --------------------------------------------------------------------------------

    def _steps(self, points: Iterable[Point]) -> int:
        points = list(points)
        length = sum(math.hypot(bx - ax, by - ay) for (ax, ay), (bx, by) in zip(points, points[1:]))
        return max(1, min(256, math.ceil(length / STEP)))

    def path(self, path: skia.Path, transform: Optional[skia.Matrix] = None) -> skia.Path:
        """``path`` (moved by ``transform`` into layout coordinates first) flattened into lines and
        mapped point by point."""
        if transform is not None:
            path = skia.Path(path)
            path.transform(transform)
        out = skia.Path()
        out.setFillType(path.getFillType())
        iterator = skia.Path.Iter(path, False)
        while True:
            verb, points = iterator.next()
            if verb == skia.Path.Verb.kDone_Verb:
                break
            pts = [(p.x(), p.y()) for p in points]
            if verb == skia.Path.Verb.kMove_Verb:
                out.moveTo(*self.point(*pts[0]))
            elif verb == skia.Path.Verb.kLine_Verb:
                (ax, ay), (bx, by) = pts
                n = self._steps(pts)
                for index in range(1, n + 1):
                    t = index / n
                    out.lineTo(*self.point(ax + (bx - ax) * t, ay + (by - ay) * t))
            elif verb == skia.Path.Verb.kQuad_Verb or verb == skia.Path.Verb.kConic_Verb:
                (ax, ay), (bx, by), (cx, cy) = pts
                weight = iterator.conicWeight() if verb == skia.Path.Verb.kConic_Verb else 1.0
                n = self._steps(pts)
                for index in range(1, n + 1):
                    t = index / n
                    s = 1.0 - t
                    wa, wb, wc = s * s, 2.0 * s * t * weight, t * t
                    total = wa + wb + wc
                    out.lineTo(*self.point((wa * ax + wb * bx + wc * cx) / total, (wa * ay + wb * by + wc * cy) / total))
            elif verb == skia.Path.Verb.kCubic_Verb:
                (ax, ay), (bx, by), (cx, cy), (dx, dy) = pts
                n = self._steps(pts)
                for index in range(1, n + 1):
                    t = index / n
                    s = 1.0 - t
                    wa, wb, wc, wd = s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t
                    out.lineTo(*self.point(wa * ax + wb * bx + wc * cx + wd * dx, wa * ay + wb * by + wc * cy + wd * dy))
            elif verb == skia.Path.Verb.kClose_Verb:
                out.close()
        return out


def svg_path(path: skia.Path, places: int = 2) -> str:
    """A (flattened) Skia path as SVG path data."""
    parts: list[str] = []

    def n(value: float) -> str:
        text = f"{value:.{places}f}".rstrip("0").rstrip(".")
        return "0" if text in ("", "-0") else text

    iterator = skia.Path.Iter(path, False)
    while True:
        verb, points = iterator.next()
        if verb == skia.Path.Verb.kDone_Verb:
            break
        if verb == skia.Path.Verb.kMove_Verb:
            parts.append(f"M{n(points[0].x())} {n(points[0].y())}")
        elif verb == skia.Path.Verb.kLine_Verb:
            parts.append(f"L{n(points[1].x())} {n(points[1].y())}")
        elif verb == skia.Path.Verb.kQuad_Verb:
            parts.append(f"Q{n(points[1].x())} {n(points[1].y())} {n(points[2].x())} {n(points[2].y())}")
        elif verb == skia.Path.Verb.kCubic_Verb:
            parts.append(f"C{n(points[1].x())} {n(points[1].y())} {n(points[2].x())} {n(points[2].y())} {n(points[3].x())} {n(points[3].y())}")
        elif verb == skia.Path.Verb.kClose_Verb:
            parts.append("Z")
    return "".join(parts)
