// Warp text and free transform, as the renderer applies them (urakatsu/renderer/warp.py): the
// canvas draws the bent outline, the transform grid and the handles where the server puts the text.
//
// Both act in a text layer's own box (origin top-left, y down, w by h) before the box is placed on
// the page: the warp bends each point, then the moved corners (fractions of the box) take the box
// to a quadrilateral by a projective map.

export type Pt = { x: number; y: number };
export type Warp = { style: string; bend: number };
type Homography = [number, number, number, number, number, number, number, number];

export const WARP_STYLES = [
  { value: "arc", label: "Arc" },
  { value: "arch", label: "Arch" },
  { value: "bulge", label: "Bulge" },
  { value: "flag", label: "Flag" },
  { value: "rise", label: "Rise" },
] as const;

export const UNIT_CORNERS: Pt[] = [
  { x: 0, y: 0 },
  { x: 1, y: 0 },
  { x: 1, y: 1 },
  { x: 0, y: 1 },
];

/** The projective map of the unit square's corners onto `corners` (TL, TR, BR, BL); null when degenerate. */
function squareToQuad(corners: Pt[]): Homography | null {
  const [{ x: x0, y: y0 }, { x: x1, y: y1 }, { x: x2, y: y2 }, { x: x3, y: y3 }] = corners;
  const dx3 = x0 - x1 + x2 - x3;
  const dy3 = y0 - y1 + y2 - y3;
  if (Math.abs(dx3) < 1e-12 && Math.abs(dy3) < 1e-12) return [x1 - x0, x3 - x0, x0, y1 - y0, y3 - y0, y0, 0, 0];
  const dx1 = x1 - x2;
  const dx2 = x3 - x2;
  const dy1 = y1 - y2;
  const dy2 = y3 - y2;
  const den = dx1 * dy2 - dx2 * dy1;
  if (Math.abs(den) < 1e-12) return null;
  const g = (dx3 * dy2 - dx2 * dy3) / den;
  const h = (dx1 * dy3 - dx3 * dy1) / den;
  return [x1 - x0 + g * x1, x3 - x0 + h * x3, x0, y1 - y0 + g * y1, y3 - y0 + h * y3, y0, g, h];
}

/** Convex and not folded over: the renderer ignores corners that would turn the text inside out. */
export function convexQuad(corners: Pt[]): boolean {
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const a = corners[i];
    const b = corners[(i + 1) % 4];
    const c = corners[(i + 2) % 4];
    const cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (Math.abs(cross) < 1e-12) return false;
    const s = Math.sign(cross);
    if (sign && s !== sign) return false;
    sign = s;
  }
  return true;
}

export const isIdentity = (corners: Pt[]) => corners.length !== 4 || corners.every((p, i) => Math.abs(p.x - UNIT_CORNERS[i].x) < 1e-6 && Math.abs(p.y - UNIT_CORNERS[i].y) < 1e-6);

/** A layer's distortion as a function of box points (x in 0..w, y in 0..h) to box points. */
export function distortion(w: number, h: number, warp: Warp | undefined, corners: Pt[]): (x: number, y: number) => Pt {
  const bend = warp && warp.bend ? Math.max(-1, Math.min(1, warp.bend)) : 0;
  const style = bend ? warp!.style || "arc" : "";
  const homography = corners.length === 4 && !isIdentity(corners) && convexQuad(corners) ? squareToQuad(corners) : null;
  const bendPoint = (x: number, y: number): Pt => {
    const u = x / w - 0.5;
    switch (style) {
      case "arc": {
        const flip = bend < 0;
        const yy = flip ? h - y : y;
        const angle = Math.abs(bend) * Math.PI;
        const radius = w / angle;
        const theta = (x - w / 2) / radius;
        const r = radius + (h / 2 - yy);
        const ny = h / 2 + radius - r * Math.cos(theta);
        return { x: w / 2 + r * Math.sin(theta), y: flip ? h - ny : ny };
      }
      case "arch":
        return { x, y: y - bend * h * 0.5 * (1 - 4 * u * u) };
      case "bulge":
        return { x, y: h / 2 + (y - h / 2) * (1 + bend * (1 - 4 * u * u)) };
      case "flag":
        return { x, y: y - bend * h * 0.25 * Math.sin(2 * Math.PI * u) };
      case "rise":
        return { x, y: y - bend * h * u };
      default:
        return { x, y };
    }
  };
  return (x, y) => {
    const p = bendPoint(x, y);
    if (!homography) return p;
    const [a, b, c, d, e, f, g, hh] = homography;
    const u = p.x / w;
    const v = p.y / h;
    let q = g * u + hh * v + 1;
    if (Math.abs(q) < 1e-9) q = q >= 0 ? 1e-9 : -1e-9;
    return { x: ((a * u + b * v + c) / q) * w, y: ((d * u + e * v + f) / q) * h };
  };
}
