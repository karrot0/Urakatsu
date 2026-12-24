// The page canvas: source or render image, raster layers composited on <canvas> elements,
// the remove-tool mask, and an SVG overlay for blocks, regions and gestures.
//
// Painting happens client-side on the layer's own canvas so strokes appear immediately;
// when a stroke ends the whole layer is sent to the server as one PNG (one undoable edit).
//
// Generative fill (Photoshop-style): the fill tool drags a rectangle or lasso selection, and a
// floating prompt under it sends the selection as a mask with the prompt; the fill model paints
// it into the Cleanup layer. The selection stays, so Generate again tries another result.
//
// Webtoon reader: in a webtoon project the chapter's pages are laid edge to edge as one strip,
// in fixed strip coordinates. The current page is drawn with its layers and overlays at its place
// in the strip, the others as plain images; scrolling makes the page under the middle of the view
// the current one, so nothing moves and every page is edited where it is read.
//
// Images pasted with Ctrl+V or dropped on the canvas become pages at the end of the chapter on
// screen, or of the last chapter when no page is open, as the sidebar's Add pages does.

import { Fragment, memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type PointerEvent as ReactPointerEvent } from "react";
import { flushSync } from "react-dom";

import { Check, CornerDownLeft, GalleryVertical, GripHorizontal, LoaderCircle, Plus, RotateCcw, Scissors, Sparkles, Trash2, Upload, WandSparkles, X } from "lucide-react";

import { cn } from "cn";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";
import { catalog, type InstalledModel } from "../api/catalog";
import { assetHref, assetUrl, assetVersion } from "../api/client";
import { PAGE_ACCEPT } from "../api/imports";
import type { Page, RasterLayer, TextBlock, Typography } from "../gen/urakatsu/v1/urakatsu_pb";
import { matches } from "../shortcuts";
import { BRUSH_SIZES, DEFAULT_SHORTCUTS, MIN_BRUSH, NUDGES, STAGES, TOOLS, TYPE_KEYS, chapterOf, currentBlock, currentPage, selectedPages, stageDone, useWorkspace, type FillShape, type ShortcutAction, type Tool } from "../state/workspace";
import { confirm } from "./ConfirmDialog";
import { cutsChanged, hasRenderableWork, initialCutsFromItems, insertCut, moveCut, removeCut, slicesFromCuts, visibleSliceWindow } from "../webtoonCuts";
import { Slider } from "./primitives";
import { useFontFaces } from "../fontFaces";
import { useFontPreview } from "../fontPreview";
import { useTextLayout } from "../textLayout";
import { blockFace, useStyles } from "../lettering";
import { cssGradient } from "../richText";
import { AUTO_LEADING, DEFAULT_TYPOGRAPHY, LEADING_STEP_PX, MAX_LEADING, MAX_SIZE, MAX_TRACKING, MIN_LEADING, MIN_SIZE, MIN_TRACKING, TRACKING_STEP, clampTo, typographyFields } from "../typography";
import { useDefaultFont } from "./FontPicker";
import { RichTextField } from "./RichTextField";
import { ToolBelt, isBrushTool, maxBrush } from "./ToolBelt";
import { UNIT_CORNERS, distortion, isIdentity, type Warp } from "../warp";

type Pt = { x: number; y: number };
type Rect = { x: number; y: number; width: number; height: number };
type Gesture =
  // `image`: a placed image rather than a text; it may hang off the page.
  | { kind: "move"; id: string; start: Pt; origin: Pt[]; points: Pt[]; copy?: boolean; image?: boolean }
  | { kind: "transform"; id: string; mode: "resize" | "rotate"; handle: number; box: OBox; origin: Pt[]; start: Pt; points: Pt[]; readout: string; image?: boolean }
  | { kind: "text"; start: Pt; rect: Rect }
  | { kind: "pan"; client: Pt; scroll: Pt }
  | { kind: "stroke"; tool: "draw" | "eraser" | "clone" | "remove" | "decensor"; target: HTMLCanvasElement; layer?: RasterLayer }
  // Free transform: a corner of the selected text's box dragged to `corners` (fractions of the box).
  | { kind: "distort"; id: string; handle: number; box: OBox; origin: Pt[]; corners: Pt[] }
  // Warp text: the bend handle above the box dragged to `bend` (-1..1).
  | { kind: "bend"; id: string; box: OBox; style: string; origin: number; bend: number }
  | { kind: "select"; shape: FillShape; start: Pt; points: Pt[] }
  | { kind: "compare"; bounds: Rect }
  // Rotate View: the view turns as the pointer goes round the page; `from` is the pointer's angle at the press, `base` the view's.
  | { kind: "turn"; center: Pt; from: number; base: number };
/** What the transform handles hold on to: a text block, or a placed image. */
type Framed = Pick<TextBlock, "layerId" | "frame">;
type Selection = { pageId: string; points: Pt[] };
type Comparison = { selection: Selection; bounds: Rect; url: string; ready: boolean; position: number };

const NUDGE_DIRECTIONS: Record<(typeof NUDGES)[number], [number, number]> = { nudge_left: [-1, 0], nudge_right: [1, 0], nudge_up: [0, -1], nudge_down: [0, 1] };

const HANDLES = [
  [-1, -1],
  [0, -1],
  [1, -1],
  [1, 0],
  [1, 1],
  [0, 1],
  [-1, 1],
  [-1, 0],
] as const;
const CORNERS = [0, 2, 4, 6];
const HANDLE_CORNER = 8;
const HANDLE_BAR = 14;
const HANDLE_THICK = 5;
const HANDLE_HIT = 16;
const HANDLE_SHAPE =
  "pointer-events-none fill-white [stroke:var(--overlay-block)] [stroke-width:1] [vector-effect:non-scaling-stroke] [filter:drop-shadow(0_1px_1.5px_rgb(0_0_0/0.35))] transition-[fill] duration-[20ms] ease-in group-hover/handle:fill-[var(--overlay-block)]";
const MIN_FRAME = 4; // page pixels
const ROTATE_SNAP = Math.PI / 12; // 15 degrees, with Shift
// Text being typed is moved by a drag from this far outside its box (screen pixels), or with Ctrl held.
const TYPE_MOVE_RING = 10;
const TAB_STOP_EM = 4;

type OBox = { cx: number; cy: number; w: number; h: number; angle: number };

/**
 * The frame's oriented box: a rectangular quad keeps its own axes (the renderer turns its text the
 * same way, from the top edge); any other polygon uses its bounds, unrotated.
 */
function orientedBox(points: Pt[]): { box: OBox; quad: boolean } {
  if (points.length === 4) {
    const [tl, tr, br, bl] = points;
    const top = { x: tr.x - tl.x, y: tr.y - tl.y };
    const right = { x: br.x - tr.x, y: br.y - tr.y };
    const w = Math.hypot(top.x, top.y);
    const h = Math.hypot(right.x, right.y);
    const square = Math.abs(top.x * right.x + top.y * right.y) <= w * h * 1e-3;
    // Only clockwise (TL -> TR -> BR -> BL) quads carry an orientation; counter-clockwise
    // 4-point contours (e.g. rectangular masks from mask_geometry) fall back to upright bounds.
    const clockwise = top.x * right.y - top.y * right.x > 0;
    const parallel = Math.abs(tl.x + br.x - tr.x - bl.x) < 0.5 && Math.abs(tl.y + br.y - tr.y - bl.y) < 0.5;
    if (w > 0 && h > 0 && square && clockwise && parallel) return { box: { cx: (tl.x + br.x) / 2, cy: (tl.y + br.y) / 2, w, h, angle: Math.atan2(top.y, top.x) }, quad: true };
  }
  const b = boundsOf(points);
  return { box: { cx: b.x + b.width / 2, cy: b.y + b.height / 2, w: b.width, h: b.height, angle: 0 }, quad: false };
}

function toLocal(p: Pt, box: OBox): Pt {
  const dx = p.x - box.cx;
  const dy = p.y - box.cy;
  const cos = Math.cos(box.angle);
  const sin = Math.sin(box.angle);
  return { x: dx * cos + dy * sin, y: -dx * sin + dy * cos };
}

function toWorld(p: Pt, box: OBox): Pt {
  const cos = Math.cos(box.angle);
  const sin = Math.sin(box.angle);
  return { x: box.cx + p.x * cos - p.y * sin, y: box.cy + p.x * sin + p.y * cos };
}

const boxCorners = (box: OBox): Pt[] => [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([u, v]) => toWorld({ x: (u * box.w) / 2, y: (v * box.h) / 2 }, box));

/** A text block's free-transform corners (fractions of its box), or the box's own. */
const blockCorners = (block: TextBlock): Pt[] => (block.distort.length === 4 ? block.distort.map((p) => ({ x: p.x, y: p.y })) : UNIT_CORNERS);
const blockWarp = (block: TextBlock): Warp | undefined => (block.warp && block.warp.bend ? { style: block.warp.style || "arc", bend: block.warp.bend } : undefined);

/** Box points (0..w, 0..h) through `map` onto the page. */
function placeMapped(box: OBox, map: (x: number, y: number) => Pt, x: number, y: number): Pt {
  const p = map(x, y);
  return toWorld({ x: p.x - box.w / 2, y: p.y - box.h / 2 }, box);
}

/** The box's edge, `samples` points a side, after the warp and corner map: where the bent text's box is. */
function bentOutline(box: OBox, warp: Warp | undefined, corners: Pt[], samples = 24): Pt[] {
  const map = distortion(box.w, box.h, warp, corners);
  const out: Pt[] = [];
  const edges: [number, number, number, number][] = [
    [0, 0, 1, 0],
    [1, 0, 1, 1],
    [1, 1, 0, 1],
    [0, 1, 0, 0],
  ];
  for (const [u0, v0, u1, v1] of edges)
    for (let i = 0; i < samples; i++) {
      const t = i / samples;
      out.push(placeMapped(box, map, (u0 + (u1 - u0) * t) * box.w, (v0 + (v1 - v0) * t) * box.h));
    }
  return out;
}

/** The free-transform grid: `cells` by `cells` lines of the box through the corner map (Photoshop's transform mesh). */
function transformGrid(box: OBox, corners: Pt[], cells = 3): Pt[][] {
  const map = distortion(box.w, box.h, undefined, corners);
  const lines: Pt[][] = [];
  for (let i = 0; i <= cells; i++) {
    const t = i / cells;
    lines.push([0, 1].map((u) => placeMapped(box, map, u * box.w, t * box.h)));
    lines.push([0, 1].map((v) => placeMapped(box, map, t * box.w, v * box.h)));
  }
  return lines;
}

/** Where the bend handle sits: above the middle of the box's top edge by half the bend's share of the height. */
function bendHandleAt(box: OBox, corners: Pt[], bend: number): Pt {
  const map = distortion(box.w, box.h, undefined, corners);
  return placeMapped(box, map, box.w / 2, -bend * box.h * 0.5);
}

/**
 * Drags `handle` to `pointer` (page pixels): edges move one side, corners two. Shift keeps the
 * proportions (corners only); Alt scales about the center. Returns the new box.
 */
function resizeBox(box: OBox, handle: number, pointer: Pt, shift: boolean, alt: boolean): OBox {
  const [u, v] = HANDLES[handle];
  const p = toLocal(pointer, box);
  let [left, right, top, bottom] = [-box.w / 2, box.w / 2, -box.h / 2, box.h / 2];
  if (u === 1) right = alt ? Math.max(p.x, MIN_FRAME / 2) : Math.max(p.x, left + MIN_FRAME);
  if (u === -1) left = alt ? Math.min(p.x, -MIN_FRAME / 2) : Math.min(p.x, right - MIN_FRAME);
  if (v === 1) bottom = alt ? Math.max(p.y, MIN_FRAME / 2) : Math.max(p.y, top + MIN_FRAME);
  if (v === -1) top = alt ? Math.min(p.y, -MIN_FRAME / 2) : Math.min(p.y, bottom - MIN_FRAME);
  if (alt) {
    if (u === 1) left = -right;
    if (u === -1) right = -left;
    if (v === 1) top = -bottom;
    if (v === -1) bottom = -top;
  }
  if (shift && u !== 0 && v !== 0) {
    // Grow both sides by the larger stretch, from the anchor (the opposite corner, or the center).
    const scale = Math.max((right - left) / box.w, (bottom - top) / box.h);
    const width = box.w * scale;
    const height = box.h * scale;
    if (alt) [left, right, top, bottom] = [-width / 2, width / 2, -height / 2, height / 2];
    else {
      if (u === 1) right = left + width;
      else left = right - width;
      if (v === 1) bottom = top + height;
      else top = bottom - height;
    }
  }
  const center = toWorld({ x: (left + right) / 2, y: (top + bottom) / 2 }, box);
  return { cx: center.x, cy: center.y, w: right - left, h: bottom - top, angle: box.angle };
}

/** Maps points from one box onto another: a stretch in the box's axes, then the new placement. */
/**
 * `by` along the nearest axis or diagonal, as Photoshop's moves keep to 45 degree steps with Shift: an axis within
 * 22.5 degrees of it, a diagonal otherwise, half its two sides along each.
 */
function stepped(by: Pt): Pt {
  const across = Math.abs(by.x);
  const down = Math.abs(by.y);
  const tan = Math.tan(Math.PI / 8);
  if (down <= across * tan) return { x: by.x, y: 0 };
  if (across <= down * tan) return { x: 0, y: by.y };
  const along = (across + down) / 2;
  return { x: Math.sign(by.x) * along, y: Math.sign(by.y) * along };
}

/** Whether `p` is inside the polygon (even-odd). */
function insidePolygon(p: Pt, polygon: Pt[]): boolean {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const a = polygon[i];
    const b = polygon[j];
    if (a.y > p.y !== b.y > p.y && p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x) inside = !inside;
  }
  return inside;
}

function mapPoints(points: Pt[], from: OBox, to: OBox): Pt[] {
  return points.map((p) => {
    const local = toLocal(p, from);
    return toWorld({ x: (local.x / from.w) * to.w, y: (local.y / from.h) * to.h }, to);
  });
}

/** How far a frame may move by `by`: a text stays whole on the page, a placed image keeps its middle on it. */
function movedBy(origin: Pt[], by: Pt, page: Page, image?: boolean): Pt {
  const { x, y, width, height } = boundsOf(origin);
  if (image) return { x: clamp(by.x, -x - width / 2, page.width - x - width / 2), y: clamp(by.y, -y - height / 2, page.height - y - height / 2) };
  return { x: clamp(by.x, -x, page.width - x - width), y: clamp(by.y, -y, page.height - y - height) };
}

const degrees = (radians: number) => {
  const value = Math.round((radians * 180) / Math.PI) % 360;
  return value > 180 ? value - 360 : value <= -180 ? value + 360 : value;
};

/** The resize cursor for a handle, turned with the box (the four CSS double arrows, by 45 degree sector). */
function resizeCursor(handle: number, angle: number): string {
  const [u, v] = HANDLES[handle];
  const direction = ((((Math.atan2(v, u) + angle) * 180) / Math.PI) % 180 + 180) % 180;
  const sector = Math.round(direction / 45) % 4;
  return ["ew-resize", "nwse-resize", "ns-resize", "nesw-resize"][sector];
}

// A curved double arrow, outlined so it shows on light and dark artwork.
const ROTATE_CURSOR = `url("data:image/svg+xml,${encodeURIComponent(
  '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24"><g fill="none" stroke-linecap="round" stroke-linejoin="round"><path d="M6 15a7 7 0 0 1 9-9M15 3.5l.6 2.7-2.6.8M6 15l-2.5-.6.7 2.7" stroke="white" stroke-width="4"/><path d="M6 15a7 7 0 0 1 9-9M15 3.5l.6 2.7-2.6.8M6 15l-2.5-.6.7 2.7" stroke="black" stroke-width="1.6"/></g></svg>',
)}") 12 12, crosshair`;

// Browsers drop cursor images larger than this (Chrome on Windows), so bigger brushes get a drawn ring.
const MAX_CURSOR = 128;

/**
 * The brush outline as the OS cursor, as Photoshop draws it: it moves with the pointer at no cost
 * and with no lag, where a drawn ring re-layerizes the page on every move. Small brushes get a
 * crosshair too. Null when the outline is too large to be a cursor.
 */
function ringCursor(screenDiameter: number): string | null {
  const size = 2 * Math.ceil(Math.max(screenDiameter + 4, 14) / 2);
  if (size > MAX_CURSOR) return null;
  const c = size / 2;
  const r = Math.max(screenDiameter / 2, 1);
  const outline = (stroke: string, width: number) =>
    `<circle cx="${c}" cy="${c}" r="${r}" fill="none" stroke="${stroke}" stroke-width="${width}"/>` +
    (screenDiameter < 10 ? `<path d="M${c - 5} ${c}h10M${c} ${c - 5}v10" stroke="${stroke}" stroke-width="${width}"/>` : "");
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}">${outline("white", 3)}${outline("black", 1)}</svg>`;
  return `url("data:image/svg+xml,${encodeURIComponent(svg)}") ${c} ${c}, crosshair`;
}

const REGION_KIND = {
  bubble: "dev.koharu.region.bubble",
  panel: "dev.koharu.region.panel",
};

const MIN_ZOOM = 0.05;
const MAX_ZOOM = 8;
const MIN_OVERLAP = 100;
const NUDGE = 1;
const NUDGE_FAST = 10;
const NUDGE_COMMIT_MS = 400;
const MIN_SELECTION = 4;

const STRIP_MARGIN = 24;
const READER_KEY = "urakatsu.webtoon-reader";

type Strip = { key: string; items: { page: Page; top: number }[]; width: number; height: number };

/** A chapter's pages stacked edge to edge: each page's top in strip pixels, the widest page's width. */
function useStrip(pageIds: string[] | undefined, pages: Page[] | undefined): Strip | null {
  return useMemo(() => {
    if (!pageIds || pageIds.length < 1 || !pages) return null;
    const byId = new Map(pages.map((p) => [p.id, p]));
    let top = 0;
    const items = [];
    for (const id of pageIds) {
      const page = byId.get(id);
      if (!page) continue;
      items.push({ page, top });
      top += page.height;
    }
    if (!items.length) return null;
    return { key: pageIds.join(","), items, width: Math.max(...items.map((item) => item.page.width)), height: top };
  }, [pageIds, pages]);
}

function loadReader(): boolean {
  try {
    return window.localStorage.getItem(READER_KEY) !== "off";
  } catch {
    return true;
  }
}

function saveReader(on: boolean): void {
  try {
    window.localStorage.setItem(READER_KEY, on ? "on" : "off");
  } catch {
    // the choice lasts this session only
  }
}
const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

function boundsOf(points: Pt[]): Rect {
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  return { x: Math.min(...xs), y: Math.min(...ys), width: Math.max(...xs) - Math.min(...xs), height: Math.max(...ys) - Math.min(...ys) };
}

const rectPoints = (a: Pt, b: Pt): Pt[] => [a, { x: b.x, y: a.y }, b, { x: a.x, y: b.y }];

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = reject;
    image.src = url;
  });
}

/** Waits until `url` is decoded (a failure is left to the <img> showing it). */
function decoded(url: string): Promise<void> {
  const image = new Image();
  image.src = url;
  return image.decode().catch(() => undefined);
}

/** The canvas's pixels under `box`, grown to whole pixels and kept on the canvas, as a PNG patch and where it goes. */
async function patchOf(canvas: HTMLCanvasElement, box: Rect): Promise<{ png: Uint8Array; at: Pt }> {
  const x = Math.max(0, Math.floor(box.x));
  const y = Math.max(0, Math.floor(box.y));
  const width = Math.min(canvas.width, Math.ceil(box.x + box.width)) - x;
  const height = Math.min(canvas.height, Math.ceil(box.y + box.height)) - y;
  const out = document.createElement("canvas");
  out.width = Math.max(1, width);
  out.height = Math.max(1, height);
  out.getContext("2d")!.drawImage(canvas, x, y, out.width, out.height, 0, 0, out.width, out.height);
  return { png: await toPng(out), at: { x, y } };
}

function toPng(canvas: HTMLCanvasElement): Promise<Uint8Array> {
  return new Promise((resolve, reject) =>
    canvas.toBlob((blob) => (blob ? blob.arrayBuffer().then((buffer) => resolve(new Uint8Array(buffer)), reject) : reject(new Error("canvas export failed"))), "image/png"),
  );
}

type LayerPixels = {
  strokes: number;
  drawing: number;
  busy: number;
  loaded: boolean;
  ready: Promise<void>;
  markLoaded: () => void;
  shown?: string;
};

const layerPixels = new WeakMap<HTMLCanvasElement, LayerPixels>();

function pixelsOf(canvas: HTMLCanvasElement): LayerPixels {
  let state = layerPixels.get(canvas);
  if (!state) {
    let resolve!: () => void;
    const ready = new Promise<void>((r) => (resolve = r));
    const s: LayerPixels = { strokes: 0, drawing: 0, busy: 0, loaded: false, ready, markLoaded: () => ((s.loaded = true), resolve()) };
    layerPixels.set(canvas, (state = s));
  }
  return state;
}

const layerCanvasClass = "absolute inset-0 h-full w-full pointer-events-none rounded-[inherit]";

const DAB_SPACING = 0.12;

type Sample = Pt & { pressure: number };

function pressureOf(event: PointerEvent): number {
  return event.pointerType === "pen" ? clamp(event.pressure, 0.05, 1) : 1;
}

function dabAlpha(target: number): number {
  return target >= 1 ? 1 : 1 - Math.pow(1 - target, DAB_SPACING);
}

/** One brush size step (Alt + wheel, [ and ]): about a tenth of the size, at least a pixel. */
function stepBrush(diameter: number, direction: 1 | -1, max: number): number {
  return clamp(diameter + direction * Math.max(1, Math.round(diameter * 0.1)), MIN_BRUSH, max);
}

/** Centers the brush ring on `point` (page pixels); hidden while the pointer is off the page. */
function ringPlacement(point: Pt | null, diameter: number, zoom: number): { transform: string; visibility: "visible" | "hidden" } {
  if (!point) return { transform: "translate(0px, 0px)", visibility: "hidden" };
  const r = (diameter / 2) * zoom;
  return { transform: `translate(${point.x * zoom - r}px, ${point.y * zoom - r}px)`, visibility: "visible" };
}

// A block, balloon or panel outline. Hovering tints only a plain block: a selected, user-made or hidden one keeps its own fill.
function regionClass({ selected, user, hidden }: { selected: boolean; user: boolean; hidden: boolean }) {
  return cn(
    "cursor-move [transition:fill_20ms_ease-in] [vector-effect:non-scaling-stroke]",
    selected
      ? "fill-[color-mix(in_oklab,var(--overlay-block)_16%,transparent)] [stroke:var(--overlay-block)] [stroke-width:2]"
      : user
        ? "fill-[color-mix(in_oklab,var(--overlay-user)_8%,transparent)] [stroke:var(--overlay-user)] [stroke-width:1.5]"
        : cn(
          "fill-[color-mix(in_oklab,var(--overlay-block)_8%,transparent)] [stroke:var(--overlay-block)] [stroke-width:1.5]",
          !hidden && "hover:fill-[color-mix(in_oklab,var(--overlay-block)_14%,transparent)]",
        ),
    hidden && "fill-transparent [stroke-dasharray:4_3]",
  );
}

export function Canvas() {
  const ws = useWorkspace();
  const page = currentPage(ws);
  const webtoon = ws.project?.format?.kind === "webtoon";
  const [reader, setReaderState] = useState(loadReader);
  const setReader = useCallback((on: boolean) => {
    saveReader(on);
    setReaderState(on);
  }, []);
  const chapter = page ? chapterOf(ws, page.id) : undefined;
  const addTo = chapter ?? ws.project?.chapters[ws.project.chapters.length - 1];
  const [fileOver, setFileOver] = useState(false);
  const strip = useStrip(webtoon && reader ? chapter?.pageIds : undefined, ws.project?.pages);
  // Viewport-virtualized slice range [startIndex, endIndex] (visible viewport + ~1 screen buffer).
  const [stripWindow, setStripWindow] = useState<[number, number]>([0, 3]);
  // Visual cut-line adjustment state (draft interior Y rows in strip pixel coordinates).
  const [draftCuts, setDraftCuts] = useState<number[]>([]);
  const [addingCut, setAddingCut] = useState(false);
  const [applyingCuts, setApplyingCuts] = useState(false);
  const baseCuts = useMemo(() => (strip ? initialCutsFromItems(strip.items) : []), [strip]);
  const cutsDirty = ws.adjustingCuts && cutsChanged(draftCuts, baseCuts);
  const [zoom, setZoom] = useState(1);
  const [fittedFor, setFittedFor] = useState<string | null>(null);
  const [url, setUrl] = useState<string | null>(null);
  // In the render view `url` is the art under the text and `textUrl` the text over it as SVG (see the base image effect).
  const [textUrl, setTextUrl] = useState<string | null>(null);
  // The page `url` is for: in the strip a stale image would show at the new page's place.
  const [urlPage, setUrlPage] = useState<string | null>(null);
  const [missing, setMissing] = useState(false);
  const [gesture, setGesture] = useState<Gesture | null>(null);
  // The drawn brush ring follows the pointer by style writes, not renders; `cursor` keeps its spot across renders.
  const cursor = useRef<Pt | null>(null);
  const brushRing = useRef<HTMLDivElement>(null);
  const strokeLast = useRef<Sample>({ x: 0, y: 0, pressure: 1 });
  // How far along the next segment the next dab goes.
  const strokeCarry = useRef(0);
  // What the stroke in progress has painted over (page pixels): its save sends only that.
  const strokeBox = useRef<Rect | null>(null);
  // Clone stamp: the source (Alt + click), the offset an Aligned stamp keeps from stroke to stroke, and the
  // stroke in progress: what it samples (frozen at the press, so it never copies its own paint), the
  // layer as it was, and the stroke's coverage at full strength, laid over that at the stamp's opacity.
  const [cloneSource, setCloneSource] = useState<{ pageId: string; at: Pt } | null>(null);
  const cloneOffset = useRef<Pt | null>(null);
  const cloneStroke = useRef<{ sample: HTMLCanvasElement; before: HTMLCanvasElement; buffer: HTMLCanvasElement; offset: Pt; opacity: number; hardness: number } | null>(null);
  const cloneDab = useRef<HTMLCanvasElement | null>(null);
  const cloneMark = useRef<SVGGElement>(null);
  const [spaceHeld, setSpaceHeld] = useState(false);
  const [maskDirty, setMaskDirty] = useState(false);
  const [selection, setSelection] = useState<Selection | null>(null);
  // Kept across selections, as Photoshop keeps the last prompt.
  const [fillPrompt, setFillPrompt] = useState("");
  const [filling, setFilling] = useState(false);
  /** The fill went first in a run that was going: stopping it would stop that whole run. */
  const [fillJoined, setFillJoined] = useState(false);
  const [comparison, setComparison] = useState<Comparison | null>(null);
  // The text block being edited on the canvas (Photoshop's text tool), and whether the next selected
  // block is one the text tool just drew, which opens straight into editing.
  const [editing, setEditing] = useState<string | null>(null);
  const editCreated = useRef(false);
  const lastPress = useRef<{ id: string; at: number } | null>(null);
  // Rotate View: how far the view is turned (radians, clockwise), as Photoshop's Rotate View tool turns it.
  const [turn, setTurn] = useState(0);
  const turnRef = useRef(0);
  turnRef.current = turn;
  const lastTurnPress = useRef(0);
  const content = useRef<HTMLDivElement>(null);
  // The on-canvas editor moves with a drag of the text being typed, before the saved frame arrives.
  const editorLayer = useRef<HTMLDivElement>(null);
  const scroll = useRef<HTMLDivElement>(null);
  const svg = useRef<SVGSVGElement>(null);
  const baseImage = useRef<HTMLImageElement>(null);
  const textImage = useRef<HTMLImageElement>(null);
  const layerCanvases = useRef(new Map<string, HTMLCanvasElement>());
  const pendingPaint = useRef<HTMLCanvasElement>(null);
  const pendingDirty = useRef(false);
  // Raster saves go out one at a time, in stroke order: each sends the whole layer, so the last one sent wins.
  const saveQueue = useRef<Promise<unknown>>(Promise.resolve());
  const mask = useRef<HTMLCanvasElement>(null);
  const dragLayer = useRef<HTMLDivElement>(null);
  const dragDelta = useRef<Pt>({ x: 0, y: 0 });
  // In the render view the selected block is lifted off the render, so a move or a turn shows its text
  // where it goes rather than where the render drew it: `box` is the block's oriented box in that render,
  // and `quad` whether it was laid out in it (a free-form block is lifted as its box to be turned).
  const [lift, setLift] = useState<(Lift & { id: string; key: string; box: OBox; quad: boolean }) | null>(null);
  const liftText = useRef<HTMLImageElement>(null);
  // The version of the base image on screen, and of the one its URL is for.
  const [shown, setShown] = useState<string | null>(null);
  const urlVersion = useRef("");
  const anchor = useRef<{ point: Pt; client: Pt } | null>(null);
  // The scroll area is the page plus room to scroll it nearly out of view, so it depends on the viewport size.
  const [viewport, setViewport] = useState({ width: 0, height: 0 });
  const center = useRef(false);
  // An arrow-key nudge in progress: previewed like a drag, saved as one edit when the keys rest.
  // `saved` once the server has it: it is still shown until the render with it is on screen.
  const [nudge, setNudge] = useState<{ id: string; origin: Pt[]; points: Pt[]; saving?: boolean; saved?: boolean } | null>(null);
  const nudgeRef = useRef(nudge);
  nudgeRef.current = nudge;
  const nudgeTimer = useRef<number | undefined>(undefined);
  const updateBlock = useRef(ws.updateBlock);
  updateBlock.current = ws.updateBlock;
  const setLayerFrame = useRef(ws.setLayerFrame);
  setLayerFrame.current = ws.setLayerFrame;

  const projectId = ws.project?.id;
  // Per-asset cache keys: a stroke changes one layer's version, so the base image is not fetched again.
  const sourceVersion = page ? assetVersion(page, "source") : "";
  const baseVersion = page ? assetVersion(page, ws.view === "render" ? "render" : "source") : "";
  const pageId = page?.id;
  const showLayers = ws.view === "cleanup";
  const rasters = page?.rasterLayers ?? [];
  const rastersRef = useRef(rasters);
  rastersRef.current = rasters;
  const paintLayer = [...rasters].reverse().find((layer) => layer.kind === "paint");
  // Placed images (Photoshop's Place): moved, scaled and turned with the Select tool, wherever they show.
  const placedLayers = ws.view === "source" ? [] : rasters.filter((layer) => layer.visible && layer.frame.length === 4);
  const placed = placedLayers.find((layer) => layer.id === ws.rasterId);
  // The version of each layer on screen in the cleanup view, where a moved image waits for its new pixels.
  const [layerShown, setLayerShown] = useState<Record<string, string>>({});
  const paintLayerRef = useRef(paintLayer);
  paintLayerRef.current = paintLayer;

  // Base image: the source, or the server render. The render comes in two parts, as Koharu's canvas draws it:
  // the art under the text as an image, and the text as vector outlines (SVG) the browser draws at the size the
  // page is shown, so lettering stays sharp at any zoom on a low-resolution page. The export is still rasterized
  // at the page's own size. Both parts are decoded before either is shown, so an edit swaps them together.
  useEffect(() => {
    if (!projectId || !pageId) {
      setUrl(null);
      setTextUrl(null);
      return;
    }
    let alive = true;
    setMissing(false);
    void (async () => {
      const render = ws.view === "render";
      // A failed fetch settles like a missing asset: left unsettled, the canvas would keep the last page's image.
      let [found, text] = await Promise.all([
        assetUrl(projectId, pageId, render ? "render-base" : "source", baseVersion),
        render ? assetUrl(projectId, pageId, "render-text", baseVersion) : null,
      ]).catch(() => [null, null]);
      let version = baseVersion;
      if ((!found || (render && !text)) && render) {
        if (alive) setMissing(true);
        found = await assetUrl(projectId, pageId, "source", sourceVersion).catch(() => null);
        text = null;
        version = sourceVersion;
      }
      await Promise.all([found, text].map((src) => src && decoded(src)));
      if (alive) {
        urlVersion.current = version;
        setUrl(found);
        setTextUrl(text);
        setUrlPage(pageId);
      }
    })();
    return () => {
      alive = false;
    };
  }, [projectId, pageId, ws.view, baseVersion, sourceVersion]);

  // Brush tools and generative fill paint into layers, so make them visible.
  useEffect(() => {
    if ((isBrushTool(ws.tool) || ws.tool === "fill") && ws.view !== "cleanup") ws.setView("cleanup");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ws.tool]);

  useEffect(() => {
    if (editCreated.current && ws.blockId) {
      editCreated.current = false;
      setEditing(ws.blockId);
    }
  }, [ws.blockId]);
  const editingBlock = editing ? page?.blocks.find((block) => block.layerId === editing) : undefined;
  useEffect(() => {
    if (editing && !editingBlock) setEditing(null);
  }, [editing, editingBlock]);

  const movingId = (gesture?.kind === "move" && !gesture.copy) || gesture?.kind === "transform" ? gesture.id : nudge?.id;
  const movingRef = useRef(movingId);
  movingRef.current = movingId;
  const liftId = ws.view === "render" && !missing ? ws.blockId : undefined;
  useEffect(() => {
    const block = liftId ? page?.blocks.find((b) => b.layerId === liftId) : undefined;
    if (!projectId || !pageId || !liftId || !block?.frame.length) return;
    const key = `${pageId}/${liftId}@${baseVersion}`;
    // A moving block keeps the lift it started with: the render behind it changes once the move is saved.
    if (lift?.id === liftId && (lift.key === key || movingId === liftId)) return;
    const { box, quad } = orientedBox(block.frame);
    let alive = true;
    void fetchLift(projectId, pageId, liftId, baseVersion).then((found) => alive && found && setLift({ ...found, id: liftId, key, box, quad }));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, pageId, liftId, baseVersion, movingId]);
  // A free-form block lifted as its box would lay it out, for turning it (null when it needs none).
  const liftAsBox = (block: Framed) => {
    const { box, quad } = orientedBox(block.frame);
    return projectId && pageId && ws.view === "render" && !missing && !quad ? fetchLift(projectId, pageId, block.layerId, baseVersion, boxCorners(box)) : null;
  };
  // A block is lifted when the pointer comes onto it (or onto a rotate handle), ahead of a press that moves (or turns) it.
  const hoverBlock = (block: TextBlock, rotate?: boolean) => {
    if (rotate) void liftAsBox(block);
    else if (projectId && pageId && ws.view === "render" && !missing && ws.tool === "select") void fetchLift(projectId, pageId, block.layerId, baseVersion);
  };
  // Where the lifted block is shown, as its oriented box (a drag adds `dragDelta` as the pointer moves).
  const pose =
    !lift || lift.id !== movingId
      ? null
      : gesture?.kind === "move"
        ? orientedBox(gesture.origin)
        : gesture?.kind === "transform"
          ? orientedBox(gesture.points)
          : nudge && orientedBox(nudge.points);
  const shownBox = pose?.box;
  // Its text moves and turns with it, laid out as it is shown; a resize reflows the text, so that waits for the render.
  const rigid = lift && pose && pose.quad === lift.quad && Math.abs(pose.box.w - lift.box.w) < 0.5 && Math.abs(pose.box.h - lift.box.h) < 0.5;
  // Not while its text is being typed (the editor shows it), nor for a copy, which leaves the original be.
  const lifted = rigid && ws.view === "render" && !missing && movingId !== editing ? lift : null;
  const liftTransform = (): string => {
    if (!lifted || !shownBox) return "none";
    const drag = gesture?.kind === "move" ? dragDelta.current : { x: 0, y: 0 };
    const dx = shownBox.cx + drag.x - lifted.box.cx;
    const dy = shownBox.cy + drag.y - lifted.box.cy;
    return `translate(${dx * zoom}px, ${dy * zoom}px) rotate(${shownBox.angle - lifted.box.angle}rad)`;
  };

  // What a render would show before anything is saved: the selected text in the font under the pointer in its
  // font list, or reflowed in the box being resized. The server draws it, over the render as it is now.
  const fontPreview = useFontPreview();
  const reflowed = movingId && movingId !== editing && lift?.id === movingId && pose && !rigid && gesture?.kind !== "move" ? (gesture?.kind === "transform" ? gesture.points : nudge?.points) : undefined;
  const trying =
    reflowed && ws.view === "render" && !missing
      ? { id: movingId!, query: `frame=${frameQuery(reflowed)}` }
      : fontPreview && fontPreview.blockId === ws.blockId && fontPreview.blockId !== editing
        ? { id: fontPreview.blockId, query: `font=${encodeURIComponent(fontPreview.font)}` }
        : null;
  const tried = useTriedLift(projectId, pageId, baseVersion, trying, missing || ws.view !== "render" || shown === baseVersion);

  // The art under the selected placed image and what lies over it, to show it between them while it moves.
  const [around, setAround] = useState<(ImageAround & { id: string }) | null>(null);
  const placedId = placed?.id;
  useEffect(() => {
    if (!projectId || !pageId || !placedId || ws.view !== "render" || missing) return;
    let alive = true;
    void fetchAround(projectId, pageId, placedId, baseVersion).then((found) => alive && found && setAround({ ...found, id: placedId }));
    return () => {
      alive = false;
    };
  }, [projectId, pageId, placedId, baseVersion, ws.view, missing]);
  // Where a placed image is shown while it is dragged, and until the page with it there is on screen.
  const movingImage = placedLayers.find((layer) => layer.id === ((gesture?.kind === "move" || gesture?.kind === "transform") && gesture.image ? gesture.id : nudge?.id));
  const imagePoints = movingImage && ((gesture?.kind === "move" || gesture?.kind === "transform") && gesture.image ? gesture.points : nudge?.points);

  // A selection belongs to the fill tool and its page.
  useEffect(() => {
    if (ws.tool !== "fill" || (selection && selection.pageId !== page?.id)) setSelection(null);
  }, [ws.tool, page?.id, selection]);

  // A comparison belongs to its selection.
  useEffect(() => {
    if (comparison && comparison.selection !== selection) setComparison(null);
  }, [selection, comparison]);

  // Clear the remove-tool mask once the inpainting run it started has finished.
  useEffect(() => {
    if (maskDirty && ws.job?.status !== "running") {
      const context = mask.current?.getContext("2d");
      if (context && mask.current) context.clearRect(0, 0, mask.current.width, mask.current.height);
      setMaskDirty(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ws.job?.status]);

  // A strip fits its width (it is read by scrolling down); a page fits whole.
  // The view as fit() left it (its zoom, and the scroll centering gave it), until the user scrolls or zooms.
  const fitted = useRef<{ zoom: number; scroll?: Pt } | null>(null);
  const fit = useCallback(() => {
    const el = scroll.current;
    if (!el || !page) return false;
    center.current = true;
    setViewport({ width: el.clientWidth, height: el.clientHeight });
    // A phone has no room to spare beside the page, and its glass bars float over the top and bottom.
    const narrow = el.clientWidth < 768;
    const marginX = narrow ? 24 : 120;
    const marginY = narrow ? 200 : 80;
    const whole = strip ? (el.clientWidth - marginX) / strip.width : Math.min((el.clientWidth - marginX) / page.width, (el.clientHeight - marginY) / page.height);
    const next = clamp(Math.min(whole, 2), MIN_ZOOM, MAX_ZOOM);
    fitted.current = { zoom: next };
    setZoom(next);
    return true;
  }, [page, strip]);
  const fitRef = useRef(fit);
  fitRef.current = fit;

  const hasPage = !!page;
  const viewportRef = useRef(viewport);
  viewportRef.current = viewport;
  useLayoutEffect(() => {
    const el = scroll.current;
    if (!el) return;
    const measure = () => {
      const shown = viewportRef.current;
      const next = { width: el.clientWidth, height: el.clientHeight };
      if (shown.width === next.width && shown.height === next.height) return;
      // The canvas area changed size (the window, a side panel, the panels settling as the editor opens): a view
      // still as fitted is fitted again; otherwise the page point at the middle of the view stays at its middle.
      if (fitted.current && fitRef.current()) return;
      const area = svg.current?.getBoundingClientRect();
      const box = el.getBoundingClientRect();
      if (shown.width && area?.width && !center.current && !turnRef.current) {
        const scale = svg.current!.viewBox.baseVal.width / area.width;
        anchor.current = {
          point: { x: (box.left + shown.width / 2 - area.left) * scale, y: (box.top + shown.height / 2 - area.top) * scale },
          client: { x: box.left + next.width / 2, y: box.top + next.height / 2 },
        };
      }
      setViewport(next);
    };
    measure();
    // Committed before the frame is painted, so no frame shows the new size with the old padding.
    const observer = new ResizeObserver(() => flushSync(measure));
    observer.observe(el);
    // A scroll the code did not make (the wheel, a scrollbar, a pan) means the view is no longer as fitted.
    const onScroll = () => {
      const at = fitted.current?.scroll;
      if (at && (Math.abs(el.scrollLeft - at.x) > 1 || Math.abs(el.scrollTop - at.y) > 1)) fitted.current = null;
    };
    el.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      observer.disconnect();
      el.removeEventListener("scroll", onScroll);
    };
  }, [hasPage]);
  // So does a zoom other than the fitted one.
  useLayoutEffect(() => {
    if (fitted.current && Math.abs(zoom - fitted.current.zoom) > 1e-9) fitted.current = null;
  }, [zoom]);

  // Where the page sits: in the scroll area's padding, and in a strip at its place in the chapter.
  const padX = Math.max(viewport.width - MIN_OVERLAP, 40);
  const padY = Math.max(viewport.height - MIN_OVERLAP, 40);
  const columnWidth = strip?.width ?? page?.width ?? 0;
  const pageTop = (strip && page && strip.items.find((item) => item.page.id === page.id)?.top) || 0;
  const pageLeft = page ? (columnWidth - page.width) / 2 : 0;
  // The scroll position code set, which the strip's page tracking leaves alone.
  const placedScroll = useRef<number | null>(null);
  const placeStrip = (el: HTMLElement) => {
    // On a phone the page's top clears the glass bar floating over the canvas.
    el.scrollTop = padY + pageTop * zoom - (el.clientWidth < 768 ? STRIP_MARGIN + 96 : STRIP_MARGIN);
    placedScroll.current = el.scrollTop;
  };

  // After fitting, center the page in the scroll area; a strip shows the current page's top.
  useLayoutEffect(() => {
    const el = scroll.current;
    if (!center.current || !el) return;
    center.current = false;
    el.scrollLeft = (el.scrollWidth - el.clientWidth) / 2;
    if (strip) placeStrip(el);
    else el.scrollTop = (el.scrollHeight - el.clientHeight) / 2;
    if (fitted.current) fitted.current.scroll = { x: el.scrollLeft, y: el.scrollTop };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [zoom, viewport]);

  const fitKey = strip && chapter ? `strip:${chapter.id}` : page?.id;
  useLayoutEffect(() => {
    if (page && fitKey && fittedFor !== fitKey) {
      fit();
      setFittedFor(fitKey);
    }
  }, [page, fitKey, fittedFor, fit]);

  // The page the strip's scrolling chose stays where it is; one chosen elsewhere (the sidebar) is scrolled to.
  const fromStrip = useRef<string | null>(null);
  const showPage = useCallback(
    (id: string) => {
      fromStrip.current = id;
      ws.selectPage(id);
    },
    [ws],
  );
  useLayoutEffect(() => {
    const el = scroll.current;
    if (!strip || !page || !el) return;
    if (fromStrip.current === page.id) {
      fromStrip.current = null;
      return;
    }
    if (!center.current) placeStrip(el);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page?.id, strip?.key]);

  // Scrolling the strip makes the page under the middle of the view the current one, unless
  // something is going on in the current page (a stroke, a move, text editing, a fill selection, or cut editing).
  const holdPage = ws.adjustingCuts || (!!gesture && gesture.kind !== "pan") || !!editing || !!nudge || !!selection || selectedPages(ws).length > 1;
  const stripState = useRef({ holdPage, pageId: page?.id, showPage });
  stripState.current = { holdPage, pageId: page?.id, showPage };
  const updateVisibleWindow = useCallback(() => {
    const el = scroll.current;
    if (!strip || !el) return;
    const [nextStart, nextEnd] = visibleSliceWindow(strip.items, el.scrollTop, el.clientHeight, padY, zoom);
    setStripWindow((prev) => (prev[0] === nextStart && prev[1] === nextEnd ? prev : [nextStart, nextEnd]));
  }, [strip, padY, zoom]);

  useLayoutEffect(() => {
    updateVisibleWindow();
  }, [updateVisibleWindow, viewport]);

  useEffect(() => {
    const el = scroll.current;
    if (!strip || !el) return;
    let frame = 0;
    const onScroll = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        updateVisibleWindow();
        if (placedScroll.current !== null && Math.abs(el.scrollTop - placedScroll.current) < 2) return;
        placedScroll.current = null;
        const state = stripState.current;
        if (state.holdPage) return;
        const middle = (el.scrollTop + el.clientHeight / 2 - padY) / zoom;
        const item = strip.items.find((entry) => middle < entry.top + entry.page.height) ?? strip.items[strip.items.length - 1];
        if (item && item.page.id !== state.pageId) state.showPage(item.page.id);
      });
    };
    el.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      cancelAnimationFrame(frame);
      el.removeEventListener("scroll", onScroll);
    };
  }, [strip, zoom, padY, updateVisibleWindow]);

  // Keep draft cuts synchronized when entering cut-adjustment mode or switching chapters.
  useEffect(() => {
    if (!ws.adjustingCuts || !strip) {
      setAddingCut(false);
      return;
    }
    if (!reader) setReader(true);
    setDraftCuts(baseCuts);
    setAddingCut(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ws.adjustingCuts, strip?.key]);

  // Escape leaves Add-cut mode first, then exits cut adjustment.
  useEffect(() => {
    if (!ws.adjustingCuts) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      if (addingCut) setAddingCut(false);
      else ws.setAdjustingCuts(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [ws.adjustingCuts, addingCut, ws]);

  const confirmChapterRestitch = useCallback(
    async (title: string, description: string, action: string) => {
      if (!strip) return false;
      const worked = strip.items.filter(({ page: item }) => STAGES.some((stage) => stageDone(item, stage))).length;
      if (!worked) return true;
      return confirm({
        title,
        description: `${description} Work on ${worked} of its slice${worked === 1 ? "" : "s"} (text, cleanup) will be discarded. You can undo this.`,
        action,
        danger: true,
      });
    },
    [strip],
  );

  const applyDraftCuts = useCallback(async () => {
    if (!chapter || !strip || applyingCuts) return;
    if (!(await confirmChapterRestitch(`Apply ${draftCuts.length + 1} slices to ${chapter.name}?`, "The chapter will be re-sliced at your chosen cut lines.", "Apply cuts"))) return;
    setApplyingCuts(true);
    try {
      await ws.restitchChapter(chapter.id, draftCuts, Math.round(strip.height));
      ws.setAdjustingCuts(false);
    } finally {
      setApplyingCuts(false);
    }
  }, [chapter, strip, applyingCuts, confirmChapterRestitch, draftCuts, ws]);

  const autoRestitchChapter = useCallback(async () => {
    if (!chapter || !strip || applyingCuts) return;
    if (!(await confirmChapterRestitch(`Auto-restitch ${chapter.name}?`, "SmartStitch will join the strip and pick cuts away from text and panels.", "Auto-restitch"))) return;
    setApplyingCuts(true);
    try {
      await ws.restitchChapter(chapter.id);
    } finally {
      setApplyingCuts(false);
    }
  }, [chapter, strip, applyingCuts, confirmChapterRestitch, ws]);

  useLayoutEffect(() => {
    const pending = anchor.current;
    const bounds = svg.current?.getBoundingClientRect();
    if (!pending || !bounds || !scroll.current) return;
    anchor.current = null;
    scroll.current.scrollLeft += bounds.left + pending.point.x * zoom - pending.client.x;
    scroll.current.scrollTop += bounds.top + pending.point.y * zoom - pending.client.y;
  }, [zoom, viewport]);

  const toImage = useCallback(
    (event: { clientX: number; clientY: number }): Pt => {
      const el = svg.current;
      const bounds = el?.getBoundingClientRect();
      if (!el || !bounds) return { x: 0, y: 0 };
      const angle = turnRef.current;
      if (!angle) return { x: (event.clientX - bounds.left) / zoom, y: (event.clientY - bounds.top) / zoom };
      // A turned view: the page's bounding box is centered where the page is, so the pointer's offset from that, turned back, is its offset on the page.
      const dx = event.clientX - (bounds.left + bounds.width / 2);
      const dy = event.clientY - (bounds.top + bounds.height / 2);
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);
      return { x: (dx * cos + dy * sin + (el.viewBox.baseVal.width * zoom) / 2) / zoom, y: (-dx * sin + dy * cos + (el.viewBox.baseVal.height * zoom) / 2) / zoom };
    },
    [zoom],
  );

  const clampPoint = useCallback((p: Pt): Pt => (page ? { x: clamp(p.x, 0, page.width), y: clamp(p.y, 0, page.height) } : p), [page]);

  // Shows a moved block where it was dropped until the saved page arrives, and its render with it.
  const saveFrame = useCallback((id: string, origin: Pt[], points: Pt[]) => {
    const saving = { id, origin, points, saving: true };
    nudgeRef.current = saving;
    setNudge(saving);
    const image = rastersRef.current.some((layer) => layer.id === id);
    void (image ? setLayerFrame.current(id, points) : updateBlock.current(id, { frame: points })).finally(() => setNudge((current) => (current === saving ? { ...saving, saved: true } : current)));
  }, []);
  useEffect(() => {
    if (!nudge?.saved) return;
    const layer = showLayers && page?.rasterLayers.some((l) => l.id === nudge.id);
    if (missing || (layer && page ? layerShown[nudge.id] === assetVersion(page, `layer:${nudge.id}`) : shown === baseVersion)) setNudge(null);
  }, [nudge, shown, baseVersion, missing, showLayers, page, layerShown]);

  const commitNudge = useCallback(() => {
    window.clearTimeout(nudgeTimer.current);
    const pending = nudgeRef.current;
    if (!pending || pending.saving) return;
    const moved = pending.points.some((p, i) => p.x !== pending.origin[i].x || p.y !== pending.origin[i].y);
    if (!moved) return setNudge(null);
    saveFrame(pending.id, pending.origin, pending.points);
  }, [saveFrame]);

  // Moves the selected block (or placed image) by whole page pixels, keeping it on the page.
  const nudgeBlock = useCallback(
    (dx: number, dy: number) => {
      if (!page) return false;
      const block: Framed | undefined = ws.blockId ? page.blocks.find((b) => b.layerId === ws.blockId) : placed && { layerId: placed.id, frame: placed.frame };
      if (!block || block.frame.length < 3) return false;
      const pending = nudgeRef.current;
      // Keys pressed while a nudge is saving continue from where the block is shown.
      const base = pending && pending.id === block.layerId ? { ...pending, saving: false, saved: false } : { id: block.layerId, origin: block.frame.map((p) => ({ x: p.x, y: p.y })), points: block.frame.map((p) => ({ x: p.x, y: p.y })) };
      const step = movedBy(base.points, { x: dx, y: dy }, page, !ws.blockId);
      const next = { ...base, points: base.points.map((p) => ({ x: p.x + step.x, y: p.y + step.y })) };
      nudgeRef.current = next; // key repeat can outpace rendering
      setNudge(next);
      window.clearTimeout(nudgeTimer.current);
      nudgeTimer.current = window.setTimeout(commitNudge, NUDGE_COMMIT_MS);
      return true;
    },
    [page, ws.blockId, placed, commitNudge],
  );

  // A nudge is saved before the selection or the page changes, and when the canvas goes away.
  useEffect(() => () => commitNudge(), [ws.blockId, ws.rasterId, page?.id, commitNudge]);
  useEffect(() => () => window.clearTimeout(nudgeTimer.current), []);

  // Keyboard: the shortcuts from Settings (tools, fit, undo/redo, nudge), space-to-pan, views, delete.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target instanceof Element ? event.target : null;
      if (target?.closest("input, textarea, [contenteditable], [role=listbox], [role=menu]")) return;
      const mod = event.ctrlKey || event.metaKey;
      if (event.type === "keyup") {
        if (event.code === "Space") setSpaceHeld(false);
        return;
      }
      if (event.code === "Space" && !mod) {
        event.preventDefault();
        setSpaceHeld(true);
        return;
      }
      const shortcuts = ws.shortcuts;
      if (matches(shortcuts.undo, event)) {
        event.preventDefault();
        void ws.undo();
        return;
      }
      // Ctrl+Y also redoes while redo keeps its default, as in most Windows apps.
      if (matches(shortcuts.redo, event) || (shortcuts.redo === DEFAULT_SHORTCUTS.redo && matches("mod+y", event))) {
        event.preventDefault();
        void ws.redo();
        return;
      }
      const nudge = NUDGES.find((action) => matches(shortcuts[action], event));
      if (nudge) {
        event.preventDefault();
        const [dx, dy] = NUDGE_DIRECTIONS[nudge];
        const step = event.shiftKey ? NUDGE_FAST : NUDGE;
        // With a block selected these move it; otherwise they scroll the canvas.
        if (!nudgeBlock(dx * step, dy * step) && scroll.current) {
          const el = scroll.current;
          el.scrollBy({ left: dx * el.clientWidth * (event.shiftKey ? 0.5 : 0.1), top: dy * el.clientHeight * (event.shiftKey ? 0.5 : 0.1) });
        }
        return;
      }
      if (matches(shortcuts.free_transform, event)) {
        event.preventDefault();
        if (!ws.blockId) return;
        if (ws.tool !== "select") ws.setTool("select");
        ws.setFreeTransform(!ws.freeTransform);
        return;
      }
      // Enter or Esc ends a free transform (each corner was saved as it was dropped), as in Photoshop.
      if (ws.freeTransform && (event.key === "Enter" || event.key === "Escape")) {
        event.preventDefault();
        ws.setFreeTransform(false);
        return;
      }
      const resize = BRUSH_SIZES.find((a) => matches(shortcuts[a], event));
      if (resize && isBrushTool(ws.tool) && page) {
        event.preventDefault();
        ws.setBrush({ ...ws.brush, diameter: stepBrush(ws.brush.diameter, resize === "brush_larger" ? 1 : -1, maxBrush(page.width, page.height)) });
        return;
      }
      const action = ([...TOOLS, "fit"] as ShortcutAction[]).find((a) => matches(shortcuts[a], event));
      if (action === "fit") {
        event.preventDefault();
        return fit();
      }
      if (action) {
        event.preventDefault();
        return ws.setTool(action as Tool);
      }
      if (mod || event.altKey) return;
      const key = event.key.toLowerCase();
      if (event.key === "Delete" || event.key === "Backspace") {
        if (ws.blockId) void ws.deleteBlock(ws.blockId);
        else if (ws.rasterId) void ws.deleteLayer(ws.rasterId);
      }
      if (event.key === "Enter" && ws.blockId) {
        event.preventDefault();
        setEditing(ws.blockId);
      }
      if (event.key === "Escape") {
        // With Rotate View, as with Photoshop's Reset View, Esc turns the view upright again.
        if (ws.tool === "rotate" && turnRef.current) setTurn(0);
        else if (selection) setSelection(null);
        else {
          ws.selectBlock(undefined);
          ws.selectRaster(undefined);
        }
      }
      if (key === "1") ws.setView("source");
      if (key === "2") ws.setView("cleanup");
      if (key === "3") ws.setView("render");
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("keyup", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("keyup", onKey);
    };
  }, [ws, page, fit, nudgeBlock, selection]);

  // Ctrl+V adds the clipboard's images as pages; text fields and dialogs keep their own paste.
  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      const target = event.target instanceof Element ? event.target : null;
      if (target?.closest("input, textarea, [contenteditable], [role=dialog], [role=alertdialog]")) return;
      if (!event.clipboardData?.files.length) return;
      event.preventDefault();
      void ws.uploadPages(event.clipboardData.files, addTo?.id);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [ws, addTo?.id]);

  // Ctrl + wheel zooms at the cursor, Alt + wheel sizes the brush; plain wheel scrolls.
  useEffect(() => {
    const el = scroll.current;
    if (!el || !page) return;
    const onWheel = (event: WheelEvent) => {
      if (event.altKey && isBrushTool(ws.tool)) {
        event.preventDefault();
        ws.setBrush({ ...ws.brush, diameter: stepBrush(ws.brush.diameter, event.deltaY < 0 ? 1 : -1, maxBrush(page.width, page.height)) });
        return;
      }
      if (!event.ctrlKey && !event.metaKey) return;
      event.preventDefault();
      anchor.current = { point: toImage(event), client: { x: event.clientX, y: event.clientY } };
      setZoom((current) => clamp(current * Math.exp(-event.deltaY * 0.0015), MIN_ZOOM, MAX_ZOOM));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [page, ws, toImage]);

  // Touch: two fingers pinch to zoom and pan, whatever the tool (a stroke one finger began is
  // dropped); one finger on the margin around the page pans it. The browser's own touch panning
  // and zooming are off here, so they do not fight the tools.
  useEffect(() => {
    const el = scroll.current;
    if (!el || !hasPage) return;
    el.style.touchAction = "none";
    const fingers = new Map<number, Pt>();
    let pinch: { distance: number; zoom: number; point: Pt; mid: Pt } | null = null;
    let drag: { client: Pt; scroll: Pt } | null = null;
    const pair = () => {
      const [a, b] = [...fingers.values()];
      return { mid: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }, distance: Math.max(1, Math.hypot(a.x - b.x, a.y - b.y)) };
    };
    const down = (event: PointerEvent) => {
      if (event.pointerType !== "touch") return;
      fingers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      if (fingers.size === 1 && !svg.current?.contains(event.target as Node)) {
        drag = { client: { x: event.clientX, y: event.clientY }, scroll: { x: el.scrollLeft, y: el.scrollTop } };
        return;
      }
      if (fingers.size === 2) {
        touchState.current.cancelGesture();
        drag = null;
        const { mid, distance } = pair();
        pinch = { distance, zoom: touchState.current.zoom, point: touchState.current.toImage({ clientX: mid.x, clientY: mid.y }), mid };
      }
      if (fingers.size >= 2) {
        event.stopPropagation();
        event.preventDefault();
      }
    };
    const move = (event: PointerEvent) => {
      if (!fingers.has(event.pointerId)) return;
      fingers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      if (drag) {
        el.scrollLeft = drag.scroll.x - (event.clientX - drag.client.x);
        el.scrollTop = drag.scroll.y - (event.clientY - drag.client.y);
        return;
      }
      if (!pinch || fingers.size < 2) return;
      event.stopPropagation();
      const { mid, distance } = pair();
      const next = clamp(pinch.zoom * (distance / pinch.distance), MIN_ZOOM, MAX_ZOOM);
      if (Math.abs(next - touchState.current.zoom) > 1e-4) {
        // The page point under the fingers at the start stays under their midpoint.
        anchor.current = { point: pinch.point, client: mid };
        setZoom(next);
      } else {
        el.scrollLeft -= mid.x - pinch.mid.x;
        el.scrollTop -= mid.y - pinch.mid.y;
      }
      pinch.mid = mid;
    };
    const up = (event: PointerEvent) => {
      if (!fingers.delete(event.pointerId)) return;
      if (pinch) event.stopPropagation();
      if (fingers.size < 2) pinch = null;
      if (fingers.size === 0) drag = null;
    };
    el.addEventListener("pointerdown", down, { capture: true });
    el.addEventListener("pointermove", move, { capture: true });
    el.addEventListener("pointerup", up, { capture: true });
    el.addEventListener("pointercancel", up, { capture: true });
    return () => {
      el.style.touchAction = "";
      el.removeEventListener("pointerdown", down, { capture: true });
      el.removeEventListener("pointermove", move, { capture: true });
      el.removeEventListener("pointerup", up, { capture: true });
      el.removeEventListener("pointercancel", up, { capture: true });
    };
  }, [hasPage]);

  // Strokes are stamped as round dabs, so pen pressure can set each dab's size and opacity (Photoshop's
  // Shape Dynamics and Transfer). A mouse presses fully: solid strokes of the set size, as before.
  const strokeTo = (canvas: HTMLCanvasElement, tool: "draw" | "eraser" | "clone" | "remove" | "decensor", from: Sample, to: Sample) => {
    const context = canvas.getContext("2d");
    if (!context) return;
    const clone = tool === "clone" ? cloneStroke.current : null;
    const { diameter, color, pressureSize, pressureOpacity } = ws.brush;
    // The remove mask marks where to inpaint, so pressure leaves it solid.
    const pen = tool !== "remove" && tool !== "decensor";
    const sizeAt = (pressure: number) => Math.max(1, diameter * (pen && pressureSize ? pressure : 1));
    const alphaAt = (pressure: number) => dabAlpha(pen && pressureOpacity ? pressure : 1);
    context.save();
    context.globalCompositeOperation = tool === "eraser" ? "destination-out" : "source-over";
    // The remove mask is drawn opaque red for display; finishStroke turns its coverage white.
    context.fillStyle = tool === "draw" ? color : !pen ? "#e5484d" : "#ffffff";
    let box = strokeBox.current;
    const dab = (x: number, y: number, pressure: number) => {
      const r = sizeAt(pressure) / 2;
      if (clone) stampClone(context, clone, x, y, r, alphaAt(pressure));
      else {
        context.globalAlpha = alphaAt(pressure);
        context.beginPath();
        context.arc(x, y, r, 0, Math.PI * 2);
        context.fill();
      }
      const edge = r + 2; // and its antialiased edge
      box = box
        ? { x: Math.min(box.x, x - edge), y: Math.min(box.y, y - edge), width: Math.max(box.x + box.width, x + edge) - Math.min(box.x, x - edge), height: Math.max(box.y + box.height, y + edge) - Math.min(box.y, y - edge) }
        : { x: x - edge, y: y - edge, width: 2 * edge, height: 2 * edge };
    };
    const length = Math.hypot(to.x - from.x, to.y - from.y);
    if (length === 0) {
      dab(to.x, to.y, to.pressure);
      strokeCarry.current = sizeAt(to.pressure) * DAB_SPACING;
    } else {
      // A dab every DAB_SPACING of the brush size along the segment; the rest carries into the next one.
      let at = strokeCarry.current;
      while (at <= length) {
        const t = at / length;
        const pressure = from.pressure + (to.pressure - from.pressure) * t;
        dab(from.x + (to.x - from.x) * t, from.y + (to.y - from.y) * t, pressure);
        at += Math.max(0.5, sizeAt(pressure) * DAB_SPACING);
      }
      strokeCarry.current = at - length;
    }
    context.restore();
    strokeBox.current = box;
    if (clone && cloneMark.current) cloneMark.current.setAttribute("transform", `translate(${to.x + clone.offset.x} ${to.y + clone.offset.y})`);
  };

  // One clone-stamp dab at (x, y), radius r: the sample under the source, faded past the hardness, adds to
  // the stroke's coverage, and the layer under the dab is redrawn as it was with the stroke over it at the
  // stamp's opacity (so a stroke never builds up past its opacity, as in Photoshop).
  const stampClone = (context: CanvasRenderingContext2D, clone: NonNullable<typeof cloneStroke.current>, x: number, y: number, r: number, alpha: number) => {
    const size = Math.ceil(2 * r) + 2;
    const dabCanvas = (cloneDab.current ??= document.createElement("canvas"));
    if (dabCanvas.width < size || dabCanvas.height < size) {
      dabCanvas.width = Math.max(size, dabCanvas.width);
      dabCanvas.height = Math.max(size, dabCanvas.height);
    }
    const d = dabCanvas.getContext("2d")!;
    const half = size / 2;
    d.save();
    d.clearRect(0, 0, size, size);
    d.drawImage(clone.sample, x + clone.offset.x - half, y + clone.offset.y - half, size, size, 0, 0, size, size);
    d.globalCompositeOperation = "destination-in";
    const fade = d.createRadialGradient(half, half, 0, half, half, Math.max(r, 0.5));
    fade.addColorStop(0, `rgba(0,0,0,${alpha})`);
    fade.addColorStop(Math.min(0.999, Math.max(0, clone.hardness)), `rgba(0,0,0,${alpha})`);
    fade.addColorStop(1, "rgba(0,0,0,0)");
    d.fillStyle = fade;
    d.fillRect(0, 0, size, size);
    d.restore();
    const left = Math.floor(x - half);
    const top = Math.floor(y - half);
    clone.buffer.getContext("2d")!.drawImage(dabCanvas, 0, 0, size, size, x - half, y - half, size, size);
    const w = size + 2;
    context.save();
    context.globalCompositeOperation = "source-over";
    context.globalAlpha = 1;
    context.clearRect(left, top, w, w);
    context.drawImage(clone.before, left, top, w, w, left, top, w, w);
    context.globalAlpha = clone.opacity;
    context.drawImage(clone.buffer, left, top, w, w, left, top, w, w);
    context.restore();
  };

  // A page-sized canvas holding the page as shown (art, text and visible layers), or just `layer`.
  const sampleCanvas = (layer: HTMLCanvasElement | null): HTMLCanvasElement | null => {
    if (!page) return null;
    const out = document.createElement("canvas");
    out.width = page.width;
    out.height = page.height;
    const context = out.getContext("2d")!;
    if (layer) {
      context.drawImage(layer, 0, 0);
      return out;
    }
    if (!baseImage.current) return null;
    context.drawImage(baseImage.current, 0, 0, page.width, page.height);
    if (textImage.current) context.drawImage(textImage.current, 0, 0, page.width, page.height);
    if (showLayers) for (const raster of rasters) if (raster.visible) {
      const canvas = layerCanvases.current.get(raster.id);
      if (!canvas) continue;
      context.globalAlpha = raster.opacity || 1;
      context.drawImage(canvas, 0, 0);
    }
    return out;
  };

  const finishStroke = async (stroke: Extract<Gesture, { kind: "stroke" }>) => {
    if (!page) return;
    if (stroke.tool === "remove" || stroke.tool === "decensor") {
      // White strokes on black, page-sized: the inpainter repaints only where the user painted.
      const out = document.createElement("canvas");
      out.width = page.width;
      out.height = page.height;
      const context = out.getContext("2d")!;
      context.drawImage(stroke.target, 0, 0);
      context.globalCompositeOperation = "source-in";
      context.fillStyle = "#ffffff";
      context.fillRect(0, 0, out.width, out.height);
      context.globalCompositeOperation = "destination-over";
      context.fillStyle = "#000000";
      context.fillRect(0, 0, out.width, out.height);
      setMaskDirty(true);
      // While a run goes, the stroke's job goes first in it; its mask clears once that job is done.
      const joined = ws.job?.status === "running";
      void ws.run({ kind: "only", stage: stroke.tool === "remove" ? "inpainting" : "decensor", scope: "page", mask: await toPng(out) }).then(() => {
        if (!joined) return; // a run of its own: cleared when the run ends (below)
        const context = mask.current?.getContext("2d");
        if (context && mask.current) context.clearRect(0, 0, mask.current.width, mask.current.height);
        setMaskDirty(false);
      });
      return;
    }
    if (stroke.tool === "clone") cloneStroke.current = null;
    const kind = stroke.layer?.kind === "cleanup" ? "cleanup" : "paint";
    const pixels = pixelsOf(stroke.target);
    pixels.drawing--;
    const box = strokeBox.current ?? { x: 0, y: 0, width: page.width, height: page.height };
    const patch = pixels.ready.then(() => patchOf(stroke.target, box));
    const save = saveQueue.current.then(async () => {
      const { png, at } = await patch;
      const saved = await ws.setRasterLayer(kind, stroke.target === pendingPaint.current ? undefined : stroke.layer?.id, png, at);
      if (!saved) return;
      const id = stroke.target === pendingPaint.current ? [...saved.rasterLayers].reverse().find((l) => l.kind === "paint")?.id : stroke.layer?.id;
      const canvas = id && layerCanvases.current.get(id);
      if (canvas) pixelsOf(canvas).shown = assetVersion(saved, `layer:${id}`);
    });
    saveQueue.current = save.catch(() => { });
    try {
      await save;
    } finally {
      pixels.busy--;
    }
    if (stroke.target === pendingPaint.current) adoptPending();
  };

  // The first strokes on a page go to `pendingPaint` until their save creates the paint layer; its
  // canvas takes them over when it appears, or when the stroke in progress ends (never just a clear,
  // which would drop a stroke begun meanwhile). Left on `pendingPaint`, they would outlive an undo.
  const adoptPending = () => {
    const pending = pendingPaint.current;
    const layer = paintLayerRef.current;
    const target = layer && layerCanvases.current.get(layer.id);
    if (!pending || !target || !pendingDirty.current || pixelsOf(pending).drawing > 0) return;
    target.getContext("2d")!.drawImage(pending, 0, 0);
    const pixels = pixelsOf(target);
    pixels.strokes++; // its first fetch predates these strokes
    if (!pixels.loaded) pixels.markLoaded();
    pending.getContext("2d")!.clearRect(0, 0, pending.width, pending.height);
    pendingDirty.current = false;
  };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useLayoutEffect(() => adoptPending(), [paintLayer?.id]);

  // The selection as a page-sized mask (white inside), sent with the prompt to the fill model.
  const generateFill = async () => {
    if (!page || !selection || filling) return;
    const out = document.createElement("canvas");
    out.width = page.width;
    out.height = page.height;
    const context = out.getContext("2d")!;
    context.fillStyle = "#000000";
    context.fillRect(0, 0, out.width, out.height);
    context.fillStyle = "#ffffff";
    context.beginPath();
    selection.points.forEach((p, i) => (i === 0 ? context.moveTo(p.x, p.y) : context.lineTo(p.x, p.y)));
    context.closePath();
    context.fill();
    // Generate again keeps comparing with the artwork from before the first fill.
    if (comparison?.selection !== selection) {
      const before = snapshot(boundsOf(selection.points));
      setComparison(before && { selection, ...before, ready: false, position: 0.5 });
    }
    setFilling(true);
    // While a run goes, the fill goes first in it (Next) and the run carries on after.
    setFillJoined(ws.job?.status === "running");
    try {
      const ok = await ws.run({ kind: "only", stage: "inpainting", scope: "page", mask: await toPng(out), fillPrompt: fillPrompt.trim() });
      // The comparison opens once a fill of its selection has succeeded.
      if (ok) setComparison((c) => (c && c.selection === selection ? { ...c, ready: true } : c));
    } finally {
      setFilling(false);
      setFillJoined(false);
    }
  };

  const sampleColor = (point: Pt) => {
    if (!page || !baseImage.current) return;
    const out = document.createElement("canvas");
    out.width = page.width;
    out.height = page.height;
    const context = out.getContext("2d", { willReadFrequently: true })!;
    context.drawImage(baseImage.current, 0, 0, page.width, page.height);
    if (textImage.current) context.drawImage(textImage.current, 0, 0, page.width, page.height);
    if (showLayers) for (const layer of rasters) if (layer.visible) {
      const canvas = layerCanvases.current.get(layer.id);
      if (!canvas) continue;
      context.globalAlpha = layer.opacity || 1;
      context.drawImage(canvas, 0, 0);
    }
    const [r, g, b] = context.getImageData(Math.floor(point.x), Math.floor(point.y), 1, 1).data;
    ws.setBrush({ ...ws.brush, color: `#${[r, g, b].map((v) => v.toString(16).padStart(2, "0")).join("")}` });
  };

  // The page as shown (base image and visible layers) under `bounds`, on whole pixels.
  const snapshot = (bounds: Rect): { bounds: Rect; url: string } | null => {
    if (!page || !baseImage.current) return null;
    const x = Math.max(0, Math.floor(bounds.x));
    const y = Math.max(0, Math.floor(bounds.y));
    const right = Math.min(page.width, Math.ceil(bounds.x + bounds.width));
    const bottom = Math.min(page.height, Math.ceil(bounds.y + bounds.height));
    if (right <= x || bottom <= y) return null;
    const out = document.createElement("canvas");
    out.width = right - x;
    out.height = bottom - y;
    const context = out.getContext("2d")!;
    context.drawImage(baseImage.current, -x, -y, page.width, page.height);
    if (textImage.current) context.drawImage(textImage.current, -x, -y, page.width, page.height);
    if (showLayers) for (const layer of rasters) if (layer.visible) {
      const canvas = layerCanvases.current.get(layer.id);
      if (!canvas) continue;
      context.globalAlpha = layer.opacity || 1;
      context.drawImage(canvas, -x, -y);
    }
    return { bounds: { x, y, width: out.width, height: out.height }, url: out.toDataURL("image/png") };
  };

  // Dragging the comparison divider (or clicking along it) moves it under the pointer.
  const startCompare = (event: ReactPointerEvent) => {
    if (event.button !== 0 || !comparison) return;
    event.stopPropagation();
    svg.current?.setPointerCapture(event.pointerId);
    const bounds = comparison.bounds;
    setComparison({ ...comparison, position: clamp((toImage(event).x - bounds.x) / bounds.width, 0, 1) });
    setGesture({ kind: "compare", bounds });
  };

  const onPointerDown = (event: ReactPointerEvent<SVGSVGElement>) => {
    if (!page) return;
    if (editing) setEditing(null);
    const point = toImage(event);
    // A finger with the Select tool pans the page (a tap on a text frame still selects it, in startMove).
    const fingerPan = event.pointerType === "touch" && ws.tool === "select";
    if (fingerPan) ws.selectBlock(undefined);
    const panning = event.button === 1 || ws.tool === "pan" || spaceHeld || fingerPan;
    if (event.button !== 0 && !panning) return;
    event.preventDefault();
    if (panning && scroll.current) {
      event.currentTarget.setPointerCapture(event.pointerId);
      setGesture({ kind: "pan", client: { x: event.clientX, y: event.clientY }, scroll: { x: scroll.current.scrollLeft, y: scroll.current.scrollTop } });
      return;
    }
    if (ws.tool === "select") {
      // A press on a placed image picks it up; anywhere else lets go of what is selected.
      const image = [...placedLayers].reverse().find((layer) => insidePolygon(point, layer.frame));
      if (image) return startImageMove(event, image);
      ws.selectBlock(undefined);
      if (placed) ws.selectRaster(undefined);
      return;
    }
    if (ws.tool === "rotate") {
      // A double press sets the view upright, as a double click on Photoshop's Rotate View does.
      const now = performance.now();
      if (now - lastTurnPress.current < DOUBLE_PRESS_MS) {
        lastTurnPress.current = 0;
        setTurn(0);
        return;
      }
      lastTurnPress.current = now;
      const bounds = content.current?.getBoundingClientRect();
      if (!bounds) return;
      const center = { x: bounds.left + bounds.width / 2, y: bounds.top + bounds.height / 2 };
      event.currentTarget.setPointerCapture(event.pointerId);
      setGesture({ kind: "turn", center, from: Math.atan2(event.clientY - center.y, event.clientX - center.x), base: turnRef.current });
      return;
    }
    if (ws.tool === "text") {
      // A press on a text types into it where it was pressed, as Photoshop's Type tool does; Shift starts a new one over it.
      const over = event.shiftKey ? undefined : [...page.blocks].reverse().find((block) => block.frame.length >= 3 && insidePolygon(point, block.frame));
      if (over) {
        ws.selectBlock(over.layerId);
        setEditing(over.layerId);
        return;
      }
      event.currentTarget.setPointerCapture(event.pointerId);
      setGesture({ kind: "text", start: point, rect: { ...point, width: 0, height: 0 } });
      return;
    }
    if (ws.tool === "color_picker") return sampleColor(point);
    if (ws.tool === "fill") {
      if (filling) return; // the running fill keeps its selection
      const start = clampPoint(point);
      event.currentTarget.setPointerCapture(event.pointerId);
      setSelection(null);
      setGesture({ kind: "select", shape: ws.fillShape, start, points: [start] });
      return;
    }
    if (ws.tool === "clone" && event.altKey) {
      // Alt + click sets where the stamp copies from, as in Photoshop; the next stroke starts aligned afresh.
      setCloneSource({ pageId: page.id, at: point });
      cloneOffset.current = null;
      return;
    }
    if (ws.tool === "clone" && cloneSource?.pageId !== page.id) {
      ws.reportError("Alt + click where the clone stamp should copy from, then paint.");
      return;
    }
    if (ws.tool === "draw" || ws.tool === "eraser" || ws.tool === "clone" || ws.tool === "remove" || ws.tool === "decensor") {
      const masking = ws.tool === "remove" || ws.tool === "decensor";
      let target: HTMLCanvasElement | null | undefined;
      let layer: RasterLayer | undefined;
      if (!masking) adoptPending();
      const selectedRaster = rasters.find((r) => r.id === ws.rasterId);
      if (masking) target = mask.current;
      else if ((ws.tool === "draw" || ws.tool === "clone") && !selectedRaster) {
        // No layer selected: the newest paint layer, created by the first stroke if there is none.
        layer = paintLayer;
        // Until the paint layer's canvas has taken them over, strokes keep going where the first ones are.
        target = layer && !pendingDirty.current ? layerCanvases.current.get(layer.id) : pendingPaint.current;
      } else {
        // As in Photoshop, the brush and eraser work on the selected layer.
        layer = selectedRaster ?? paintLayer;
        if (!layer) {
          ws.reportError("Select a paint or cleanup layer in Layers before using the eraser.");
          return;
        }
        target = layerCanvases.current.get(layer.id);
      }
      if (layer && !layer.visible) {
        ws.reportError(`${layer.name} is hidden. Show it in Layers to paint on it.`);
        return;
      }
      if (!target) return;
      if (ws.tool === "clone" && cloneSource) {
        const sample = sampleCanvas((ws.brush.cloneAll ?? true) ? null : target);
        const before = sampleCanvas(target);
        if (!sample || !before) return;
        const buffer = document.createElement("canvas");
        buffer.width = page.width;
        buffer.height = page.height;
        // Aligned keeps the first stroke's offset; otherwise every stroke starts copying at the source.
        const aligned = ws.brush.cloneAligned ?? true;
        const offset = aligned && cloneOffset.current ? cloneOffset.current : { x: cloneSource.at.x - point.x, y: cloneSource.at.y - point.y };
        if (aligned) cloneOffset.current = offset;
        cloneStroke.current = { sample, before, buffer, offset, opacity: ws.brush.opacity ?? 1, hardness: ws.brush.hardness ?? 1 };
      }
      event.currentTarget.setPointerCapture(event.pointerId);
      if (!masking) {
        const pixels = pixelsOf(target);
        pixels.strokes++;
        pixels.drawing++;
        pixels.busy++;
        if (target === pendingPaint.current) {
          pixels.markLoaded(); // nothing on the server to wait for
          pendingDirty.current = true;
        }
      }
      strokeBox.current = null;
      const first = { ...point, pressure: pressureOf(event.nativeEvent) };
      strokeTo(target, ws.tool, first, first);
      strokeLast.current = first;
      setGesture({ kind: "stroke", tool: ws.tool, target, layer });
    }
  };

  const startMove = (event: ReactPointerEvent, block: TextBlock) => {
    if (event.button !== 0 || ws.tool !== "select" || spaceHeld || block.frame.length < 3) return;
    event.stopPropagation();
    // A second press on the same block soon after the first edits its text on the canvas. (The first press
    // captures the pointer, so the browser's dblclick goes to the canvas, not the block.)
    const now = performance.now();
    const previous = lastPress.current;
    lastPress.current = { id: block.layerId, at: now };
    if (previous && previous.id === block.layerId && now - previous.at < DOUBLE_PRESS_MS) {
      lastPress.current = null;
      event.preventDefault(); // the mousedown that follows would take the focus from the editor just opened
      // The Type tool types into it, as a double click with Photoshop's Move tool picks it.
      ws.selectBlock(block.layerId);
      ws.setTool("text");
      setEditing(block.layerId);
      return;
    }
    ws.selectBlock(block.layerId);
    svg.current?.setPointerCapture(event.pointerId);
    const origin = block.frame.map((p) => ({ x: p.x, y: p.y }));
    dragDelta.current = { x: 0, y: 0 };
    // With Alt held at the press the drag carries a copy, as Photoshop's Move tool does; the block stays.
    setGesture({ kind: "move", id: block.layerId, start: toImage(event), origin, points: origin, copy: event.altKey || undefined });
  };

  const startImageMove = (event: ReactPointerEvent, layer: RasterLayer) => {
    if (event.button !== 0 || ws.tool !== "select" || spaceHeld) return;
    event.stopPropagation();
    ws.selectRaster(layer.id);
    svg.current?.setPointerCapture(event.pointerId);
    // From where it is shown, which may be ahead of the saved frame.
    const origin = (nudge?.id === layer.id ? nudge.points : layer.frame).map((p) => ({ x: p.x, y: p.y }));
    setGesture({ kind: "move", id: layer.id, start: toImage(event), origin, points: origin, image: true });
  };

  // Text being typed moves with a drag from just outside it, or with Ctrl held (the editor's own press is the caret's).
  const startTypeMove = (event: ReactPointerEvent, block: TextBlock) => {
    if (event.button !== 0 || block.frame.length < 3) return;
    event.preventDefault();
    event.stopPropagation();
    svg.current?.setPointerCapture(event.pointerId);
    const origin = block.frame.map((p) => ({ x: p.x, y: p.y }));
    dragDelta.current = { x: 0, y: 0 };
    setGesture({ kind: "move", id: block.layerId, start: toImage(event), origin, points: origin });
  };

  // A copy of a block at `frame`: its text, formatting and style, in a block of its own.
  const copyBlock = async (block: TextBlock, frame: Pt[]) => {
    const id = await ws.createBlock(boundsOf(frame));
    if (!id) return;
    const style = block.typography;
    const keys = ["preferredFont", "fontWeight", "fontStyle", "size", "autoFit", "color", "strokeColor", "strokeWidth", "alignment", "style", "fillGradient", "strokeGradient", "tracking", "lineHeight"] as const;
    // A writing mode the pipeline only guessed is not carried over (see the type bar).
    const copied: Partial<Typography> = style ? { ...Object.fromEntries(keys.filter((key) => style[key] !== undefined).map((key) => [key, style[key]])), ...(style.authored ? { writingMode: style.writingMode } : {}) } : {};
    await ws.updateBlock(id, {
      translation: block.translation ?? undefined,
      translationStyles: block.translationStyles,
      typography: style ? ({ ...DEFAULT_TYPOGRAPHY, ...copied } as Typography) : undefined,
      typographyFields: style ? typographyFields(copied) : undefined,
      frame,
    });
  };

  const startTransform = (event: ReactPointerEvent, block: Framed, mode: "resize" | "rotate", handle: number) => {
    if (event.button !== 0 || block.frame.length < 3) return;
    event.stopPropagation();
    svg.current?.setPointerCapture(event.pointerId);
    const { box, quad } = orientedBox(block.frame);
    // Rotating a free-form outline turns it into its box: only a rectangle carries an angle to the renderer.
    const origin = mode === "rotate" && !quad ? boxCorners(box) : block.frame.map((p) => ({ x: p.x, y: p.y }));
    // So its text is lifted as the box would lay it out, to be turned while it rotates.
    const turning = mode === "rotate" ? liftAsBox(block) : null;
    if (turning) {
      movingRef.current = block.layerId; // a prefetched lift arrives before the gesture renders
      const key = `${pageId}/${block.layerId}@${baseVersion}#box`;
      void turning.then((found) => found && movingRef.current === block.layerId && setLift({ ...found, id: block.layerId, key, box, quad: true }));
    }
    setGesture({ kind: "transform", id: block.layerId, mode, handle, box, origin, start: toImage(event), points: origin, readout: "", image: rasters.some((layer) => layer.id === block.layerId) || undefined });
  };

  // Free transform: a corner of the box drags freely (Photoshop's Ctrl-drag), or with Alt in perspective.
  const startDistort = (event: ReactPointerEvent, block: TextBlock, handle: number) => {
    if (event.button !== 0 || block.frame.length < 3) return;
    event.stopPropagation();
    svg.current?.setPointerCapture(event.pointerId);
    const { box } = orientedBox(block.frame);
    const origin = blockCorners(block);
    setGesture({ kind: "distort", id: block.layerId, handle, box, origin, corners: origin });
  };

  // Warp text: the handle above the box sets the bend (the panel sets the shape).
  const startBend = (event: ReactPointerEvent, block: TextBlock) => {
    if (event.button !== 0 || block.frame.length < 3) return;
    event.stopPropagation();
    svg.current?.setPointerCapture(event.pointerId);
    const { box } = orientedBox(block.frame);
    const bend = block.warp?.bend ?? 0;
    setGesture({ kind: "bend", id: block.layerId, box, style: block.warp?.style || "arc", origin: bend, bend });
  };

  // Esc drops a transform in progress, as in Photoshop.
  const transforming = gesture?.kind === "transform" || gesture?.kind === "distort" || gesture?.kind === "bend";
  useEffect(() => {
    if (!transforming) return;
    const cancel = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      event.stopImmediatePropagation(); // Esc here only cancels; the selection stays
      setGesture(null);
    };
    window.addEventListener("keydown", cancel, true);
    return () => window.removeEventListener("keydown", cancel, true);
  }, [transforming]);

  const panning = ws.tool === "pan" || spaceHeld || gesture?.kind === "pan";
  const brushCursor = isBrushTool(ws.tool) && !panning;
  const osRing = brushCursor ? ringCursor(ws.brush.diameter * zoom) : null;
  const moveRing = (point: Pt | null) => {
    cursor.current = point;
    const ring = brushRing.current;
    if (ring) Object.assign(ring.style, ringPlacement(point, ws.brush.diameter, zoom));
  };

  const onPointerMove = (event: ReactPointerEvent<SVGSVGElement>) => {
    const point = toImage(event);
    if (brushCursor) moveRing(point);
    if (!gesture) return;
    // The pointer is captured for the gesture, so keep its moves from the document listeners
    // (the panel resizer hit-tests every panel on each document pointermove, forcing a layout).
    event.stopPropagation();
    if (gesture.kind === "pan" && scroll.current) {
      scroll.current.scrollLeft = gesture.scroll.x - (event.clientX - gesture.client.x);
      scroll.current.scrollTop = gesture.scroll.y - (event.clientY - gesture.client.y);
    } else if (gesture.kind === "stroke") {
      const events = event.nativeEvent.getCoalescedEvents?.() ?? [event.nativeEvent];
      for (const sample of events.length ? events : [event.nativeEvent]) {
        const next = { ...toImage(sample), pressure: pressureOf(sample) };
        strokeTo(gesture.target, gesture.tool, strokeLast.current, next);
        strokeLast.current = next;
      }
    } else if (gesture.kind === "turn") {
      // About the page's center, by the pointer's sweep; Shift snaps the view to 15 degrees.
      let angle = gesture.base + Math.atan2(event.clientY - gesture.center.y, event.clientX - gesture.center.x) - gesture.from;
      if (event.shiftKey) angle = Math.round(angle / ROTATE_SNAP) * ROTATE_SNAP;
      setTurn(Math.atan2(Math.sin(angle), Math.cos(angle)));
    } else if (gesture.kind === "move" && page) {
      // Keep the whole block on the page, as the arrow keys do; Shift keeps the drag along an axis or a diagonal.
      const by = { x: point.x - gesture.start.x, y: point.y - gesture.start.y };
      const along = event.shiftKey ? stepped(by) : by;
      const { x: dx, y: dy } = movedBy(gesture.origin, along, page, gesture.image);
      if (gesture.image) {
        // Whole pixels: an image at its own size stays as sharp as it was placed.
        setGesture({ ...gesture, points: gesture.origin.map((p) => ({ x: p.x + Math.round(dx), y: p.y + Math.round(dy) })) });
        return;
      }
      dragDelta.current = { x: dx, y: dy };
      if (dragLayer.current) dragLayer.current.style.transform = `translate(${dx * zoom}px, ${dy * zoom}px)`;
      if (editorLayer.current) editorLayer.current.style.transform = `translate(${dx * zoom}px, ${dy * zoom}px)`;
      if (liftText.current && lifted) liftText.current.style.transform = liftTransform();
    } else if (gesture.kind === "transform") {
      const { box } = gesture;
      if (gesture.mode === "rotate") {
        // Turn about the center by the pointer's sweep; Shift snaps the result to 15 degrees.
        const sweep = Math.atan2(point.y - box.cy, point.x - box.cx) - Math.atan2(gesture.start.y - box.cy, gesture.start.x - box.cx);
        let angle = box.angle + sweep;
        if (event.shiftKey) angle = Math.round(angle / ROTATE_SNAP) * ROTATE_SNAP;
        const turned = { ...box, angle };
        setGesture({ ...gesture, points: mapPoints(gesture.origin, box, turned), readout: `${degrees(angle)}°` });
      } else {
        // A placed image keeps its proportions unless Shift is held, as in Photoshop's Free Transform; text reflows in its box.
        const next = resizeBox(box, gesture.handle, gesture.image ? point : clampPoint(point), gesture.image ? !event.shiftKey : event.shiftKey, event.altKey);
        setGesture({ ...gesture, points: mapPoints(gesture.origin, box, next), readout: `${Math.round(next.w)} × ${Math.round(next.h)}` });
      }
    } else if (gesture.kind === "distort") {
      const { box, handle, origin } = gesture;
      const local = toLocal(point, box);
      let at = { x: local.x / box.w + 0.5, y: local.y / box.h + 0.5 };
      const corners = origin.map((p) => ({ ...p }));
      if (event.altKey) {
        // Perspective: the corner moves along one side and the corner across that side moves the other way.
        const du = at.x - origin[handle].x;
        const dv = at.y - origin[handle].y;
        if (Math.abs(du) >= Math.abs(dv)) {
          const partner = [1, 0, 3, 2][handle];
          at = { x: at.x, y: origin[handle].y };
          corners[partner] = { x: origin[partner].x - du, y: origin[partner].y };
        } else {
          const partner = [3, 2, 1, 0][handle];
          at = { x: origin[handle].x, y: at.y };
          corners[partner] = { x: origin[partner].x, y: origin[partner].y - dv };
        }
      }
      corners[handle] = at;
      setGesture({ ...gesture, corners });
    } else if (gesture.kind === "bend") {
      // Up from the box's top edge bends the text up, a full bend at half its height; Shift steps by 10%.
      const local = toLocal(point, gesture.box);
      let bend = clamp(-(local.y + gesture.box.h / 2) / (gesture.box.h * 0.5), -1, 1);
      if (event.shiftKey) bend = Math.round(bend * 10) / 10;
      setGesture({ ...gesture, bend });
    } else if (gesture.kind === "text") {
      const x = Math.min(point.x, gesture.start.x);
      const y = Math.min(point.y, gesture.start.y);
      setGesture({ ...gesture, rect: { x, y, width: Math.abs(point.x - gesture.start.x), height: Math.abs(point.y - gesture.start.y) } });
    } else if (gesture.kind === "compare") {
      const position = clamp((point.x - gesture.bounds.x) / gesture.bounds.width, 0, 1);
      setComparison((current) => current && { ...current, position });
    } else if (gesture.kind === "select") {
      const target = clampPoint(point);
      if (gesture.shape === "rect") return setGesture({ ...gesture, points: rectPoints(gesture.start, target) });
      // The lasso keeps a point per screen pixel or two of travel.
      const last = gesture.points[gesture.points.length - 1];
      if (Math.hypot(target.x - last.x, target.y - last.y) * zoom >= 2) setGesture({ ...gesture, points: [...gesture.points, target] });
    }
  };

  const cancelGesture = () => {
    // A cancelled stroke is not saved; its canvas stops counting it.
    if (gesture?.kind === "stroke" && gesture.tool !== "remove" && gesture.tool !== "decensor") {
      const pixels = pixelsOf(gesture.target);
      pixels.drawing--;
      pixels.busy--;
      // A cancelled clone stroke puts the layer back as it was.
      const clone = gesture.tool === "clone" ? cloneStroke.current : null;
      if (clone) {
        const context = gesture.target.getContext("2d")!;
        context.clearRect(0, 0, gesture.target.width, gesture.target.height);
        context.drawImage(clone.before, 0, 0);
        cloneStroke.current = null;
      }
    }
    if (editorLayer.current) editorLayer.current.style.transform = "";
    setGesture(null);
  };
  const touchState = useRef({ cancelGesture, toImage, zoom });
  touchState.current = { cancelGesture, toImage, zoom };

  const onPointerUp = () => {
    if (!gesture) return;
    setGesture(null);
    if (gesture.kind === "pan" || gesture.kind === "compare" || gesture.kind === "turn") return;
    if (gesture.kind === "stroke") return void finishStroke(gesture);
    if (gesture.kind === "text") {
      if (gesture.rect.width > 6 && gesture.rect.height > 6) {
        editCreated.current = true;
        void ws.createBlock(gesture.rect);
      }
      return;
    }
    if (gesture.kind === "select") {
      const bounds = boundsOf(gesture.points);
      const closed = gesture.points.length >= (gesture.shape === "rect" ? 4 : 3);
      if (page && closed && bounds.width >= MIN_SELECTION && bounds.height >= MIN_SELECTION) setSelection({ pageId: page.id, points: gesture.points });
      return;
    }
    if (gesture.kind === "move" && !gesture.image) {
      const { x: dx, y: dy } = dragDelta.current;
      // The editor's own drag shows through the saved frame (the nudge) from here on.
      if (editorLayer.current) editorLayer.current.style.transform = "";
      if (Math.abs(dx) <= 0.01 && Math.abs(dy) <= 0.01) return;
      const moved = gesture.origin.map((p) => ({ x: p.x + dx, y: p.y + dy }));
      const block = gesture.copy ? page?.blocks.find((b) => b.layerId === gesture.id) : undefined;
      if (block) void copyBlock(block, moved);
      else saveFrame(gesture.id, gesture.origin, moved);
      return;
    }
    if (gesture.kind === "distort") {
      const changed = gesture.corners.some((p, i) => Math.abs(p.x - gesture.origin[i].x) > 1e-4 || Math.abs(p.y - gesture.origin[i].y) > 1e-4);
      if (changed) void ws.updateBlock(gesture.id, { distort: isIdentity(gesture.corners) ? [] : gesture.corners });
      return;
    }
    if (gesture.kind === "bend") {
      if (Math.abs(gesture.bend - gesture.origin) > 1e-3) void ws.updateBlock(gesture.id, { warp: Math.abs(gesture.bend) < 0.005 ? null : { style: gesture.style, bend: gesture.bend } });
      return;
    }
    const moved = gesture.points.some((p, i) => Math.abs(p.x - gesture.origin[i].x) > 0.01 || Math.abs(p.y - gesture.origin[i].y) > 0.01);
    if (moved) saveFrame(gesture.id, gesture.origin, gesture.points);
  };

  if (!ws.project) return null;
  // The comparison shows between fills of the current selection, not while one runs.
  const comparing = comparison?.ready && comparison.selection === selection && !filling ? comparison : null;
  const liftAt = liftTransform();
  const svgCursor = panning
    ? gesture?.kind === "pan"
      ? "grabbing"
      : "grab"
    : brushCursor
      ? (osRing ?? "none")
      : ws.tool === "rotate"
        ? ROTATE_CURSOR
        : gesture?.kind === "move" && gesture.copy
          ? "copy"
          : ws.tool === "text" || ws.tool === "fill"
            ? "crosshair"
            : ws.tool === "color_picker"
              ? "copy"
              : "default";
  // The text being typed, where it is now: dragged, resized or just moved, before the saved frame arrives.
  const editFrame = editingBlock
    ? gesture?.kind === "transform" && gesture.id === editingBlock.layerId
      ? gesture.points
      : nudge?.id === editingBlock.layerId
        ? nudge.points
        : editingBlock.frame
    : undefined;

  return (
    <div
      className="relative flex min-h-0 flex-1 flex-col"
      onDragOver={(event) => {
        if (!event.dataTransfer.types.includes("Files")) return;
        event.preventDefault();
        setFileOver(true);
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setFileOver(false);
      }}
      onDrop={(event) => {
        setFileOver(false);
        if (!event.dataTransfer.files.length) return;
        event.preventDefault();
        void ws.uploadPages(event.dataTransfer, addTo?.id);
      }}
    >
      {fileOver && (
        <div className="pointer-events-none absolute inset-2 z-30 flex items-center justify-center rounded-card border border-dashed border-brand bg-hover">
          <span className="inline-flex items-center gap-2 rounded-pill bg-surface-over px-3 py-1.5 text-fg-2 shadow-floating">
            <Upload size={14} />
            Add pages{addTo ? ` to ${addTo.name}` : ""}
          </span>
        </div>
      )}
      {page && !ws.adjustingCuts && <ToolBelt />}
      {page && ws.project && !ws.adjustingCuts && <TypeKeys page={page} projectId={ws.project.id} />}
      {ws.adjustingCuts && strip && chapter && (
        <CutToolbar
          chapterName={chapter.name}
          sliceCount={draftCuts.length + 1}
          cutCount={draftCuts.length}
          adding={addingCut}
          dirty={cutsDirty}
          applying={applyingCuts}
          disabled={ws.job?.status === "running"}
          onToggleAdd={() => setAddingCut((on) => !on)}
          onAuto={() => void autoRestitchChapter()}
          onReset={() => setDraftCuts(baseCuts)}
          onCancel={() => ws.setAdjustingCuts(false)}
          onApply={() => void applyDraftCuts()}
        />
      )}
      {page && turn !== 0 && (
        <button
          type="button"
          className="absolute top-3 right-3 z-20 cursor-pointer rounded-pill bg-surface-over px-2.5 py-1 text-xs font-medium tabular-nums text-fg-2 shadow-floating transition-colors duration-[20ms] ease-in hover:text-fg focus-visible:shadow-focus focus-visible:outline-none"
          onClick={() => setTurn(0)}
          title="Set the view upright (Esc with Rotate View, or double-click it)"
        >
          View {degrees(turn)}° · Reset
        </button>
      )}
      {!page ? (
        <EmptyCanvas />
      ) : (
        <ScrollArea className="flex-1 bg-canvas" scrollbars="both" viewportRef={scroll}>
          <div
            ref={content}
            className="relative"
            style={{
              width: columnWidth * zoom + 2 * padX,
              height: (strip?.height ?? page.height) * zoom + 2 * padY,
              // Rotate View: the page turns about its middle, the scroll area stays as it is.
              transform: turn ? `rotate(${turn}rad)` : undefined,
            }}
          >
            {strip && (
              <StripPages
                strip={strip}
                startIndex={stripWindow[0]}
                endIndex={stripWindow[1]}
                activePageId={page.id}
                projectId={ws.project!.id}
                view={ws.view}
                showBlocks={ws.showBlocks}
                showRegions={ws.showRegions}
                zoom={zoom}
                left={padX}
                top={padY}
                onPointerDown={(event, id) => {
                  if (ws.adjustingCuts) return;
                  if (event.button === 1 || ws.tool === "pan" || spaceHeld) {
                    // Dragging the strip pans it, from any page.
                    if (!scroll.current || !svg.current) return;
                    event.preventDefault();
                    svg.current.setPointerCapture(event.pointerId);
                    setGesture({ kind: "pan", client: { x: event.clientX, y: event.clientY }, scroll: { x: scroll.current.scrollLeft, y: scroll.current.scrollTop } });
                  } else if (event.button === 0 && !holdPage) {
                    showPage(id);
                  }
                }}
              />
            )}
            {!ws.adjustingCuts && (
              <div
                className={cn("absolute", strip ? "" : "rounded-pill bg-surface shadow-floating")}
                style={{ width: page.width * zoom, height: page.height * zoom, left: padX + pageLeft * zoom, top: padY + pageTop * zoom }}
              >
                {!strip && (!url || urlPage !== page.id) && (
                  // Until the page's own image is decoded in single-page mode, its sidebar thumbnail stands in;
                  // in strip mode <StripPages> already displays the full-res slice underneath.
                  <img
                    className="block rounded-[inherit] select-none"
                    src={assetHref(projectId!, page.id, "thumbnail", assetVersion(page, "thumbnail"))}
                    width={page.width * zoom}
                    height={page.height * zoom}
                    alt=""
                    draggable={false}
                  />
                )}
                {url && urlPage === page.id && (
                  <img
                    ref={baseImage}
                    className="block rounded-[inherit] select-none"
                    src={url}
                    width={page.width * zoom}
                    height={page.height * zoom}
                    alt={page.name}
                    draggable={false}
                    onLoad={() => setShown(urlVersion.current)}
                  />
                )}
                {!showLayers && movingImage && imagePoints && (
                  // A placed image being moved, between the art under it and the layers over it; the text goes on top.
                  <div className="pointer-events-none absolute inset-0 overflow-hidden rounded-[inherit]" aria-hidden>
                    {around?.id === movingImage.id && <img className="absolute inset-0 h-full w-full max-w-none select-none" src={around.under} alt="" draggable={false} />}
                    <PlacedPicture projectId={projectId!} page={page} layer={movingImage} points={imagePoints} zoom={zoom} />
                    {around?.id === movingImage.id && around.over && <img className="absolute inset-0 h-full w-full max-w-none select-none" src={around.over} alt="" draggable={false} />}
                  </div>
                )}
                {url && textUrl && urlPage === page.id && (
                  // The render's text as vectors over the art, drawn at the zoomed size rather than scaled up from the page's pixels.
                  <img
                    ref={textImage}
                    className="pointer-events-none absolute inset-0 max-w-none select-none"
                    src={textUrl}
                    width={page.width * zoom}
                    height={page.height * zoom}
                    alt=""
                    draggable={false}
                  />
                )}
                {showLayers &&
                  rasters.map((layer) => (
                    <Fragment key={layer.id}>
                      <LayerCanvas
                        page={page}
                        layer={layer}
                        moving={layer.id === movingImage?.id}
                        onShown={(version) => setLayerShown((current) => (current[layer.id] === version ? current : { ...current, [layer.id]: version }))}
                        projectId={ws.project!.id}
                        version={assetVersion(page, `layer:${layer.id}`)}
                        register={(canvas) => {
                          if (canvas) layerCanvases.current.set(layer.id, canvas);
                          else layerCanvases.current.delete(layer.id);
                        }}
                      />
                      {layer.id === movingImage?.id && imagePoints && (
                        <div className="pointer-events-none absolute inset-0 overflow-hidden rounded-[inherit]" aria-hidden>
                          <PlacedPicture projectId={projectId!} page={page} layer={layer} points={imagePoints} zoom={zoom} />
                        </div>
                      )}
                    </Fragment>
                  ))}
                <canvas ref={pendingPaint} className={layerCanvasClass} width={page.width} height={page.height} />
                <canvas ref={mask} className={cn(layerCanvasClass, "opacity-[0.45]")} width={page.width} height={page.height} />
                {page.assets.includes("censor-mask") && ws.showRegions && (ws.tool === "decensor" || !rasters.some((layer) => layer.kind === "decensor")) && (
                  // The saved censor mask, in the colour of the brush: what a run would reconstruct. Like
                  // the balloon and panel outlines it shows once detected, until the art is rebuilt.
                  <div
                    className={cn(layerCanvasClass, "bg-[#e5484d] opacity-[0.45]")}
                    style={{
                      maskImage: `url("${assetHref(ws.project!.id, page.id, "censor-mask", assetVersion(page, "censor-mask"))}")`,
                      maskMode: "luminance",
                      maskSize: "100% 100%",
                    }}
                  />
                )}
                {comparing && (
                  // The artwork before the fill, cut off at the divider: before on its left, the result on its right.
                  <img
                    className="pointer-events-none absolute select-none"
                    src={comparing.url}
                    alt=""
                    draggable={false}
                    style={{
                      left: comparing.bounds.x * zoom,
                      top: comparing.bounds.y * zoom,
                      width: comparing.bounds.width * zoom,
                      height: comparing.bounds.height * zoom,
                      clipPath: `inset(0 ${(1 - comparing.position) * 100}% 0 0)`,
                    }}
                  />
                )}
                {ws.job?.previews
                  ?.filter((preview) => preview.page === page.id)
                  .map((preview, index, shown) => (
                    // A diffusion model's result so far, laid over its crop until the stage commits.
                    <div
                      key={`${preview.box.x},${preview.box.y},${preview.box.width},${preview.box.height}`}
                      className="pointer-events-none absolute"
                      style={{ left: preview.box.x * zoom, top: preview.box.y * zoom, width: preview.box.width * zoom, height: preview.box.height * zoom }}
                    >
                      <img className="h-full w-full select-none" src={preview.url} alt="" draggable={false} />
                      {index === shown.length - 1 && preview.steps > 0 && (
                        <span className="absolute left-1.5 top-1.5 rounded-pill bg-surface-over px-1.5 py-0.5 text-[11px] font-medium tabular-nums text-fg-2 shadow-floating">
                          {preview.step}/{preview.steps}
                        </span>
                      )}
                    </div>
                  ))}
                {tried && !lifted && (
                  // The text as it would render, over the render as it is now (the other views show no text to hide).
                  <div className="pointer-events-none absolute inset-0 overflow-hidden rounded-[inherit]" aria-hidden data-text-preview>
                    {(ws.view === "render" && !missing ? [tried.under, tried.text] : [tried.text]).map((src, i) => (
                      <img key={i} className="absolute max-w-none select-none" src={src} alt="" draggable={false} style={{ left: tried.x * zoom, top: tried.y * zoom, width: tried.width * zoom, height: tried.height * zoom }} />
                    ))}
                  </div>
                )}
                {lifted && (
                  // The moving or turning block's text lifted off the render, over the render as it is without it.
                  <div className="pointer-events-none absolute inset-0 overflow-hidden rounded-[inherit]" aria-hidden>
                    <img className="absolute max-w-none select-none" src={lifted.under} alt="" draggable={false} style={{ left: lifted.x * zoom, top: lifted.y * zoom, width: lifted.width * zoom, height: lifted.height * zoom }} />
                    <img
                      ref={liftText}
                      className="absolute max-w-none select-none will-change-transform"
                      src={lifted.text}
                      alt=""
                      draggable={false}
                      style={{
                        left: lifted.x * zoom,
                        top: lifted.y * zoom,
                        width: lifted.width * zoom,
                        height: lifted.height * zoom,
                        // Turned about the block's center, where a rotation turns it.
                        transformOrigin: `${(lifted.box.cx - lifted.x) * zoom}px ${(lifted.box.cy - lifted.y) * zoom}px`,
                        transform: liftAt,
                      }}
                    />
                  </div>
                )}
                <svg
                  ref={svg}
                  // touch-none: a pen or finger drag draws instead of scrolling the page (which would cancel the stroke).
                  className="absolute inset-0 h-full w-full touch-none"
                  viewBox={`0 0 ${page.width} ${page.height}`}
                  style={{ cursor: svgCursor }}
                  onPointerDown={onPointerDown}
                  onPointerMove={onPointerMove}
                  onPointerUp={onPointerUp}
                  onPointerLeave={() => !gesture && moveRing(null)}
                  onPointerCancel={cancelGesture}
                >
                  <Overlays
                    page={page}
                    zoom={zoom}
                    gesture={gesture ?? (nudge ? { kind: "move", start: { x: 0, y: 0 }, ...nudge } : null)}
                    dragging={gesture?.kind === "move" && !gesture.copy ? gesture.id : undefined}
                    editing={editing ?? undefined}
                    startMove={startMove}
                    startTransform={startTransform}
                    startDistort={startDistort}
                    startBend={startBend}
                    hoverBlock={hoverBlock}
                  />
                  {placed && ws.tool === "select" && (
                    <ImageOverlay
                      layer={placed}
                      points={movingImage?.id === placed.id && imagePoints ? imagePoints : placed.frame}
                      zoom={zoom}
                      startMove={startImageMove}
                      startTransform={startTransform}
                      readout={gesture?.kind === "transform" && gesture.image ? gesture.readout : undefined}
                    />
                  )}
                  {ws.tool === "clone" && cloneSource?.pageId === page.id && (
                    // Where the stamp copies from: the source, and while painting the point under the brush's sample.
                    <g ref={cloneMark} className="pointer-events-none" transform={`translate(${cloneSource.at.x} ${cloneSource.at.y})`}>
                      <CloneCrosshair zoom={zoom} />
                    </g>
                  )}
                  {gesture?.kind === "select" ? <Marquee points={gesture.points} /> : selection && <Marquee points={selection.points} busy={filling} />}
                  {comparing && <CompareDivider bounds={comparing.bounds} position={comparing.position} zoom={zoom} onPointerDown={startCompare} />}
                </svg>
                {brushCursor && !osRing && (
                  // Too big for a cursor image: a ring on its own compositor layer, moved by transform (inside the SVG, every move repainted all the overlays).
                  <div
                    ref={brushRing}
                    className="pointer-events-none absolute left-0 top-0 rounded-full border-[1.5px] border-[var(--n-950)] shadow-[0_0_1px_white,inset_0_0_1px_white] will-change-transform"
                    style={{ width: ws.brush.diameter * zoom, height: ws.brush.diameter * zoom, ...ringPlacement(cursor.current, ws.brush.diameter, zoom) }}
                    aria-hidden
                  />
                )}
                {gesture?.kind === "move" && (
                  // The transform goes on a wrapper: on the <svg> itself it would re-lay-out the SVG text on every move.
                  <div ref={dragLayer} className="pointer-events-none absolute inset-0 will-change-transform" aria-hidden>
                    <svg className="h-full w-full" viewBox={`0 0 ${page.width} ${page.height}`}>
                      {page.blocks.map((block, index) =>
                        block.layerId === gesture.id ? <BlockOverlay key={block.layerId} block={block} index={index} points={gesture.origin} selected interactive={ws.tool === "select"} zoom={zoom} /> : null,
                      )}
                    </svg>
                  </div>
                )}
                {editingBlock && editFrame && (
                  <>
                    {/* The editor sits in a layer of its own, which a drag of the text moves (see startTypeMove). */}
                    <div ref={editorLayer} className="pointer-events-none absolute inset-0 will-change-transform">
                      <CanvasTextEditor
                        key={editingBlock.layerId}
                        block={editingBlock}
                        frame={editFrame}
                        page={page}
                        projectId={ws.project.id}
                        zoom={zoom}
                        onDone={() => setEditing(null)}
                        onMove={(event) => startTypeMove(event, editingBlock)}
                      />
                    </div>
                    {/* A box text's frame shows its handles while it is typed, which resize the box. */}
                    {editingBlock.layoutKind !== "point" && gesture?.kind !== "move" && <TypeHandles block={editingBlock} frame={editFrame} page={page} zoom={zoom} startTransform={startTransform} />}
                  </>
                )}
                {selection && (!gesture || gesture.kind === "compare") && (
                  <FillPrompt
                    bounds={boundsOf(selection.points)}
                    page={page}
                    zoom={zoom}
                    prompt={fillPrompt}
                    setPrompt={setFillPrompt}
                    filling={filling}
                    joined={fillJoined}
                    compare={comparing ? { position: comparing.position, set: (position) => setComparison((current) => current && { ...current, position }) } : undefined}
                    onGenerate={() => void generateFill()}
                    onCancel={() => (filling ? void ws.stop() : setSelection(null))}
                  />
                )}
              </div>
            )}
            {ws.adjustingCuts && strip && (
              <CutOverlay
                strip={strip}
                cuts={draftCuts}
                adding={addingCut}
                zoom={zoom}
                left={padX}
                top={padY}
                onMove={(index, y) => setDraftCuts((current) => moveCut(current, index, y, strip.height))}
                onAdd={(y) => {
                  setDraftCuts((current) => insertCut(current, y, strip.height) ?? current);
                  setAddingCut(false);
                }}
                onRemove={(index) => setDraftCuts((current) => removeCut(current, index))}
              />
            )}
          </div>
        </ScrollArea>
      )}
      {page && (
        <StatusBar
          zoom={zoom}
          setZoom={setZoom}
          fit={fit}
          fitKey={ws.shortcuts.fit}
          missing={missing}
          width={Math.round(strip?.width ?? page.width)}
          height={Math.round(strip?.height ?? page.height)}
          sliceCount={strip?.items.length}
          reader={
            webtoon
              ? {
                  on: reader,
                  set: (on) => {
                    if (!on && ws.adjustingCuts) ws.setAdjustingCuts(false);
                    setReader(on);
                  },
                }
              : undefined
          }
          cuts={
            webtoon && chapter
              ? {
                  on: ws.adjustingCuts,
                  set: (on) => {
                    if (on && !reader) setReader(true);
                    ws.setAdjustingCuts(on);
                  },
                }
              : undefined
          }
        />
      )}
    </div>
  );
}

// Memoized like the tool belt: a drag re-renders the canvas on every pointer move, not this bar.
const StatusBar = memo(function StatusBar({
  zoom,
  setZoom,
  fit,
  fitKey,
  missing,
  width,
  height,
  sliceCount,
  reader,
  cuts,
}: {
  zoom: number;
  setZoom: (zoom: number) => void;
  fit: () => void;
  fitKey: string;
  missing: boolean;
  width: number;
  height: number;
  /** Strip mode: number of slices stitched into the strip. */
  sliceCount?: number;
  /** Webtoon projects: the strip reader, on or off. */
  reader?: { on: boolean; set: (on: boolean) => void };
  /** Webtoon projects: interactive visual cut-line adjustment mode. */
  cuts?: { on: boolean; set: (on: boolean) => void };
}) {
  return (
    // A phone pinches to zoom; its glass toolbar takes the bottom edge.
    <footer className="flex h-[30px] items-center gap-3 px-3 text-xs tabular-nums text-fg-3 shadow-[inset_0_1px_0_var(--border-soft)] max-md:hidden">
      <div className="flex w-[180px] items-center gap-1">
        <Slider label="Zoom" min={10} max={800} step={5} value={clamp(Math.round(zoom * 100), 10, 800)} onChange={(value) => setZoom(value / 100)} />
        <button className="h-[22px] w-12 cursor-pointer rounded-pill bg-transparent text-xs tabular-nums text-fg hover:bg-hover" title={`Fit (${fitKey.toUpperCase()})`} onClick={fit}>
          {Math.round(zoom * 100)}%
        </button>
      </div>
      {missing && <span className="text-warning">Render not ready: showing the source.</span>}
      <span style={{ flex: 1 }} />
      {cuts && (
        <button
          className="inline-flex h-[22px] cursor-pointer items-center gap-1 rounded-pill bg-transparent px-1.5 text-xs text-fg-3 hover:bg-hover hover:text-fg aria-pressed:bg-brand-weak aria-pressed:text-brand aria-pressed:[&_svg]:text-brand"
          aria-pressed={cuts.on}
          title={cuts.on ? "Finish adjusting cut lines" : "Adjust stitch cut lines visually on the strip"}
          onClick={() => cuts.set(!cuts.on)}
        >
          <Scissors size={14} /> Cuts
        </button>
      )}
      {reader && (
        <button
          className="inline-flex h-[22px] cursor-pointer items-center gap-1 rounded-pill bg-transparent px-1.5 text-xs text-fg-3 hover:bg-hover hover:text-fg aria-pressed:text-fg aria-pressed:[&_svg]:text-brand"
          aria-pressed={reader.on}
          title={reader.on ? "Strip: the chapter's pages joined, read by scrolling. Click for one page at a time." : "One page at a time. Click to join the chapter's pages into one strip."}
          onClick={() => reader.set(!reader.on)}
        >
          <GalleryVertical size={14} /> Strip
        </button>
      )}
      <span>
        {width} × {height} px
        {sliceCount !== undefined && ` · ${sliceCount} ${sliceCount === 1 ? "slice" : "slices"}`}
      </span>
    </footer>
  );
});

/** Viewport-virtualized multi-slice strip view: renders full-res images, cleanup/paint layers,
 * censor masks, and SVG overlays for all slices intersecting the visible viewport (+ ~1 screen buffer).
 * Tops are floored and bottoms ceiled to whole screen pixels so neighboring slices meet seamlessly. */
const StripPages = memo(function StripPages({
  strip,
  startIndex,
  endIndex,
  activePageId,
  projectId,
  view,
  showBlocks,
  showRegions,
  zoom,
  left,
  top,
  onPointerDown,
}: {
  strip: Strip;
  startIndex: number;
  endIndex: number;
  activePageId: string;
  projectId: string;
  view: string;
  showBlocks: boolean;
  showRegions: boolean;
  zoom: number;
  left: number;
  top: number;
  onPointerDown: (event: ReactPointerEvent, pageId: string) => void;
}) {
  const visible = strip.items.slice(Math.max(0, startIndex), Math.min(strip.items.length, endIndex + 1));
  return (
    <>
      <div className="pointer-events-none absolute bg-surface shadow-floating" style={{ left, top, width: strip.width * zoom, height: strip.height * zoom }} />
      {visible.map(({ page, top: y }) => {
        const rendered = view === "render" && hasRenderableWork(page);
        const kind = rendered ? "render-base" : "source";
        const from = Math.floor(y * zoom);
        const heightPx = Math.ceil((y + page.height) * zoom) - from;
        const placed: CSSProperties = { left: left + ((strip.width - page.width) / 2) * zoom, top: top + from, width: page.width * zoom, height: heightPx };
        const isNeighbor = page.id !== activePageId;
        const visibleRasters = view === "cleanup" && isNeighbor ? page.rasterLayers.filter((layer) => layer.visible) : [];
        const showCensor = isNeighbor && showRegions && page.assets.includes("censor-mask") && !page.rasterLayers.some((layer) => layer.kind === "decensor");
        const hasOverlaySvg = isNeighbor && ((showRegions && page.regions.length > 0) || (showBlocks && page.blocks.length > 0));

        return (
          <Fragment key={page.id}>
            <img
              className="absolute max-w-none select-none"
              src={assetHref(projectId, page.id, kind, assetVersion(page, kind))}
              alt={page.name}
              decoding="async"
              draggable={false}
              style={placed}
              onPointerDown={(event) => onPointerDown(event, page.id)}
            />
            {rendered && (
              <img
                className="pointer-events-none absolute max-w-none select-none"
                src={assetHref(projectId, page.id, "render-text", assetVersion(page, "render-text"))}
                alt=""
                decoding="async"
                draggable={false}
                style={{ ...placed, height: page.height * zoom, top: top + y * zoom }}
              />
            )}
            {visibleRasters.map((layer) => (
              <img
                key={layer.id}
                className="pointer-events-none absolute max-w-none select-none"
                src={assetHref(projectId, page.id, `layer:${layer.id}`, assetVersion(page, `layer:${layer.id}`))}
                alt=""
                decoding="async"
                draggable={false}
                style={{ ...placed, opacity: layer.opacity || 1 }}
              />
            ))}
            {showCensor && (
              <div
                className="pointer-events-none absolute bg-[#e5484d] opacity-[0.45]"
                style={{
                  ...placed,
                  maskImage: `url("${assetHref(projectId, page.id, "censor-mask", assetVersion(page, "censor-mask"))}")`,
                  maskMode: "luminance",
                  maskSize: "100% 100%",
                }}
              />
            )}
            {hasOverlaySvg && (
              <svg
                className="pointer-events-none absolute"
                viewBox={`0 0 ${page.width} ${page.height}`}
                style={{ left: placed.left, top: top + y * zoom, width: page.width * zoom, height: page.height * zoom }}
                aria-hidden
              >
                {showRegions &&
                  page.regions
                    .filter((r) => r.kind === REGION_KIND.bubble || r.kind === REGION_KIND.panel)
                    .map((region) => (
                      <polygon
                        key={region.id}
                        className={cn(
                          "fill-none [vector-effect:non-scaling-stroke] stroke-1",
                          region.kind === REGION_KIND.bubble ? "[stroke:var(--overlay-balloon)] [stroke-dasharray:5_4]" : "[stroke:var(--overlay-panel)] [stroke-dasharray:2_4]",
                        )}
                        points={region.polygon.map((p) => `${p.x},${p.y}`).join(" ")}
                      />
                    ))}
                {showBlocks &&
                  page.blocks.map((block) =>
                    block.frame.length >= 3 ? (
                      <polygon
                        key={block.layerId}
                        className={regionClass({
                          selected: false,
                          user: block.translationOrigin === "user" || block.sourceOrigin === "user" || !block.regionId,
                          hidden: !block.visible,
                        })}
                        points={block.frame.map((p) => `${p.x},${p.y}`).join(" ")}
                      />
                    ) : null,
                  )}
              </svg>
            )}
          </Fragment>
        );
      })}
    </>
  );
});

/** Floating bar for visual cut-line adjustment on a webtoon strip. */
function CutToolbar({
  chapterName,
  sliceCount,
  cutCount,
  adding,
  dirty,
  applying,
  disabled,
  onToggleAdd,
  onAuto,
  onReset,
  onCancel,
  onApply,
}: {
  chapterName: string;
  sliceCount: number;
  cutCount: number;
  adding: boolean;
  dirty: boolean;
  applying: boolean;
  disabled: boolean;
  onToggleAdd: () => void;
  onAuto: () => void;
  onReset: () => void;
  onCancel: () => void;
  onApply: () => void;
}) {
  return (
    <div
      className="absolute top-3 left-1/2 z-30 flex max-w-[calc(100%-24px)] -translate-x-1/2 items-center gap-1.5 overflow-x-auto whitespace-nowrap rounded-card bg-surface-over px-2.5 py-1.5 text-xs shadow-overlay [scrollbar-width:none]"
      role="toolbar"
      aria-label={`Adjust cut lines for ${chapterName}`}
    >
      <span className="inline-flex items-center gap-1.5 pr-1 font-medium text-fg">
        <Scissors size={14} className="text-brand" />
        <span className="tabular-nums">
          {sliceCount} {sliceCount === 1 ? "slice" : "slices"}
        </span>
        <span className="text-fg-3 tabular-nums">({cutCount} {cutCount === 1 ? "cut" : "cuts"})</span>
      </span>
      <span className="h-4 w-px bg-line-soft" aria-hidden />
      <Button
        variant={adding ? "default" : "ghost"}
        size="xs"
        aria-pressed={adding}
        disabled={applying || disabled}
        title={adding ? "Click on the strip to place a new cut (Esc to stop)" : "Click on the strip (or double-click anywhere) to add a cut line"}
        onClick={onToggleAdd}
      >
        <Plus size={13} /> Add cut
      </Button>
      <Button
        variant="ghost"
        size="xs"
        disabled={applying || disabled}
        title="Run SmartStitch automatic cut detection on this chapter"
        onClick={onAuto}
      >
        <Sparkles size={13} /> Auto
      </Button>
      <Button variant="ghost" size="xs" disabled={!dirty || applying} title="Reset cuts to current slice boundaries" onClick={onReset}>
        <RotateCcw size={13} /> Reset
      </Button>
      <span className="h-4 w-px bg-line-soft" aria-hidden />
      <Button variant="ghost" size="xs" disabled={applying} onClick={onCancel}>
        Cancel
      </Button>
      <Button variant="default" size="xs" disabled={!dirty || applying || disabled} onClick={onApply}>
        {applying ? <LoaderCircle size={13} className="animate-spin motion-reduce:animate-none" /> : <Check size={13} />} Apply cuts
      </Button>
    </div>
  );
}

/** Interactive horizontal cut guides overlaid on the stitched strip: drag up/down, double-click or
 * click in Add-cut mode to insert a cut, or click the delete handle on any cut to merge slices. */
function CutOverlay({
  strip,
  cuts,
  adding,
  zoom,
  left,
  top,
  onMove,
  onAdd,
  onRemove,
}: {
  strip: Strip;
  cuts: number[];
  adding: boolean;
  zoom: number;
  left: number;
  top: number;
  onMove: (index: number, y: number) => void;
  onAdd: (y: number) => void;
  onRemove: (index: number) => void;
}) {
  const container = useRef<HTMLDivElement>(null);
  const [dragging, setDragging] = useState<{ index: number; startClientY: number; startY: number } | null>(null);
  const [hoverY, setHoverY] = useState<number | null>(null);
  const bands = useMemo(() => slicesFromCuts(cuts, strip.height), [cuts, strip.height]);

  const toStripY = (clientY: number) => {
    const rect = container.current?.getBoundingClientRect();
    if (!rect) return 0;
    return (clientY - rect.top) / zoom;
  };

  return (
    <div
      ref={container}
      className={cn("absolute z-20 select-none", adding ? "cursor-crosshair" : "")}
      style={{ left, top, width: strip.width * zoom, height: strip.height * zoom }}
      onPointerMove={(event) => {
        if (dragging) {
          onMove(dragging.index, dragging.startY + (event.clientY - dragging.startClientY) / zoom);
        } else if (adding) {
          setHoverY(Math.round(clamp(toStripY(event.clientY), 0, strip.height)));
        }
      }}
      onPointerUp={() => setDragging(null)}
      onPointerCancel={() => setDragging(null)}
      onPointerLeave={() => {
        if (!dragging) setHoverY(null);
      }}
      onClick={(event) => {
        if (!adding) return;
        event.stopPropagation();
        onAdd(toStripY(event.clientY));
      }}
      onDoubleClick={(event) => {
        if (adding) return;
        event.stopPropagation();
        onAdd(toStripY(event.clientY));
      }}
    >
      {/* Subtle slice dimension labels in the top-left corner of each resulting band. */}
      {bands.map((band, index) => (
        <div
          key={`${band.top}-${band.bottom}`}
          className="pointer-events-none absolute left-2 rounded-pill bg-surface-over/90 px-2 py-0.5 text-[11px] font-medium tabular-nums text-fg-2 shadow-raised"
          style={{ top: band.top * zoom + (index === 0 ? 8 : 20) }}
        >
          Slice {index + 1} · {Math.round(strip.width)} × {band.height} px
        </div>
      ))}

      {/* Preview line while placing a new cut. */}
      {adding && hoverY !== null && (
        <div className="pointer-events-none absolute inset-x-0" style={{ top: hoverY * zoom }}>
          <div className="h-[2px] w-full border-t-2 border-dashed border-brand opacity-80" />
          <span className="absolute -top-3 left-1/2 -translate-x-1/2 rounded-pill bg-brand px-2 py-0.5 text-[11px] font-medium tabular-nums text-[var(--on-brand)] shadow-floating">
            + Add cut at {hoverY} px
          </span>
        </div>
      )}

      {/* Draggable horizontal cut handles. */}
      {cuts.map((y, index) => {
        const active = dragging?.index === index;
        return (
          <div
            key={index}
            className="group absolute inset-x-0 -translate-y-1/2 touch-none"
            style={{ top: y * zoom, height: 22 }}
            onClick={(event) => event.stopPropagation()}
            onDoubleClick={(event) => event.stopPropagation()}
          >
            <div
              role="slider"
              tabIndex={0}
              aria-label={`Cut line ${index + 1} at ${y} px`}
              aria-orientation="vertical"
              aria-valuemin={0}
              aria-valuemax={Math.round(strip.height)}
              aria-valuenow={y}
              className="flex h-full w-full cursor-ns-resize items-center outline-none"
              onPointerDown={(event) => {
                if (event.button !== 0 || adding) return;
                event.preventDefault();
                event.stopPropagation();
                event.currentTarget.setPointerCapture(event.pointerId);
                setDragging({ index, startClientY: event.clientY, startY: y });
              }}
              onKeyDown={(event) => {
                const step = event.shiftKey ? 50 : 10;
                if (event.key === "ArrowUp") {
                  event.preventDefault();
                  onMove(index, y - step);
                } else if (event.key === "ArrowDown") {
                  event.preventDefault();
                  onMove(index, y + step);
                } else if (event.key === "Delete" || event.key === "Backspace") {
                  event.preventDefault();
                  onRemove(index);
                }
              }}
            >
              <div
                className={cn(
                  "h-[2px] w-full shadow-[0_0_0_1px_rgba(255,255,255,0.75)] transition-colors",
                  active ? "bg-brand" : "bg-brand/85 group-hover:bg-brand",
                )}
              />
              <span
                className={cn(
                  "pointer-events-none absolute left-2 inline-flex items-center gap-1 rounded-pill px-2 py-0.5 text-[11px] font-medium tabular-nums shadow-floating",
                  active ? "bg-brand text-[var(--on-brand)]" : "bg-surface-over text-fg group-hover:bg-brand group-hover:text-[var(--on-brand)]",
                )}
              >
                <GripHorizontal size={12} /> Cut {index + 1} · {y} px
              </span>
            </div>
            <button
              type="button"
              className="absolute top-1/2 right-2 inline-flex h-5 w-5 -translate-y-1/2 cursor-pointer items-center justify-center rounded-full bg-surface-over text-fg-2 shadow-floating hover:bg-danger hover:text-white focus-visible:shadow-focus focus-visible:outline-none"
              title="Remove cut (merge adjacent slices)"
              aria-label={`Remove cut ${index + 1}`}
              onPointerDown={(event) => event.stopPropagation()}
              onClick={(event) => {
                event.stopPropagation();
                onRemove(index);
              }}
            >
              <Trash2 size={11} />
            </button>
          </div>
        );
      })}
    </div>
  );
}

// Marching ants: black dashes over white, legible on any artwork, in screen pixels at any zoom.
function Marquee({ points, busy }: { points: Pt[]; busy?: boolean }) {
  const shape = points.map((p) => `${p.x},${p.y}`).join(" ");
  return (
    <g className="pointer-events-none" aria-hidden>
      <polygon
        className={cn(
          "[stroke:white] [stroke-width:1.5] [vector-effect:non-scaling-stroke] [transition:fill_100ms_ease-out]",
          busy ? "fill-[color-mix(in_oklab,var(--brand)_16%,transparent)]" : "fill-[color-mix(in_oklab,var(--brand)_6%,transparent)]",
        )}
        points={shape}
      />
      <polygon className="fill-none [stroke:black] [stroke-width:1.5] [stroke-dasharray:5_4] [vector-effect:non-scaling-stroke]" points={shape}>
        <animate attributeName="stroke-dashoffset" from="0" to="-9" dur={busy ? "0.45s" : "0.9s"} repeatCount="indefinite" />
      </polygon>
    </g>
  );
}

// The before/after divider across a filled selection, with a handle to drag it.
function CompareDivider({ bounds, position, zoom, onPointerDown }: { bounds: Rect; position: number; zoom: number; onPointerDown: (event: ReactPointerEvent) => void }) {
  const x = bounds.x + bounds.width * position;
  const cy = bounds.y + bounds.height / 2;
  const r = 9 / zoom;
  const labels = bounds.width * zoom >= 140 && bounds.height * zoom >= 40;
  const label = "fill-white [paint-order:stroke] [stroke:rgb(0_0_0/0.7)] [stroke-width:3] [stroke-linejoin:round] [font-family:var(--font)] font-medium pointer-events-none";
  return (
    <g>
      {labels && (
        <>
          <text className={label} x={bounds.x + 6 / zoom} y={bounds.y + 15 / zoom} style={{ fontSize: 11 / zoom }}>
            Before
          </text>
          <text className={label} x={bounds.x + bounds.width - 6 / zoom} y={bounds.y + 15 / zoom} textAnchor="end" style={{ fontSize: 11 / zoom }}>
            After
          </text>
        </>
      )}
      <line className="pointer-events-none [stroke:white] [stroke-width:2] [vector-effect:non-scaling-stroke] [filter:drop-shadow(0_0_1px_rgb(0_0_0/0.8))]" x1={x} x2={x} y1={bounds.y} y2={bounds.y + bounds.height} />
      {/* A wide invisible stroke, so the divider can be grabbed anywhere along it. */}
      <line className="cursor-ew-resize [stroke:transparent] [stroke-width:14] [vector-effect:non-scaling-stroke]" x1={x} x2={x} y1={bounds.y} y2={bounds.y + bounds.height} onPointerDown={onPointerDown} />
      <g className="cursor-ew-resize" onPointerDown={onPointerDown}>
        <circle className="fill-surface [stroke:var(--brand)] [stroke-width:1.5] [vector-effect:non-scaling-stroke] [filter:drop-shadow(0_1px_2px_rgb(0_0_0/0.35))]" cx={x} cy={cy} r={r} />
        <path className="fill-none [stroke:var(--brand)] [stroke-width:1.5] [stroke-linecap:round] [stroke-linejoin:round] [vector-effect:non-scaling-stroke]" d={`M ${x - 2.5 / zoom} ${cy - 3 / zoom} l ${-2.5 / zoom} ${3 / zoom} l ${2.5 / zoom} ${3 / zoom} M ${x + 2.5 / zoom} ${cy - 3 / zoom} l ${2.5 / zoom} ${3 / zoom} l ${-2.5 / zoom} ${3 / zoom}`} />
      </g>
    </g>
  );
}

const FILL_PROMPT_WIDTH = 400;
// Room the prompt needs below the selection before it moves above it.
const FILL_PROMPT_HEIGHT = 112;

// The floating prompt under a generative fill selection. It lives in the page box, so it
// scrolls and zooms with the page; near the bottom of the page it sits above the selection.
const DOUBLE_PRESS_MS = 450;

const CJK = /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/;

/** Text size for editing when the layer fits its text automatically: what roughly fills the box. */
function fittedSize(text: string, width: number, height: number): number {
  const characters = Math.max(Array.from(text).length, 4);
  return clamp(Math.sqrt((width * height) / (characters * 0.6 * 1.2)), 10, 72);
}

/** A text block lifted off its page as rendered (the service's lift): its pixels and the page under them, as data URLs, and where they go. */
type Lift = { x: number; y: number; width: number; height: number; text: string; under: string };

const lifts = new Map<string, Promise<Lift | null>>();

/**
 * A text block lifted off the render at `version`, or as it would render with the frame `outline`; the
 * last few are kept, for moving a block again.
 */
function fetchLift(projectId: string, pageId: string, layerId: string, version: string, outline?: Pt[]): Promise<Lift | null> {
  const frame = outline?.map((p) => `${p.x},${p.y}`).join(",");
  const key = `${projectId}/${pageId}/${layerId}@${version}${frame ? `#${frame}` : ""}`;
  let found = lifts.get(key);
  if (!found) {
    const url = `/api/v1/projects/${encodeURIComponent(projectId)}/pages/${encodeURIComponent(pageId)}/blocks/${encodeURIComponent(layerId)}/lift${frame ? `?frame=${frame}` : ""}`;
    found = fetch(url).then((response) => (response.ok ? response.json() : null)).catch(() => null);
    lifts.set(key, found);
    if (lifts.size > 8) lifts.delete(lifts.keys().next().value!);
  }
  return found;
}

const frameQuery = (points: readonly Pt[]) => points.map((p) => `${Math.round(p.x * 100) / 100},${Math.round(p.y * 100) / 100}`).join(",");

/**
 * The text of `change` as it would render with it (`query`: a font or a frame), with the page under it, wide
 * enough to hide the text as it renders now. One request goes at a time and the newest change next, so a fast
 * drag or a scroll down the font list shows what the server can keep up with. After the change is over, the
 * last picture stays until the page's own render is on screen (`settled`).
 */
function useTriedLift(projectId: string | undefined, pageId: string | undefined, version: string, change: { id: string; query: string } | null, settled: boolean): Lift | null {
  const [tried, setTried] = useState<(Lift & { id: string }) | null>(null);
  const wanted = useRef<{ id: string; url: string } | null>(null);
  const busy = useRef(false);
  const url =
    change && projectId && pageId
      ? `/api/v1/projects/${encodeURIComponent(projectId)}/pages/${encodeURIComponent(pageId)}/blocks/${encodeURIComponent(change.id)}/lift?cover=1&${change.query}&v=${encodeURIComponent(version)}`
      : null;
  const id = change?.id;
  useEffect(() => {
    wanted.current = url && id ? { id, url } : null;
    if (!wanted.current || busy.current) return;
    busy.current = true;
    void (async () => {
      let done: string | undefined;
      while (wanted.current && wanted.current.url !== done) {
        const next: { id: string; url: string } = wanted.current;
        done = next.url;
        const found: Lift | null = await fetch(next.url).then((response) => (response.ok ? response.json() : null)).catch(() => null);
        if (found) await Promise.all([decoded(found.under), decoded(found.text)]);
        // Shown even when a newer one is wanted by now, but not once the change is over or on another text.
        if (wanted.current?.id === next.id) setTried(found && { ...found, id: next.id });
      }
      busy.current = false;
    })();
  }, [url, id]);
  useEffect(() => {
    if (!url && settled) setTried(null);
  }, [url, settled]);
  useEffect(() => () => setTried(null), [pageId]);
  return tried && (!id || tried.id === id) ? tried : null;
}

/** The page's art under a placed image, and the layers over it ("" for none), as data URLs. */
type ImageAround = { under: string; over: string };

const arounds = new Map<string, Promise<ImageAround | null>>();

function fetchAround(projectId: string, pageId: string, layerId: string, version: string): Promise<ImageAround | null> {
  const key = `${projectId}/${pageId}/${layerId}@${version}`;
  let found = arounds.get(key);
  if (!found) {
    const url = `/api/v1/projects/${encodeURIComponent(projectId)}/pages/${encodeURIComponent(pageId)}/layers/${encodeURIComponent(layerId)}/lift`;
    found = fetch(url).then((response) => (response.ok ? response.json() : null)).catch(() => null);
    arounds.set(key, found);
    if (arounds.size > 2) arounds.delete(arounds.keys().next().value!); // whole pages
  }
  return found;
}

/** A placed image's picture in the frame `points`, drawn by the browser. */
function PlacedPicture({ projectId, page, layer, points, zoom }: { projectId: string; page: Page; layer: RasterLayer; points: Pt[]; zoom: number }) {
  const [tl, tr, , bl] = points;
  // A 100 px square stretched onto the frame's sides.
  const side = (from: Pt, to: Pt) => `${((to.x - from.x) * zoom) / 100}, ${((to.y - from.y) * zoom) / 100}`;
  return (
    <img
      className="absolute top-0 left-0 max-w-none origin-top-left select-none"
      src={assetHref(projectId, page.id, `original:${layer.id}`, assetVersion(page, `original:${layer.id}`))}
      alt=""
      draggable={false}
      style={{ width: 100, height: 100, opacity: layer.opacity || 1, transform: `matrix(${side(tl, tr)}, ${side(tl, bl)}, ${tl.x * zoom}, ${tl.y * zoom})` }}
    />
  );
}

/**
 * Editing a text block on the page, as Photoshop's text tool does: the text shows as the render laid it
 * out (the size auto-fit chose, the same line breaks, the layer's font, colour and border, centred), over
 * the art without the rendered text, so it is the text itself being edited. Typing reflows in the browser
 * until it is saved and rendered again.
 */
function CanvasTextEditor({
  block,
  frame,
  page,
  projectId,
  zoom,
  onDone,
  onMove,
}: {
  block: TextBlock;
  /** Where the box is now, which may be ahead of the block's saved frame. */
  frame: Pt[];
  page: Page;
  projectId: string;
  zoom: number;
  onDone: () => void;
  /** A press just outside the box, or with Ctrl held, which moves the text. */
  onMove: (event: ReactPointerEvent) => void;
}) {
  const ws = useWorkspace();
  const defaultFont = useDefaultFont();
  const layouts = useTextLayout(projectId, page);
  const layout = layouts?.[block.layerId];
  // The layout is the render's, usually already made for the page; past a moment, open with an estimate.
  const [waited, setWaited] = useState(false);
  useEffect(() => {
    const timer = window.setTimeout(() => setWaited(true), 800);
    return () => window.clearTimeout(timer);
  }, []);
  const { box } = orientedBox(frame);
  const typography = block.typography;
  const text = block.translation ?? "";
  const vertical = layout ? layout.writing_mode === "vertical-rl" : typography?.writingMode === "Vertical" || (!typography?.writingMode && block.ocrDirection === "Vertical" && CJK.test(text));
  const size = (layout?.font_size ?? typography?.size ?? fittedSize(text, vertical ? box.h : box.w, vertical ? box.w : box.h)) * zoom;
  const align = { Start: "left", Center: "center", End: "right", Justify: "justify" }[typography?.alignment ?? ""] ?? "center";
  // A block's style sets its font, weight and slant where the block sets none, as the renderer does.
  const face = blockFace(useStyles(), block);
  const preview = useFontPreview();
  const family = (preview?.blockId === block.layerId ? preview.font : typography?.preferredFont) || face.family || defaultFont;
  useFontFaces([family, ...block.translationStyles.map((style) => style.font)]);
  if (!layouts && !waited) return null;

  // Lines broken by hand that the render keeps as they are: they do not wrap here either (the box has a margin the render has not).
  const characters = Array.from(text);
  const held = typography?.autoFit !== false && text.includes("\n") && !!layout?.line_starts.length && layout.line_starts.every((start) => start === 0 || characters[start - 1] === "\n");
  const strokeWidth = typography?.strokeWidth ?? 0;
  const strokeColor = typography?.strokeColor ?? "#ffffffff";
  const stroke = strokeWidth > 0 && (strokeColor.length !== 9 || strokeColor.slice(7) !== "00" || !!typography?.strokeGradient);
  const fill = typography?.fillGradient && typography.fillGradient.stops.length >= 2 ? typography.fillGradient : undefined;
  const color = typography?.color ?? "#000000ff";
  // The art without its rendered text (the cleanup layer over the source), cropped to the box; a turned
  // box keeps the page under it.
  const left = (box.cx - box.w / 2) * zoom;
  const top = (box.cy - box.h / 2) * zoom;
  const art = box.angle
    ? undefined
    : [
      page.assets.includes("cleanup") && `url("${assetHref(projectId, page.id, "cleanup", assetVersion(page, "cleanup"))}")`,
      `url("${assetHref(projectId, page.id, "source", assetVersion(page, "source"))}")`,
    ]
      .filter(Boolean)
      .join(", ");
  return (
    <div
      className="pointer-events-auto absolute z-20 rounded-[2px] shadow-[0_0_0_1.5px_var(--overlay-block)]"
      style={{
        left,
        top,
        width: box.w * zoom,
        height: box.h * zoom,
        transform: box.angle ? `rotate(${box.angle}rad)` : undefined,
        backgroundImage: art,
        backgroundSize: `${page.width * zoom}px ${page.height * zoom}px`,
        backgroundPosition: `${-left}px ${-top}px`,
      }}
      // With Ctrl held a press on the text moves it, instead of placing the caret.
      onPointerDownCapture={(event) => {
        if (event.ctrlKey || event.metaKey) onMove(event);
      }}
      onMouseDownCapture={(event) => {
        if (event.ctrlKey || event.metaKey) event.preventDefault(); // the editor keeps its focus
      }}
      onPointerDown={(event) => event.stopPropagation()}
      onDoubleClick={(event) => event.stopPropagation()}
    >
      {/* Just outside the box a press moves the text, as it does with Photoshop's Type tool. */}
      <div
        className="absolute -z-10 cursor-move"
        style={{ inset: -TYPE_MOVE_RING }}
        onPointerDown={onMove}
        onMouseDown={(event) => event.preventDefault()}
        onDoubleClick={(event) => event.stopPropagation()}
        aria-hidden
      />
      <RichTextField
        label="Text on the canvas"
        text={text}
        styles={block.translationStyles}
        onCommit={(next, styles) => void ws.updateBlock(block.layerId, { translation: next, translationStyles: styles })}
        onDone={onDone}
        overlay={{
          boxClassName: "flex items-center justify-center",
          className: vertical ? "h-full max-w-full" : held ? "w-max min-w-full max-h-full flex-none" : "w-full max-h-full",
          vertical,
          softBreaks: layout?.line_starts,
          style: {
            padding: 4 * zoom,
            fontFamily: family ? `"${family}", var(--font), sans-serif` : undefined,
            fontSize: size,
            lineHeight: typography?.lineHeight || AUTO_LEADING,
            letterSpacing: typography?.tracking ? `${typography.tracking / 1000}em` : undefined,
            // A tab goes on to the next stop, every 4 ems from where the line starts.
            tabSize: `${TAB_STOP_EM}em`,
            fontWeight: typography?.fontWeight ?? face.weight ?? undefined,
            fontStyle: (typography?.fontStyle ? typography.fontStyle === "italic" : face.italic) ? "italic" : undefined,
            textAlign: align as CSSProperties["textAlign"],
            writingMode: vertical ? "vertical-rl" : undefined,
            ...(held ? { whiteSpace: "pre", overflow: "visible" } : {}),
          },
          fillStyle: {
            caretColor: fill ? fill.stops[0].color : color,
            ...(fill ? { backgroundImage: cssGradient(fill), WebkitBackgroundClip: "text", backgroundClip: "text", color: "transparent" } : { color }),
          },
          // The border behind the fill, outward by its width (a centred stroke twice as wide); a gradient
          // border is the gradient clipped to the text and its stroke.
          underlayStyle: stroke
            ? typography?.strokeGradient && typography.strokeGradient.stops.length >= 2
              ? { backgroundImage: cssGradient(typography.strokeGradient), WebkitBackgroundClip: "text", backgroundClip: "text", color: "transparent", WebkitTextStroke: `${2 * strokeWidth * zoom}px transparent` }
              : { color: strokeColor, WebkitTextStroke: `${2 * strokeWidth * zoom}px ${strokeColor}` }
            : undefined,
        }}
      />
    </div>
  );
}

/**
 * Photoshop's type keys for the selected text block: the size, the alignment, leading and tracking. They also
 * work while the text is typed on the canvas, where the canvas's other shortcuts leave the keys to the editor;
 * they set the whole block's style.
 */
function TypeKeys({ page, projectId }: { page: Page; projectId: string }) {
  const ws = useWorkspace();
  const layouts = useTextLayout(projectId, page);
  const latest = useRef({ ws, layouts });
  latest.current = { ws, layouts };
  // What key repeat has set that the page has not caught up with.
  const pending = useRef<{ id: string; patch: Partial<Typography> } | null>(null);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const { ws, layouts } = latest.current;
      const action = TYPE_KEYS.find((key) => matches(ws.shortcuts[key], event));
      if (!action) return;
      const target = event.target instanceof Element ? event.target : null;
      // Other text fields and dialogs keep their keys; only the canvas's own editor hands them over.
      if (target?.closest("input, textarea, select, [role=listbox], [role=menu], [role=dialog], [role=alertdialog]")) return;
      if (target?.closest("[contenteditable]") && !target.closest("[data-canvas-editor]")) return;
      const block = currentBlock(ws);
      if (!block) return;
      event.preventDefault();
      event.stopPropagation();
      const caught = pending.current?.id === block.layerId ? pending.current.patch : {};
      const style = { ...(block.typography ?? DEFAULT_TYPOGRAPHY), ...caught } as Typography;
      // The size it is drawn at: the one set, or the one auto-fit chose.
      const { box } = orientedBox(block.frame);
      const drawn = !style.autoFit && style.size ? style.size : (layouts?.[block.layerId]?.font_size ?? fittedSize(block.translation ?? "", box.w, box.h));
      const up = action.startsWith("bigger") || action.startsWith("looser");
      let patch: Partial<Typography>;
      switch (action) {
        case "bigger_type":
        case "smaller_type":
          // A size stepped is the size the text draws at, as in Photoshop: it stops fitting.
          patch = { size: clampTo(Math.round(drawn) + (up ? 1 : -1), MIN_SIZE, MAX_SIZE), autoFit: false };
          break;
        case "align_start":
          patch = { alignment: "Start" };
          break;
        case "align_center":
          patch = { alignment: "Center" };
          break;
        case "align_end":
          patch = { alignment: "End" };
          break;
        case "tighter_leading":
        case "looser_leading":
          patch = { lineHeight: Math.round(clampTo((style.lineHeight || AUTO_LEADING) + ((up ? 1 : -1) * LEADING_STEP_PX) / drawn, MIN_LEADING, MAX_LEADING) * 1000) / 1000 };
          break;
        default:
          patch = { tracking: clampTo((style.tracking ?? 0) + (up ? TRACKING_STEP : -TRACKING_STEP), MIN_TRACKING, MAX_TRACKING) || undefined };
      }
      const mine = { id: block.layerId, patch: { ...caught, ...patch } };
      pending.current = mine;
      void ws
        .updateBlock(block.layerId, { typography: { ...style, ...patch } as Typography, typographyFields: typographyFields(patch) })
        .finally(() => {
          if (pending.current === mine) pending.current = null;
        });
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  return null;
}

function FillPrompt({
  bounds,
  page,
  zoom,
  prompt,
  setPrompt,
  filling,
  joined,
  compare,
  onGenerate,
  onCancel,
}: {
  bounds: Rect;
  page: Page;
  zoom: number;
  prompt: string;
  setPrompt: (prompt: string) => void;
  filling: boolean;
  /** The fill went first in a run that was going (Next): it waits for that run's stage, and stopping it would stop the run. */
  joined: boolean;
  /** The before/after divider, once a fill of the selection has succeeded. */
  compare?: { position: number; set: (position: number) => void };
  onGenerate: () => void;
  onCancel: () => void;
}) {
  const ws = useWorkspace();
  const input = useRef<HTMLInputElement>(null);
  const modelId = ws.config?.fill || ws.config?.inpainting;
  const model = ws.capabilities?.providers.find((p) => p.id === modelId);
  const installed = useInstalledModel(modelId ? ws.config?.processorJson[modelId] : undefined);
  const name = installed ? installedName(installed.id) : (model?.name ?? modelId ?? "The inpainting model");
  const prompted = !!model?.prompted;
  // An installed image model edits by instruction when its recipe does; built-in models say so themselves.
  const instructed = prompted && (installed?.model?.recipe ? !!installed.model.edits : !!model?.instructed);
  const busy = filling;
  // Joined to a run, the fill is under way once that run's current step is it.
  const current = ws.job?.current;
  const started = !joined || (current?.page === page.id && current.stage === "inpainting");
  const loading = filling && started && current?.kind === "loading";
  const removes = !prompted || !prompt.trim();

  useEffect(() => input.current?.focus({ preventScroll: true }), []);

  const width = page.width * zoom;
  const left = clamp((bounds.x + bounds.width / 2) * zoom - FILL_PROMPT_WIDTH / 2, Math.min(0, width - FILL_PROMPT_WIDTH), Math.max(0, width - FILL_PROMPT_WIDTH));
  const bottom = (bounds.y + bounds.height) * zoom;
  const above = bottom + FILL_PROMPT_HEIGHT > page.height * zoom && bounds.y * zoom > FILL_PROMPT_HEIGHT;
  const place = above ? { bottom: page.height * zoom - bounds.y * zoom + 8 } : { top: bottom + 8 };

  return (
    <div
      className="absolute z-10 flex flex-col gap-0.5 rounded-[12px] bg-surface-over p-1 shadow-floating"
      style={{ left, width: FILL_PROMPT_WIDTH, ...place }}
      role="dialog"
      aria-label="Generative fill"
      onPointerDown={(event) => event.stopPropagation()}
    >
      <div className="flex items-center gap-1">
        <WandSparkles size={14} className="ml-1.5 flex-none text-brand" aria-hidden />
        <Input
          ref={input}
          aria-label="Prompt"
          className="flex-1 bg-transparent shadow-none focus-visible:shadow-none"
          placeholder={
            instructed ? "Replace the SFX with “BOOM!”" : prompted ? "Describe what belongs here, or leave empty" : "Removes what is selected"
          }
          value={prompted ? prompt : ""}
          disabled={!prompted || busy}
          onChange={(event) => setPrompt(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.nativeEvent.isComposing) {
              event.preventDefault();
              if (!busy) onGenerate();
            } else if (event.key === "Escape") {
              event.preventDefault();
              onCancel();
            }
          }}
        />
        <Button size="sm" disabled={busy} onClick={onGenerate}>
          {busy ? <LoaderCircle size={14} className="animate-spin" /> : <CornerDownLeft size={14} />}
          {removes ? "Remove" : "Generate"}
        </Button>
        <Button size="icon-sm" variant="ghost" aria-label={filling ? "Stop" : "Clear selection"} title={filling ? (joined ? "Runs inside the running job: stop that job in Activity" : "Stop") : "Clear selection (Esc)"} disabled={filling && joined} onClick={onCancel}>
          <X size={14} />
        </Button>
      </div>
      {compare && (
        <div className="flex items-center gap-2 px-2 pt-0.5 text-xs tracking-[0.005em] text-fg-2">
          <span>Before</span>
          <div className="flex-1">
            <Slider label="Before and after" min={0} max={100} value={Math.round(compare.position * 100)} onChange={(value) => compare.set(value / 100)} />
          </div>
          <span>After</span>
        </div>
      )}
      <p className="flex items-center gap-1 truncate px-2 pb-0.5 text-xs tracking-[0.005em] text-fg-3">
        {filling ? (
          <span className="truncate">{!started ? `Next, once the running step finishes…` : loading ? `Loading ${name}…` : `Painting with ${name}…`}</span>
        ) : (
          <>
            <span className="truncate" title={name}>
              {/* The hint comes first: installed model names are long and the line truncates. */}
              {instructed ? `Say what to change · ${name}` : prompted ? `Describe what belongs here · ${name}` : `${name} cannot follow prompts.`}
            </span>
            <Button variant="link" size="xs" className="text-xs" onClick={() => ws.setSettingsOpen(true, "pipeline")}>
              {prompted ? "Change model" : "Choose a fill model"}
            </Button>
          </>
        )}
      </p>
    </div>
  );
}

// "abenzerps/Qwen-Image-2.1-Uncensored-Quantized:Q4_0" -> "Qwen-Image-2.1-Uncensored-Quantized Q4_0", as Settings lists it.
function installedName(id: string): string {
  const [repo, variant] = id.split(":");
  return `${repo.split("/").pop()}${variant ? ` ${variant}` : ""}`;
}

/** The installed catalog model a provider's settings select (Settings, Pipeline), if any. */
function useInstalledModel(settingsJson: string | undefined): { id: string; model?: InstalledModel } | undefined {
  let id: string | undefined;
  try {
    const value = settingsJson ? JSON.parse(settingsJson).model : undefined;
    id = typeof value === "string" && value ? value : undefined;
  } catch {
    id = undefined;
  }
  const [model, setModel] = useState<InstalledModel>();
  useEffect(() => {
    setModel(undefined);
    if (!id) return;
    let alive = true;
    catalog.installed().then((models) => alive && setModel(models.find((m) => m.id === id)), () => undefined);
    return () => {
      alive = false;
    };
  }, [id]);
  return id ? { id, model } : undefined;
}

function LayerCanvas({
  page,
  layer,
  projectId,
  version,
  register,
  moving,
  onShown,
}: {
  page: Page;
  layer: RasterLayer;
  projectId: string;
  version: string;
  /** A placed image being moved: its picture is drawn where it goes instead. */
  moving?: boolean;
  /** The pixels of `version` are on the canvas. */
  onShown?: (version: string) => void;
  register: (canvas: HTMLCanvasElement | null) => void;
}) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    let alive = true;
    const strokes = ref.current ? pixelsOf(ref.current).strokes : 0;
    // The canvas's own save made this version: nothing to fetch.
    if (ref.current && pixelsOf(ref.current).loaded && pixelsOf(ref.current).shown === version) return;
    void assetUrl(projectId, page.id, `layer:${layer.id}`, version).then(async (url) => {
      const canvas = ref.current;
      if (!alive || !canvas) return;
      const pixels = pixelsOf(canvas);
      if (!url) return pixels.markLoaded();
      const image = await loadImage(url);
      if (!alive) return;
      // Painted on since this fetch began, or still saving: the canvas is newer than this image.
      const ahead = pixels.busy > 0 || pixels.strokes !== strokes;
      if (pixels.loaded && (ahead || pixels.shown === version)) return;
      const context = canvas.getContext("2d")!;
      context.save();
      // Strokes made before the layer first loaded stay on top of it.
      if (ahead) context.globalCompositeOperation = "destination-over";
      else context.clearRect(0, 0, canvas.width, canvas.height);
      context.drawImage(image, 0, 0, canvas.width, canvas.height);
      context.restore();
      pixels.shown = version;
      pixels.markLoaded();
      onShown?.(version);
    });
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, page.id, layer.id, version]);
  return (
    <canvas
      ref={(canvas) => {
        ref.current = canvas;
        register(canvas);
      }}
      className={layerCanvasClass}
      width={page.width}
      height={page.height}
      style={{ opacity: layer.visible && !moving ? layer.opacity || 1 : 0 }}
    />
  );
}

function Overlays({
  page,
  zoom,
  gesture,
  dragging,
  editing,
  startMove,
  startTransform,
  startDistort,
  startBend,
  hoverBlock,
}: {
  page: Page;
  zoom: number;
  gesture: Gesture | null;
  dragging?: string;
  /** The block being typed: the editor draws its own handles. */
  editing?: string;
  startMove: (event: ReactPointerEvent, block: TextBlock) => void;
  startTransform: TransformStart;
  startDistort: DistortStart;
  startBend: (event: ReactPointerEvent, block: TextBlock) => void;
  hoverBlock: (block: TextBlock, rotate?: boolean) => void;
}) {
  const ws = useWorkspace();
  return (
    <>
      {ws.showRegions &&
        page.regions
          .filter((r) => r.kind === REGION_KIND.bubble || r.kind === REGION_KIND.panel)
          .map((region) => (
            <polygon
              key={region.id}
              className={cn(
                "pointer-events-none fill-none [vector-effect:non-scaling-stroke] stroke-1",
                region.kind === REGION_KIND.bubble ? "[stroke:var(--overlay-balloon)] [stroke-dasharray:5_4]" : "[stroke:var(--overlay-panel)] [stroke-dasharray:2_4]",
              )}
              points={region.polygon.map((p) => `${p.x},${p.y}`).join(" ")}
            />
          ))}
      {/* With text frames hidden, a frame still takes the pointer: it shows while hovered or selected, so text stays editable. */}
      {page.blocks.map((block, index) =>
        // The block being dragged is drawn on the drag layer instead.
        block.layerId === dragging ? null : (
          <BlockOverlay
            key={block.layerId}
            block={block}
            index={index}
            points={(gesture?.kind === "move" || gesture?.kind === "transform") && gesture.id === block.layerId ? gesture.points : block.frame}
            preview={
              gesture?.kind === "distort" && gesture.id === block.layerId
                ? { corners: gesture.corners }
                : gesture?.kind === "bend" && gesture.id === block.layerId
                  ? { warp: { style: gesture.style, bend: gesture.bend } }
                  : undefined
            }
            freeTransform={ws.freeTransform && block.layerId === ws.blockId}
            startDistort={startDistort}
            startBend={startBend}
            selected={block.layerId === ws.blockId}
            interactive={ws.tool === "select" && block.layerId !== editing}
            ghost={!ws.showBlocks}
            zoom={zoom}
            startMove={startMove}
            startTransform={startTransform}
            hoverBlock={hoverBlock}
            readout={gesture?.kind === "transform" && gesture.id === block.layerId ? gesture.readout : undefined}
          />
        ),
      )}
      {gesture?.kind === "text" && <rect className={regionClass({ selected: true, user: false, hidden: false })} x={gesture.rect.x} y={gesture.rect.y} width={gesture.rect.width} height={gesture.rect.height} />}
    </>
  );
}

type TransformStart = (event: ReactPointerEvent, block: Framed, mode: "resize" | "rotate", handle: number) => void;
type DistortStart = (event: ReactPointerEvent, block: TextBlock, handle: number) => void;

/** The clone stamp's source mark: a crosshair in a ring, outlined for light and dark art. */
function CloneCrosshair({ zoom }: { zoom: number }) {
  const r = 7 / zoom;
  const arm = 11 / zoom;
  const path = `M${-arm} 0H${-r / 2}M${r / 2} 0H${arm}M0 ${-arm}V${-r / 2}M0 ${r / 2}V${arm}`;
  return (
    <>
      <circle r={r} className="fill-none stroke-white [stroke-width:3] [vector-effect:non-scaling-stroke]" />
      <path d={path} className="stroke-white [stroke-width:3] [vector-effect:non-scaling-stroke]" />
      <circle r={r} className="fill-none stroke-black [stroke-width:1.2] [vector-effect:non-scaling-stroke]" />
      <path d={path} className="stroke-black [stroke-width:1.2] [vector-effect:non-scaling-stroke]" />
    </>
  );
}

/** The selected placed image's frame: drag it to move, a handle to scale (Shift: freely), just outside a corner to turn. */
function ImageOverlay({
  layer,
  points,
  zoom,
  startMove,
  startTransform,
  readout,
}: {
  layer: RasterLayer;
  points: Pt[];
  zoom: number;
  startMove: (event: ReactPointerEvent, layer: RasterLayer) => void;
  startTransform: TransformStart;
  readout?: string;
}) {
  const { box } = orientedBox(points);
  const bounds = boundsOf(points);
  const framed: Framed = { layerId: layer.id, frame: points as TextBlock["frame"] };
  return (
    <g data-placed-image={layer.id}>
      <polygon
        className="cursor-move fill-transparent [stroke:var(--overlay-block)] [stroke-width:1.5] [vector-effect:non-scaling-stroke]"
        points={points.map((p) => `${p.x},${p.y}`).join(" ")}
        onPointerDown={(event) => startMove(event, layer)}
      />
      <RotateHandles block={framed} box={box} zoom={zoom} startTransform={startTransform} />
      <ResizeHandles block={framed} box={box} zoom={zoom} startTransform={startTransform} />
      {readout && <TransformReadout text={readout} x={box.cx} y={bounds.y + bounds.height + 10 / zoom} zoom={zoom} />}
    </g>
  );
}

function BlockOverlay({
  block,
  index,
  points,
  selected,
  interactive,
  ghost,
  zoom,
  startMove,
  startTransform,
  hoverBlock,
  readout,
  preview,
  freeTransform,
  startDistort,
  startBend,
}: {
  block: TextBlock;
  index: number;
  points: Pt[];
  selected: boolean;
  interactive: boolean;
  /** A free transform or bend being dragged: the corners or warp to show instead of the saved ones. */
  preview?: { corners?: Pt[]; warp?: Warp };
  /** Free transform: corner handles that move freely replace the resize and rotate handles. */
  freeTransform?: boolean;
  startDistort?: DistortStart;
  startBend?: (event: ReactPointerEvent, block: TextBlock) => void;
  /** Text frames are hidden: drawn only while hovered or selected. */
  ghost?: boolean;
  zoom: number;
  startMove?: (event: ReactPointerEvent, block: TextBlock) => void;
  startTransform?: TransformStart;
  hoverBlock?: (block: TextBlock, rotate?: boolean) => void;
  /** "120 × 80" or "15°" while this block is being transformed. */
  readout?: string;
}) {
  if (block.frame.length < 3) return null;
  const rect = boundsOf(points);
  const tag = `${index + 1}`;
  const manual = block.translationOrigin === "user" || block.sourceOrigin === "user" || !block.regionId;
  const { box, quad } = orientedBox(points);
  const corners = preview?.corners ?? blockCorners(block);
  const warp = preview?.warp !== undefined ? (preview.warp.bend ? preview.warp : undefined) : blockWarp(block);
  const bent = !!warp || !isIdentity(corners);
  const bend = preview?.warp?.bend ?? block.warp?.bend ?? 0;
  const handles = selected && interactive;
  return (
    // opacity-0 still takes the pointer, so a hidden frame shows on hover and can be pressed.
    <g className={cn(!interactive && "pointer-events-none", ghost && !selected && "opacity-0 hover:opacity-100")}>
      <polygon
        className={regionClass({ selected, user: manual, hidden: !block.visible })}
        points={points.map((p) => `${p.x},${p.y}`).join(" ")}
        onPointerDown={startMove && ((event) => startMove(event, block))}
        onPointerEnter={hoverBlock && (() => hoverBlock(block))}
      />
      <rect className="fill-[var(--overlay-block)] [vector-effect:non-scaling-stroke]" x={rect.x} y={rect.y - 16 / zoom} width={(10 + 7 * tag.length) / zoom} height={16 / zoom} rx={3 / zoom} />
      <text className="fill-on-brand [font-family:var(--font)] font-semibold pointer-events-none tabular-nums" x={rect.x + 5 / zoom} y={rect.y - 4 / zoom} style={{ fontSize: 11 / zoom }}>
        {tag}
      </text>
      {/* Warped or freely transformed text: the box as the text is bent into it. */}
      {bent && (selected || preview) && (
        <polygon className="pointer-events-none fill-none [stroke:var(--overlay-block)] [stroke-width:1.5] [vector-effect:non-scaling-stroke]" points={bentOutline(box, warp, corners).map((p) => `${p.x},${p.y}`).join(" ")} />
      )}
      {handles && freeTransform && (
        <>
          {/* Photoshop's transform mesh, with a handle on each corner that moves on its own (Alt: perspective). */}
          {transformGrid(box, corners).map((line, i) => (
            <polyline key={i} className="pointer-events-none fill-none [stroke:var(--overlay-block)] [stroke-dasharray:3_3] [vector-effect:non-scaling-stroke]" points={line.map((p) => `${p.x},${p.y}`).join(" ")} />
          ))}
          {UNIT_CORNERS.map((corner, handle) => {
            const at = placeMapped(box, distortion(box.w, box.h, undefined, corners), corner.x * box.w, corner.y * box.h);
            return (
              <g key={`distort-${handle}`} className="group/handle">
                <rect className={HANDLE_SHAPE} x={at.x - HANDLE_CORNER / zoom / 2} y={at.y - HANDLE_CORNER / zoom / 2} width={HANDLE_CORNER / zoom} height={HANDLE_CORNER / zoom} rx={2 / zoom} />
                <rect
                  className="pointer-events-auto fill-transparent"
                  x={at.x - HANDLE_HIT / zoom / 2}
                  y={at.y - HANDLE_HIT / zoom / 2}
                  width={HANDLE_HIT / zoom}
                  height={HANDLE_HIT / zoom}
                  style={{ cursor: "crosshair" }}
                  onPointerDown={startDistort && ((event) => startDistort(event, block, handle))}
                />
              </g>
            );
          })}
        </>
      )}
      {handles && (freeTransform || warp) && (
        <BendHandle at={bendHandleAt(box, corners, bend)} from={bendHandleAt(box, corners, 0)} zoom={zoom} onPointerDown={startBend && ((event) => startBend(event, block))} />
      )}
      {handles && !freeTransform && (
        <>
          {/* A free-form outline transforms by its box, so show the box the handles sit on. */}
          {!quad && (
            <polygon
              className="pointer-events-none fill-none [stroke:var(--overlay-block)] [stroke-dasharray:3_3] [vector-effect:non-scaling-stroke]"
              points={boxCorners(box).map((p) => `${p.x},${p.y}`).join(" ")}
            />
          )}
          <RotateHandles block={block} box={box} zoom={zoom} startTransform={startTransform} onHover={hoverBlock && (() => hoverBlock(block, true))} />
          <ResizeHandles block={block} box={box} zoom={zoom} startTransform={startTransform} />
        </>
      )}
      {readout && <TransformReadout text={readout} x={box.cx} y={rect.y + rect.height + 10 / zoom} zoom={zoom} />}
    </g>
  );
}

/** Warp text's bend control: a diamond on a stalk from the middle of the box's top edge; drag it up or down. */
function BendHandle({ at, from, zoom, onPointerDown }: { at: Pt; from: Pt; zoom: number; onPointerDown?: (event: ReactPointerEvent) => void }) {
  const s = 5 / zoom;
  return (
    <g className="group/handle">
      <line className="pointer-events-none [stroke:var(--overlay-block)] [stroke-dasharray:2_2] [vector-effect:non-scaling-stroke]" x1={from.x} y1={from.y} x2={at.x} y2={at.y} />
      <path className={HANDLE_SHAPE} d={`M${at.x} ${at.y - s}L${at.x + s} ${at.y}L${at.x} ${at.y + s}L${at.x - s} ${at.y}Z`} />
      <circle className="pointer-events-auto fill-transparent" cx={at.x} cy={at.y} r={HANDLE_HIT / zoom / 2} style={{ cursor: "ns-resize" }} onPointerDown={onPointerDown}>
        <title>Bend (Shift: steps of 10%)</title>
      </circle>
    </g>
  );
}

/** Just outside each corner of a box, the pointer turns into a rotate cursor (Photoshop's free transform). */
function RotateHandles({ block, box, zoom, startTransform, onHover }: { block: Framed; box: OBox; zoom: number; startTransform?: TransformStart; onHover?: () => void }) {
  return CORNERS.map((handle) => {
    const [u, v] = HANDLES[handle];
    const at = toWorld({ x: (u * box.w) / 2 + (u * 12) / zoom, y: (v * box.h) / 2 + (v * 12) / zoom }, box);
    return (
      <circle
        key={`rotate-${handle}`}
        className="fill-transparent"
        cx={at.x}
        cy={at.y}
        r={12 / zoom}
        style={{ cursor: ROTATE_CURSOR }}
        onPointerDown={startTransform && ((event) => startTransform(event, block, "rotate", handle))}
        onPointerEnter={onHover}
      />
    );
  });
}

/** The eight resize handles of a box: corners are small squares, edges bars lying along their edge. */
function ResizeHandles({ block, box, zoom, startTransform, keepFocus }: { block: Framed; box: OBox; zoom: number; startTransform?: TransformStart; keepFocus?: boolean }) {
  const turn = (box.angle * 180) / Math.PI;
  return (
    <>
      {HANDLES.map(([u, v], handle) => {
        const at = toWorld({ x: (u * box.w) / 2, y: (v * box.h) / 2 }, box);
        const corner = u !== 0 && v !== 0;
        const [w, h] = corner ? [HANDLE_CORNER, HANDLE_CORNER] : u === 0 ? [HANDLE_BAR, HANDLE_THICK] : [HANDLE_THICK, HANDLE_BAR];
        return (
          <g key={handle} className="group/handle" transform={turn ? `rotate(${turn} ${at.x} ${at.y})` : undefined}>
            <rect className={HANDLE_SHAPE} x={at.x - w / zoom / 2} y={at.y - h / zoom / 2} width={w / zoom} height={h / zoom} rx={(corner ? 2 : HANDLE_THICK / 2) / zoom} />
            {/* A target about twice the handle's size, so the small mark is easy to grab. */}
            <rect
              className="pointer-events-auto fill-transparent"
              x={at.x - HANDLE_HIT / zoom / 2}
              y={at.y - HANDLE_HIT / zoom / 2}
              width={HANDLE_HIT / zoom}
              height={HANDLE_HIT / zoom}
              style={{ cursor: resizeCursor(handle, box.angle) }}
              // Over text being typed, a press must not take the editor's focus.
              onMouseDown={keepFocus ? (event) => event.preventDefault() : undefined}
              onPointerDown={startTransform && ((event) => startTransform(event, block, "resize", handle))}
            />
          </g>
        );
      })}
    </>
  );
}

/** The handles of a box text while it is typed, over its editor: they resize the box, as Photoshop's paragraph type box does. */
function TypeHandles({ block, frame, page, zoom, startTransform }: { block: TextBlock; frame: Pt[]; page: Page; zoom: number; startTransform: TransformStart }) {
  const { box } = orientedBox(frame);
  return (
    <svg className="pointer-events-none absolute inset-0 z-30 h-full w-full overflow-visible" viewBox={`0 0 ${page.width} ${page.height}`} aria-hidden>
      <ResizeHandles block={block} box={box} zoom={zoom} startTransform={startTransform} keepFocus />
    </svg>
  );
}

/** A small chip under the box with the size or angle, as Photoshop shows beside the cursor. */
function TransformReadout({ text, x, y, zoom }: { text: string; x: number; y: number; zoom: number }) {
  const width = (12 + 6.5 * text.length) / zoom;
  return (
    <g className="pointer-events-none">
      <rect className="fill-[var(--overlay-block)]" x={x - width / 2} y={y} width={width} height={18 / zoom} rx={4 / zoom} />
      <text className="fill-on-brand [font-family:var(--font)] tabular-nums" x={x} y={y + 13 / zoom} textAnchor="middle" style={{ fontSize: 11 / zoom }}>
        {text}
      </text>
    </g>
  );
}

function EmptyCanvas() {
  const ws = useWorkspace();
  const input = useRef<HTMLInputElement>(null);
  const project = ws.project!;
  const chapter = project.chapters[project.chapters.length - 1];
  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-1 bg-canvas p-8 text-center">
      <p className="text-base leading-6 text-fg">{project.pages.length ? "No page selected." : "No pages yet."}</p>
      <p className="max-w-[42ch] text-fg-2">{project.pages.length ? "Choose a page in the sidebar to edit it." : "Drop or paste images here to add them as pages. A ZIP or CBZ archive, or a folder, becomes a chapter."}</p>
      {project.pages.length === 0 && chapter && (
        <>
          <Button variant="outline" className="mt-2" onClick={() => input.current?.click()}>
            Add pages
          </Button>
          <input
            ref={input}
            type="file"
            accept={PAGE_ACCEPT}
            multiple
            hidden
            onChange={(event) => {
              if (event.target.files) void ws.uploadPages(event.target.files, chapter.id);
              event.target.value = "";
            }}
          />
        </>
      )}
    </div>
  );
}
