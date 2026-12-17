// Pure helpers for webtoon stitched strips: viewport virtualization, renderable-work detection,
// and interactive visual cut-line manipulation (drag, insert, remove, slice ranges).

export const MIN_SLICE_HEIGHT = 64;

export interface StripItemLike {
  top: number;
  page: {
    id: string;
    width: number;
    height: number;
  };
}

export interface RenderablePageLike {
  stages: { done: boolean }[];
  rasterLayers: unknown[];
  blocks: { translation: string }[];
}

/** Whether a page has anything beyond its raw source to show in Rendered view (completed stages,
 * manual raster cleanup/paint layers, or manually translated/created text blocks). */
export function hasRenderableWork(page: RenderablePageLike): boolean {
  return (
    page.stages.some((stage) => stage.done) ||
    page.rasterLayers.length > 0 ||
    page.blocks.some((block) => block.translation.trim().length > 0)
  );
}

/** Inclusive `[start, end]` slice indices intersecting the viewport plus ~1 viewport buffer on each side. */
export function visibleSliceWindow(
  items: readonly StripItemLike[],
  scrollTop: number,
  clientHeight: number,
  padY: number,
  zoom: number,
): [number, number] {
  if (items.length === 0) return [0, -1];
  if (zoom <= 0 || clientHeight <= 0) return [0, Math.min(items.length - 1, 3)];
  const viewTop = (scrollTop - padY) / zoom;
  const viewHeight = clientHeight / zoom;
  const buffer = Math.max(viewHeight, 800);
  const minY = viewTop - buffer;
  const maxY = viewTop + viewHeight + buffer;

  let start = items.length;
  let end = -1;
  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    const bottom = item.top + item.page.height;
    if (bottom >= minY && item.top <= maxY) {
      if (i < start) start = i;
      end = i;
    }
  }
  if (end < start) {
    // Scroll is above or below the strip: keep the closest edge slice mounted.
    return viewTop < 0 ? [0, 0] : [items.length - 1, items.length - 1];
  }
  return [start, end];
}

/** Interior cut Y rows implied by a strip's current stacked slice pages. */
export function initialCutsFromItems(items: readonly StripItemLike[]): number[] {
  return items.slice(1).map((item) => Math.round(item.top));
}

/** Clamps a candidate cut row between `prev` and `next` bounds with `MIN_SLICE_HEIGHT` clearance. */
export function clampCutY(y: number, prev: number, next: number, minHeight: number = MIN_SLICE_HEIGHT): number {
  const low = prev + minHeight;
  const high = next - minHeight;
  if (high < low) return Math.round((prev + next) / 2);
  return Math.round(Math.min(high, Math.max(low, y)));
}

/** Moves cut at `index` to `y`, clamped so neither neighboring slice collapses below `MIN_SLICE_HEIGHT`. */
export function moveCut(cuts: readonly number[], index: number, y: number, stripHeight: number, minHeight: number = MIN_SLICE_HEIGHT): number[] {
  if (index < 0 || index >= cuts.length) return [...cuts];
  const prev = index > 0 ? cuts[index - 1] : 0;
  const next = index + 1 < cuts.length ? cuts[index + 1] : stripHeight;
  const clamped = clampCutY(y, prev, next, minHeight);
  if (clamped === cuts[index]) return cuts as number[];
  const updated = [...cuts];
  updated[index] = clamped;
  return updated;
}

/** Inserts a new cut near `y` (sorted), returning `null` if no room meets `MIN_SLICE_HEIGHT`. */
export function insertCut(cuts: readonly number[], y: number, stripHeight: number, minHeight: number = MIN_SLICE_HEIGHT): number[] | null {
  const rounded = Math.round(y);
  let pos = 0;
  while (pos < cuts.length && cuts[pos] < rounded) pos++;
  const prev = pos > 0 ? cuts[pos - 1] : 0;
  const next = pos < cuts.length ? cuts[pos] : stripHeight;
  if (next - prev < minHeight * 2) return null;
  const placed = clampCutY(rounded, prev, next, minHeight);
  if (placed <= prev || placed >= next) return null;
  const updated = [...cuts];
  updated.splice(pos, 0, placed);
  return updated;
}

/** Removes the cut at `index`, merging its two neighboring slices into one. */
export function removeCut(cuts: readonly number[], index: number): number[] {
  if (index < 0 || index >= cuts.length) return [...cuts];
  return cuts.filter((_, i) => i !== index);
}

/** Resulting `[top, bottom)` slice bands for `cuts` on a strip of `stripHeight`. */
export function slicesFromCuts(cuts: readonly number[], stripHeight: number): { top: number; bottom: number; height: number }[] {
  const edges = [0, ...cuts, Math.round(stripHeight)];
  const bands: { top: number; bottom: number; height: number }[] = [];
  for (let i = 0; i < edges.length - 1; i++) {
    const top = edges[i];
    const bottom = edges[i + 1];
    if (bottom > top) bands.push({ top, bottom, height: bottom - top });
  }
  return bands;
}

/** True when `a` and `b` represent different cut sets. */
export function cutsChanged(a: readonly number[], b: readonly number[]): boolean {
  return a.length !== b.length || a.some((value, i) => value !== b[i]);
}

export interface PromptProjectLike {
  chapters: readonly { id: string; name: string; pageIds: readonly string[] }[];
  pages: readonly { id: string; stages: readonly { stage: string; done: boolean }[] }[];
}

export interface RestitchPrompt {
  chapterIds: string[];
  title: string;
  description: string;
  action: string;
  cancel: string;
  danger: boolean;
}

const CORE_STAGES = new Set(["detection", "ocr", "translation", "inpainting"]);

/** Builds the confirmation prompt shown when switching Manga -> Webtoon or changing stitch settings
 * on a project that already has chapters with pages. Returns `null` when all chapters are empty. */
export function buildRestitchPrompt(project: PromptProjectLike, reason: "format" | "settings"): RestitchPrompt | null {
  const chapters = project.chapters.filter((chapter) => chapter.pageIds.length > 0);
  if (chapters.length === 0) return null;
  const byId = new Map(project.pages.map((page) => [page.id, page]));
  const worked = chapters.reduce(
    (sum, chapter) =>
      sum +
      chapter.pageIds.filter((id) => {
        const page = byId.get(id);
        return !!page && page.stages.some((entry) => CORE_STAGES.has(entry.stage) && entry.done);
      }).length,
    0,
  );
  const count = chapters.length;
  const noun = count === 1 ? chapters[0].name : `${count} existing chapters`;
  const loss = worked ? ` Work on ${worked} page${worked === 1 ? "" : "s"} (text, cleanup) will be discarded.` : "";
  return {
    chapterIds: chapters.map((c) => c.id),
    title: reason === "format" ? `Restitch ${noun} for Webtoon?` : `Apply new stitch settings to ${noun}?`,
    description: `Pages will be joined into one continuous strip and re-cut away from text and panels.${loss} You can undo this.`,
    action: "Restitch now",
    cancel: "Keep as is",
    danger: worked > 0,
  };
}
