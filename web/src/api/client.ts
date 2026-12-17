// gRPC-web client. The Python service hosts the bridge on the same origin as
// the UI, so the browser talks real gRPC framing without a proxy.

import { createClient } from "@connectrpc/connect";

import { Urakatsu, type Page } from "../gen/urakatsu/v1/urakatsu_pb";
import { transport } from "./transport";

export { transport };

export const client = createClient(Urakatsu, transport);

export type AssetKind = "source" | "cleanup" | "render" | "thumbnail" | string;

/** Scene revision the page view was read at; every committed edit bumps it. */
export function pageVersion(page: Page): string {
  return String(page.revision);
}

/**
 * The cache key of one page asset: its content address, so an edit refetches only the assets it
 * changed. Servers without per-asset versions fall back to the revision.
 */
export function assetVersion(page: Page, kind: AssetKind): string {
  return page.assetVersions[kind] ?? pageVersion(page);
}

/**
 * A page asset as a plain HTTP URL, for `<img src>`: the browser loads it lazily, decodes it off the
 * main thread and caches it (the version makes the URL immutable; the server says so).
 */
export function assetHref(projectId: string, pageId: string, kind: AssetKind, version: string): string {
  return `/api/v1/projects/${encodeURIComponent(projectId)}/pages/${encodeURIComponent(pageId)}/assets/${encodeURIComponent(kind)}?v=${encodeURIComponent(version)}`;
}

/** A stitched vertical preview thumbnail of a chapter's top slices (for webtoon chapter previews). */
export function chapterThumbnailHref(projectId: string, chapterId: string, version: string): string {
  return `/api/v1/projects/${encodeURIComponent(projectId)}/chapters/${encodeURIComponent(chapterId)}/thumbnail?v=${encodeURIComponent(version)}`;
}

const urls = new Map<string, string>();
const pending = new Map<string, Promise<string | null>>();

export function assetUrl(projectId: string, pageId: string, kind: AssetKind, version: string): Promise<string | null> {
  const prefix = `${projectId}/${pageId}/${kind}@`;
  const key = prefix + version;
  const cached = urls.get(key);
  if (cached) return Promise.resolve(cached);
  const inflight = pending.get(key);
  if (inflight) return inflight;
  const task = (async () => {
    try {
      const asset = await client.getAsset({ projectId, pageId, kind });
      if (!asset.found) return null;
      const url = URL.createObjectURL(new Blob([asset.data as BlobPart], { type: asset.contentType }));
      for (const [other, value] of urls) {
        if (other.startsWith(prefix) && other !== key) {
          URL.revokeObjectURL(value);
          urls.delete(other);
        }
      }
      urls.set(key, url);
      return url;
    } finally {
      pending.delete(key);
    }
  })();
  pending.set(key, task);
  return task;
}

export function forgetAssets(projectId: string, pageId?: string): void {
  const prefix = pageId ? `${projectId}/${pageId}/` : `${projectId}/`;
  for (const [key, value] of urls) {
    if (key.startsWith(prefix)) {
      URL.revokeObjectURL(value);
      urls.delete(key);
    }
  }
}

/** Hands ``blob`` to the browser as a download named ``filename``. */
export function saveBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  Object.assign(document.createElement("a"), { href: url, download: filename }).click();
  window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

/** How a page is encoded when it is exported as an image. AVIF and JPEG XL are the smallest; JPEG and WebP the most widely read. */
export type ImageFormat = "png" | "jpeg" | "webp" | "avif" | "jxl";

export const IMAGE_FORMATS: Record<ImageFormat, { label: string; extension: string }> = {
  png: { label: "PNG", extension: "png" },
  jpeg: { label: "JPEG", extension: "jpg" },
  webp: { label: "WebP", extension: "webp" },
  avif: { label: "AVIF", extension: "avif" },
  jxl: { label: "JPEG XL", extension: "jxl" },
};

const fileStem = (page: Page) => page.name.trim().replace(/\.[A-Za-z0-9]{1,5}$/, "").replace(/[<>:"/\\|?*\u0000-\u001f]/g, "_") || "page";

/** One page as rendered (translation typeset), named after the page: "012.jpg" saves as "012.png" (or `.avif` and so on). */
export async function exportPage(projectId: string, page: Page, image: ImageFormat = "png"): Promise<void> {
  if (image === "png") {
    const response = await fetch(assetHref(projectId, page.id, "render", pageVersion(page)));
    if (!response.ok) throw new Error(`Export failed: ${response.status} ${response.statusText}`);
    return saveBlob(await response.blob(), `${fileStem(page)}.png`);
  }
  const { blob } = await download(`/api/v1/projects/${projectId}/pages/${page.id}/export?format=${image}`, "");
  saveBlob(blob, `${fileStem(page)}.${IMAGE_FORMATS[image].extension}`);
}

/** A page as a layered Photoshop file: the art, cleanup and brush layers, and each text block as its own layer. */
export async function exportPagePsd(projectId: string, page: Page): Promise<void> {
  const stem = fileStem(page);
  const { blob, filename } = await download(`/api/v1/projects/${projectId}/pages/${page.id}/export?format=psd`, `${stem}.psd`);
  saveBlob(blob, filename);
}

/** How chapters export: comic book, folder of images, one long strip, or layered Photoshop files (in a .zip). */
export type ChapterFormat = "cbz" | "zip" | "strip" | "psd";

const imageQuery = (image: ImageFormat) => (image === "png" ? "" : `&image=${image}`);
const archiveName = (format: ChapterFormat, image: ImageFormat) => (format === "strip" ? IMAGE_FORMATS[image].extension : format === "psd" ? "zip" : format);

/** A chapter's rendered pages as one archive (or one long strip image), with the file name the server chose. `image` is how each page is encoded. */
export function exportChapter(projectId: string, chapterId: string, format: ChapterFormat, image: ImageFormat = "png"): Promise<{ blob: Blob; filename: string }> {
  return download(`/api/v1/projects/${projectId}/chapters/${chapterId}/export?format=${format}${imageQuery(image)}`, `chapter.${archiveName(format, image)}`);
}

/**
 * Chapters exported together: one chapter as `exportChapter` saves it, several as one ZIP named after
 * the project with a `.cbz`, a folder of images or a strip image per chapter.
 */
export function exportChapters(projectId: string, chapterIds: string[], format: ChapterFormat, image: ImageFormat = "png"): Promise<{ blob: Blob; filename: string }> {
  if (chapterIds.length === 1) return exportChapter(projectId, chapterIds[0], format, image);
  const query = new URLSearchParams([["format", format], ...(image === "png" ? [] : [["image", image]]), ...chapterIds.map((id) => ["chapter", id])]);
  return download(`/api/v1/projects/${projectId}/export?${query}`, "chapters.zip");
}

/** Pages picked in the sidebar as one archive (or one long strip image), in project order. */
export function exportPages(projectId: string, pageIds: string[], format: ChapterFormat, image: ImageFormat = "png"): Promise<{ blob: Blob; filename: string }> {
  const query = new URLSearchParams([["format", format], ...(image === "png" ? [] : [["image", image]]), ...pageIds.map((id) => ["page", id])]);
  return download(`/api/v1/projects/${projectId}/export?${query}`, `pages.${archiveName(format, image)}`);
}

async function download(url: string, fallback: string): Promise<{ blob: Blob; filename: string }> {
  const response = await fetch(url);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `Export failed: ${response.status} ${response.statusText}`);
  }
  const disposition = response.headers.get("content-disposition") ?? "";
  const encoded = /filename\*=UTF-8''([^;]+)/i.exec(disposition)?.[1];
  const plain = /filename="([^"]+)"/i.exec(disposition)?.[1];
  return { blob: await response.blob(), filename: encoded ? decodeURIComponent(encoded) : (plain ?? fallback) };
}

/** Replaces pages' source images in one undo step, keeping each page and its work. */
export async function uploadPageSources(projectId: string, swaps: [pageId: string, file: File][]): Promise<void> {
  const form = new FormData();
  for (const [pageId, file] of swaps) {
    form.append("page_ids", pageId);
    form.append("files", file);
  }
  const response = await fetch(`/api/v1/projects/${projectId}/sources`, { method: "PUT", body: form });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `Swap failed: ${response.status} ${response.statusText}`);
  }
}

/** Several pages removed in one undo step. */
export async function removePages(projectId: string, pageIds: string[]): Promise<void> {
  const response = await fetch(`/api/v1/projects/${projectId}/pages/remove`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ page_ids: pageIds }),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `Remove failed: ${response.status} ${response.statusText}`);
  }
}

/** Restitches a webtoon chapter, either automatically (omit `cuts`) or at explicit interior Y cut lines. */
export async function restitchChapterRequest(projectId: string, chapterId: string, cuts?: number[], stripHeight?: number): Promise<void> {
  const hasCuts = cuts !== undefined;
  const response = await fetch(`/api/v1/projects/${encodeURIComponent(projectId)}/chapters/${encodeURIComponent(chapterId)}/restitch`, {
    method: "POST",
    headers: hasCuts ? { "content-type": "application/json" } : undefined,
    body: hasCuts ? JSON.stringify({ cuts, strip_height: stripHeight }) : undefined,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `Restitch failed: ${response.status} ${response.statusText}`);
  }
}

export function describeError(error: unknown): string {
  if (error instanceof Error) return error.message.replace(/^\[\w+\]\s*/, "");
  return String(error);
}
