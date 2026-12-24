// How the render laid out a page's texts, shared by the canvas's text editor and the type inspector.

import { useEffect, useState } from "react";

import type { Page } from "./gen/urakatsu/v1/urakatsu_pb";

/** How the render laid out a text block: the size auto-fit chose and where its lines (or columns) start. */
export type BlockLayout = { font_size: number; line_starts: number[]; writing_mode: string };

const textLayouts = new Map<string, Promise<Record<string, BlockLayout>>>();

/** The page's text layout as rendered at its current revision (the service renders it if need be). */
export function useTextLayout(projectId: string | undefined, page: Page | undefined): Record<string, BlockLayout> | null {
  const pageId = page?.id;
  const revision = page?.revision;
  const key = `${projectId}/${pageId}@${revision}`;
  const [layouts, setLayouts] = useState<{ key: string; value: Record<string, BlockLayout> } | null>(null);
  useEffect(() => {
    if (!projectId || !pageId) return;
    let alive = true;
    if (!textLayouts.has(key)) {
      const url = `/api/v1/projects/${encodeURIComponent(projectId)}/pages/${encodeURIComponent(pageId)}/text-layout?v=${revision}`;
      textLayouts.set(key, fetch(url).then((response) => (response.ok ? response.json() : {})).catch(() => ({})));
    }
    void textLayouts.get(key)!.then((value) => alive && setLayouts({ key, value }));
    return () => {
      alive = false;
    };
  }, [key, projectId, pageId, revision]);
  return layouts?.key === key ? layouts.value : (layouts?.value ?? null);
}
