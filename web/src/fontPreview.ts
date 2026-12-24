// The font under the pointer (or the arrow keys) in a text's font list, which the canvas shows the text in
// until the list closes. It is kept outside the workspace: moving down the list re-renders the canvas alone.

import { useSyncExternalStore } from "react";

/** `font` "" is the typesetting default. */
export type FontPreview = { blockId: string; font: string };

let current: FontPreview | null = null;
const listeners = new Set<() => void>();

export function setFontPreview(next: FontPreview | null): void {
  if (next === current || (next && current && next.blockId === current.blockId && next.font === current.font)) return;
  current = next;
  for (const listener of listeners) listener();
}

const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => void listeners.delete(listener);
};

export function useFontPreview(): FontPreview | null {
  return useSyncExternalStore(subscribe, () => current);
}
