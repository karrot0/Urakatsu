// Font choice: the installed families (from the service) with search, and the typesetting default.
// Pinned fonts are listed first in every picker; they are kept in this browser.
// Moving down the list, with the pointer, the wheel or the arrow keys, tries each font on (`onPreview`).

import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type RefObject } from "react";

import { ChevronDown, Pin, PinOff } from "lucide-react";

import { cn } from "cn";

import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";
import { client } from "../api/client";
import { useFontFaces } from "../fontFaces";
import { useWorkspace } from "../state/workspace";
import { Popover } from "./primitives";

let fontCache: Promise<string[]> | null = null;
export function useFontFamilies(): string[] {
  const [families, setFamilies] = useState<string[]>([]);
  useEffect(() => {
    fontCache ??= client.listFonts({}).then((list) => list.families.map((f) => f.name).sort((a, b) => a.localeCompare(b)));
    void fontCache.then(setFamilies).catch(() => setFamilies([]));
  }, []);
  return families;
}

/** The font a block without its own font typesets in: the first of Settings > Typesetting's default fonts that is installed. */
export function useDefaultFont(): string | undefined {
  const ws = useWorkspace();
  const installed = useFontFamilies();
  const preferred = ws.config?.fontFamilies ?? [];
  const names = new Set(installed.map((family) => family.toLowerCase()));
  return preferred.find((family) => names.has(family.toLowerCase())) ?? preferred[0];
}

const PINNED_KEY = "urakatsu.pinnedFonts";

function loadPinned(): string[] {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(PINNED_KEY) ?? "[]");
    return Array.isArray(stored) ? stored.filter((family) => typeof family === "string") : [];
  } catch {
    return [];
  }
}

function savePinned(pinned: string[]): void {
  try {
    localStorage.setItem(PINNED_KEY, JSON.stringify(pinned));
  } catch {
    // Storage is off or full: the pins last until the picker closes.
  }
}

// A font is tried on once the pointer rests on it this long, so a quick pass over the list asks for nothing.
const PREVIEW_MS = 70;
const PAGE_ROWS = 8;

const popupItem = (selected: boolean, active: boolean) =>
  cn(
    "flex w-full min-h-[30px] cursor-default items-center gap-2 rounded-control px-2 py-0.5 text-left text-sm text-fg outline-none transition-colors duration-[20ms] ease-in select-none",
    selected ? "bg-selected" : active ? "bg-hover" : "focus-visible:bg-hover",
    active && "shadow-[inset_2px_0_0_var(--brand)]",
  );

export function FontPicker({
  value,
  onChange,
  onPreview,
  disabled,
  placeholder = "Typesetting default",
  defaultFont,
  beside,
}: {
  value: string;
  onChange: (value: string) => void;
  /** The font highlighted in the open list ("" for the default), or null once none is and nothing was picked. */
  onPreview?: (value: string | null) => void;
  disabled?: boolean;
  placeholder?: string;
  /** The font an empty value falls back to; shown by name instead of the placeholder. */
  defaultFont?: string;
  /** Opens the list beside this rather than under the field, so it does not cover the text the fonts are tried on. */
  beside?: RefObject<Element | null>;
}) {
  const families = useFontFamilies();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [pinned, setPinned] = useState(loadPinned);
  const shown = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const found = needle ? families.filter((f) => f.toLowerCase().includes(needle)) : families;
    return [...found.filter((f) => pinned.includes(f)), ...found.filter((f) => !pinned.includes(f))].slice(0, 300);
  }, [families, query, pinned]);
  // The highlighted row: 0 is the default, then the fonts as listed. Null until the pointer or a key picks one.
  const [active, setActive] = useState<number | null>(null);
  const options = useMemo(() => ["", ...shown], [shown]);
  const listId = useId();
  const list = useRef<HTMLDivElement>(null);
  // Where the pointer is over the list: a scroll moves the rows under it.
  const pointer = useRef<{ x: number; y: number } | null>(null);
  // The arrow keys scroll the list too; the row that comes under a resting pointer then is not a choice.
  const byKeys = useRef(false);
  const highlighted = active === null ? undefined : options[active];
  const preview = useRef(onPreview);
  preview.current = onPreview;
  useEffect(() => {
    if (!open || highlighted === undefined) return;
    const timer = window.setTimeout(() => preview.current?.(highlighted), PREVIEW_MS);
    return () => window.clearTimeout(timer);
  }, [open, highlighted]);
  useEffect(() => () => preview.current?.(null), []);
  const close = (picked: boolean) => {
    setOpen(false);
    setActive(null);
    setQuery("");
    pointer.current = null;
    if (!picked) preview.current?.(null);
  };
  const pick = (family: string) => {
    onChange(family);
    close(true);
  };
  const highlightAt = (x: number, y: number) => {
    const row = document.elementFromPoint(x, y)?.closest<HTMLElement>("[data-font-row]");
    if (row && list.current?.contains(row)) setActive(Number(row.dataset.fontRow));
  };
  const onKeyDown = (event: KeyboardEvent) => {
    const steps: Record<string, number> = { ArrowDown: 1, ArrowUp: -1, PageDown: PAGE_ROWS, PageUp: -PAGE_ROWS };
    const step = steps[event.key];
    if (step) {
      event.preventDefault();
      byKeys.current = true;
      // From the font in use, or the top of a search.
      const from = active ?? (query.trim() ? 0 : Math.max(options.indexOf(value), 0));
      const next = Math.min(Math.max(from + step, 0), options.length - 1);
      setActive(next);
      list.current?.querySelector(`[data-font-row="${next}"]`)?.scrollIntoView({ block: "nearest" });
    } else if (event.key === "Enter") {
      event.preventDefault();
      const chosen = highlighted ?? (query.trim() ? shown[0] : undefined);
      if (chosen !== undefined) pick(chosen);
    }
  };
  const togglePin = (family: string) => {
    const next = pinned.includes(family) ? pinned.filter((f) => f !== family) : [...pinned, family];
    setPinned(next);
    savePinned(next);
  };
  useFontFaces(open ? [value || defaultFont, ...shown] : [value || defaultFont]);
  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        if (!next) return close(false);
        setOpen(true);
        setPinned(loadPinned()); // another picker may have changed them
      }}
      align="start"
      side={beside ? "right" : undefined}
      anchor={beside}
      className="w-[280px] p-1"
      trigger={
        <button
          type="button"
          className="inline-flex h-[26px] w-full min-w-0 cursor-default items-center justify-between gap-1 rounded-control bg-surface py-0 pr-0.5 pl-1 text-left text-xs text-fg shadow-[inset_0_0_0_1px_var(--border)] [transition:background-color_20ms_ease-in,box-shadow_100ms_ease-out] hover:bg-[color-mix(in_oklab,var(--surface),var(--n-950)_3%)] focus-visible:shadow-focus focus-visible:outline-none data-[popup-open]:shadow-focus disabled:pointer-events-none disabled:opacity-50"
          disabled={disabled}
          aria-label="Font"
        >
          <span className="min-w-0 flex-1 truncate text-sm" style={value || defaultFont ? { fontFamily: `"${value || defaultFont}"` } : undefined}>
            {value ||
              (defaultFont ? (
                <>
                  {defaultFont}
                  <span className="font-sans text-xs text-fg-3"> default</span>
                </>
              ) : (
                <span className="text-fg-3">{placeholder}</span>
              ))}
          </span>
          <ChevronDown size={14} className="flex-none text-icon-2" />
        </button>
      }
    >
      <Input className="mb-1 h-7" placeholder="Search fonts" aria-label="Search fonts" value={query}
        onChange={(e) => {
          setQuery(e.target.value);
          setActive(null);
          preview.current?.(null);
        }}
        onKeyDown={onKeyDown}
        role="combobox"
        aria-expanded
        aria-controls={listId}
        aria-activedescendant={active === null ? undefined : `${listId}-${active}`}
        autoFocus
      />
      <ScrollArea
        ref={list}
        id={listId}
        viewportClassName="max-h-[300px]"
        role="listbox"
        aria-label="Fonts"
        onPointerMove={(event) => {
          if (event.pointerType === "touch") return; // a finger scrolls the list, a tap picks
          const last = pointer.current;
          if (last && last.x === event.clientX && last.y === event.clientY) return;
          pointer.current = { x: event.clientX, y: event.clientY };
          byKeys.current = false;
          highlightAt(event.clientX, event.clientY);
        }}
        onWheelCapture={() => (byKeys.current = false)}
        onScrollCapture={() => {
          if (!byKeys.current && pointer.current) highlightAt(pointer.current.x, pointer.current.y);
        }}
        onPointerLeave={() => {
          pointer.current = null;
          if (byKeys.current) return;
          setActive(null);
          preview.current?.(null);
        }}
      >
        <button
          role="option"
          id={`${listId}-0`}
          data-font-row={0}
          aria-selected={!value}
          className={popupItem(false, active === 0)}
          onClick={() => pick("")}
        >
          <span className="text-fg-2">{defaultFont ? `Default (${defaultFont})` : placeholder}</span>
        </button>
        {shown.map((family, index) => {
          const isPinned = pinned.includes(family);
          const lastPinned = isPinned && index + 1 < shown.length && !pinned.includes(shown[index + 1]);
          return (
            <div key={family} role="presentation" data-font-row={index + 1} className={cn("group relative", lastPinned && "mb-1 border-b border-line-soft pb-1")}>
              <button
                role="option"
                id={`${listId}-${index + 1}`}
                aria-selected={family === value}
                className={cn(popupItem(family === value, active === index + 1), "pr-8")}
                style={{ fontFamily: `"${family}"` }}
                onClick={() => pick(family)}
              >
                <span className="min-w-0 truncate">{family}</span>
              </button>
              <button
                type="button"
                aria-pressed={isPinned}
                aria-label={`${isPinned ? "Unpin" : "Pin"} ${family}`}
                title={isPinned ? "Unpin" : "Pin to the top of the list"}
                className={cn(
                  "absolute top-[3px] right-1 inline-flex size-6 cursor-pointer items-center justify-center rounded-control outline-none text-icon-2 hover:bg-hover focus-visible:opacity-100 focus-visible:shadow-focus",
                  !isPinned && "opacity-0 group-hover:opacity-100 pointer-coarse:opacity-100",
                )}
                onClick={() => togglePin(family)}
              >
                {isPinned ? <PinOff size={14} className="hidden group-hover:block" /> : null}
                <Pin size={14} className={cn(isPinned && "group-hover:hidden")} />
              </button>
            </div>
          );
        })}
        {families.length > 0 && shown.length === 0 && <p className="p-2 text-xs tracking-[0.005em] text-fg-2">No fonts match.</p>}
      </ScrollArea>
    </Popover>
  );
}
