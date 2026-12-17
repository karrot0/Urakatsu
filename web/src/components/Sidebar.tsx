// Project sidebar: Project -> Chapters -> Pages, reorderable with dnd-kit.
//
// Chapters and pages share one DndContext. Sortable ids carry their kind ("c:" or "p:")
// so the collision check can keep a dragged chapter among chapters, and let a dragged
// page land on another page or on a chapter (appending to it). Pages move between
// chapters live in onDragOver; the final order is committed once, on drop.

import {
  DndContext,
  DragOverlay,
  KeyboardSensor,
  MeasuringStrategy,
  PointerSensor,
  closestCenter,
  pointerWithin,
  useSensor,
  useSensors,
  type CollisionDetection,
  type DragEndEvent,
  type DragOverEvent,
  type DragStartEvent,
  type UniqueIdentifier,
} from "@dnd-kit/core";
import { SortableContext, arrayMove, sortableKeyboardCoordinates, useSortable, verticalListSortingStrategy } from "@dnd-kit/sortable";
import { CSS } from "@dnd-kit/utilities";
import {
  ArrowLeft,
  Boxes,
  ChevronRight,
  CircleCheck,
  Download,
  Eye,
  EyeOff,
  FileDown,
  FolderUp,
  GalleryVertical,
  GripVertical,
  ImagePlus,
  Link2,
  LoaderCircle,
  MoreHorizontal,
  Pencil,
  Plus,
  RotateCw,
  Scissors,
  Settings,
  ShieldCheck,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { memo, useCallback, useEffect, useMemo, useRef, useState, type HTMLAttributes, type KeyboardEvent, type MouseEvent as ReactMouseEvent, type PointerEventHandler, type PointerEvent as ReactPointerEvent, type ReactNode, type RefObject } from "react";

import { Button } from "@/components/ui/button";
import { cn } from "cn";
import { assetHref, assetVersion, chapterThumbnailHref, describeError, exportChapters, exportPage, exportPagePsd, IMAGE_FORMATS, saveBlob, type ChapterFormat, type ImageFormat } from "../api/client";
import { PAGE_ACCEPT } from "../api/imports";
import { exportScript, SCRIPT_FORMATS, type ScriptFormat } from "../api/scripts";
import { chapterNumber, sources, type LinkView, type LinkedChapter } from "../api/sources";
import type { Page, Project } from "../gen/urakatsu/v1/urakatsu_pb";
import { STAGES, chapterOf, pageComplete, selectedChapters, selectedPages, stageDone, useWorkspaceGetter, useWorkspacePick, type ChapterLayout, type Workspace } from "../state/workspace";
import { AutomationsButton } from "./Automations";
import { confirm } from "./ConfirmDialog";
import { KomgaButton } from "./Komga";
import { MemoryMeter } from "./MemoryMeter";
import { ActionMenu, ContextActions, Tooltip, type MenuAction } from "./primitives";
import { KnowledgeButton } from "./Knowledge";
import { ProjectFormatButton } from "./ProjectFormat";
import { openScriptDialog, ScriptButton } from "./ScriptDialog";
import { swapSources } from "./swapSource";
import { ScrollArea } from "@/components/ui/scroll-area";
import { TitleBarInset } from "./WindowControls";
import { features } from "../edition";

const CHAPTER = "c:";
const PAGE = "p:";
const kindOf = (id: UniqueIdentifier) => (String(id).startsWith(CHAPTER) ? "chapter" : "page");
const rawId = (id: UniqueIdentifier) => String(id).slice(2);

/** dnd-kit types its listener map loosely; the row starts a pointer drag, the grip also handles keys. */
const pointerStart = (listeners: Record<string, Function> | undefined) => listeners?.onPointerDown as PointerEventHandler<HTMLDivElement> | undefined;

const ROW = "relative flex min-h-[30px] items-center gap-0.5 rounded-control pr-0.5 transition-[background-color] duration-[20ms] ease-in";
const GRIP =
  "inline-flex h-[22px] w-4 cursor-grab touch-none items-center justify-center rounded-pill border-0 bg-transparent text-icon-2 transition-opacity duration-100 ease-out active:cursor-grabbing focus-visible:shadow-focus";
const GRIP_HIDDEN = "opacity-0 group-hover:opacity-100 focus-visible:opacity-100";
const DISCLOSURE =
  "inline-flex h-[22px] w-[22px] cursor-pointer items-center justify-center rounded-pill border-0 bg-transparent text-icon-2 transition-[background-color] duration-[20ms] ease-in hover:bg-hover hover:text-icon focus-visible:shadow-focus";
const ACTIONS =
  "absolute top-1/2 flex -translate-y-1/2 items-center gap-0.5 pl-1 opacity-0 shadow-[-8px_0_8px_-4px_var(--surface-sunk)] transition-opacity duration-100 ease-out group-focus-within:opacity-100 group-hover:opacity-100";
const ACTIONS_BG = "[background:linear-gradient(var(--hover),var(--hover)),var(--surface-sunk)]";
const ACTIONS_BG_ACTIVE = "[background:linear-gradient(var(--selected),var(--selected)),var(--surface-sunk)]";
const THUMB = "h-8 w-6 flex-none rounded-pill bg-surface-fill object-cover shadow-[0_0_0_1px_var(--border-soft)]";
const COVER = "h-[46px] w-8 flex-none rounded-pill bg-surface-fill object-cover";

function layoutOf(project: Project): ChapterLayout[] {
  return project.chapters.map((chapter) => ({ id: chapter.id, pageIds: [...chapter.pageIds] }));
}

function sameLayout(a: ChapterLayout[], b: ChapterLayout[]): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

type Entry = { kind: "local"; chapter: ChapterLayout; index: number } | { kind: "remote"; chapter: LinkedChapter };

/**
 * Local chapters in their own order, with the linked source's chapters that are not downloaded
 * yet slotted in by source order: each goes before the first downloaded chapter that follows it.
 */
function mergeChapters(layout: ChapterLayout[], link: LinkView | null | undefined, withRemote: boolean): Entry[] {
  const local: Entry[] = layout.map((chapter, index) => ({ kind: "local", chapter, index }));
  if (!link || !withRemote) return local;
  const position = new Map(link.chapters.map((chapter, index) => [chapter.id, index]));
  const downloaded = new Map(link.chapters.filter((c) => c.chapter_id).map((c) => [c.chapter_id!, position.get(c.id)!]));
  const pending = link.chapters.filter((c) => !c.chapter_id);
  const merged: Entry[] = [];
  for (const entry of local) {
    const at = downloaded.get(entry.chapter.id);
    if (at !== undefined) while (pending.length && position.get(pending[0].id)! < at) merged.push({ kind: "remote", chapter: pending.shift()! });
    merged.push(entry);
  }
  for (const chapter of pending) merged.push({ kind: "remote", chapter });
  return merged;
}

/** Whether the source's undownloaded chapters show in the tree, remembered per project. */
function useShowRemote(projectId: string): [boolean, () => void] {
  const key = `urakatsu.remote.${projectId}`;
  const [show, setShow] = useState(() => {
    try {
      return localStorage.getItem(key) !== "hidden";
    } catch {
      return true;
    }
  });
  const toggle = useCallback(() => {
    setShow((current) => {
      try {
        localStorage.setItem(key, current ? "hidden" : "shown");
      } catch {
        /* storage unavailable */
      }
      return !current;
    });
  }, [key]);
  return [show, toggle];
}

/** Which chapters are open, remembered per project in this browser. */
function useExpanded(projectId: string): [(id: string) => boolean, (id: string, open?: boolean) => void] {
  const key = `urakatsu.expanded.${projectId}`;
  const [state, setState] = useState<Record<string, boolean>>(() => {
    try {
      return JSON.parse(localStorage.getItem(key) ?? "{}");
    } catch {
      return {};
    }
  });
  useEffect(() => {
    try {
      localStorage.setItem(key, JSON.stringify(state));
    } catch {
      /* storage unavailable */
    }
  }, [key, state]);
  const isOpen = useCallback((id: string) => state[id] ?? true, [state]);
  const toggle = useCallback((id: string, open?: boolean) => setState((s) => ({ ...s, [id]: open ?? !(s[id] ?? true) })), []);
  return [isOpen, toggle];
}

/** Edge band (px) of the list where a rectangle drag scrolls it, and the fastest scroll per frame. */
const MARQUEE_EDGE = 28;
const MARQUEE_SPEED = 14;

/**
 * Rectangle selection over the page rows, as file managers do: press on empty space in the list
 * (between or below the rows; a row itself drags to reorder) and drag. Pages whose rows the
 * rectangle touches become the selection; Ctrl/Cmd or Shift adds them to the pages already picked.
 * Near the list's top or bottom edge it scrolls, so long chapters can be swept. A click on empty
 * space without a drag goes back to the current page alone.
 */
function useMarquee(content: RefObject<HTMLDivElement | null>) {
  const getWorkspace = useWorkspaceGetter();
  const [box, setBox] = useState<{ x: number; y: number; width: number; height: number } | null>(null);

  const onPointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      const el = content.current;
      const target = event.target as HTMLElement;
      if (!el || event.button !== 0 || event.pointerType === "touch") return;
      if (target !== el && !target.hasAttribute("data-marquee")) return;
      const viewport = el.closest<HTMLElement>('[data-slot="scroll-area-viewport"]');
      const additive = event.ctrlKey || event.metaKey || event.shiftKey;
      const start = getWorkspace();
      const base = additive ? (selectedPages(start).length ? selectedPages(start) : start.pageId ? [start.pageId] : []) : [];
      const first = el.getBoundingClientRect();
      const origin = { x: event.clientX - first.left, y: event.clientY - first.top };
      let pointer = { x: event.clientX, y: event.clientY };
      let moved = false;
      let frame = 0;
      let last = "";
      el.setPointerCapture(event.pointerId);
      event.preventDefault();

      const update = () => {
        const rect = el.getBoundingClientRect();
        const x = pointer.x - rect.left;
        const y = pointer.y - rect.top;
        const area = { x: Math.min(origin.x, x), y: Math.min(origin.y, y), width: Math.abs(x - origin.x), height: Math.abs(y - origin.y) };
        if (!moved && area.width < 4 && area.height < 4) return;
        moved = true;
        setBox(area);
        const hit: string[] = [];
        for (const row of el.querySelectorAll<HTMLElement>("[data-page-id]")) {
          const r = row.getBoundingClientRect();
          const top = r.top - rect.top;
          const left = r.left - rect.left;
          if (top < area.y + area.height && top + r.height > area.y && left < area.x + area.width && left + r.width > area.x) hit.push(row.dataset.pageId!);
        }
        const picked = [...base, ...hit.filter((id) => !base.includes(id))];
        const key = picked.join(",");
        if (picked.length && key !== last) {
          last = key;
          getWorkspace().selectPages(picked);
        }
      };
      const scroll = () => {
        frame = 0;
        if (!viewport) return;
        const bounds = viewport.getBoundingClientRect();
        const over = pointer.y < bounds.top + MARQUEE_EDGE ? pointer.y - bounds.top - MARQUEE_EDGE : pointer.y > bounds.bottom - MARQUEE_EDGE ? pointer.y - bounds.bottom + MARQUEE_EDGE : 0;
        if (!over) return;
        const step = Math.max(-MARQUEE_SPEED, Math.min(MARQUEE_SPEED, Math.round((over / MARQUEE_EDGE) * MARQUEE_SPEED)));
        if (!step) return;
        viewport.scrollTop += step;
        update();
        frame = requestAnimationFrame(scroll);
      };
      const move = (e: PointerEvent) => {
        pointer = { x: e.clientX, y: e.clientY };
        update();
        if (!frame) frame = requestAnimationFrame(scroll);
      };
      const end = () => {
        el.removeEventListener("pointermove", move);
        el.removeEventListener("pointerup", end);
        el.removeEventListener("pointercancel", end);
        if (frame) cancelAnimationFrame(frame);
        setBox(null);
        const now = getWorkspace();
        if (!moved && !additive && now.pageId && selectedPages(now).length) now.selectPage(now.pageId);
      };
      el.addEventListener("pointermove", move);
      el.addEventListener("pointerup", end);
      el.addEventListener("pointercancel", end);
    },
    [content, getWorkspace],
  );
  return { box, onPointerDown };
}

// dnd-kit options as constants: a new object each render changes its context and re-renders every row.
const POINTER_SENSOR = { activationConstraint: { distance: 5 } };
const KEYBOARD_SENSOR = { coordinateGetter: sortableKeyboardCoordinates };
const MEASURING = { droppable: { strategy: MeasuringStrategy.Always } };

export function Sidebar() {
  const ws = useWorkspacePick("project", "pageId", "link", "job", "importing");
  const project = ws.project!;
  const base = useMemo(() => layoutOf(project), [project]);
  const [draft, setDraft] = useState<ChapterLayout[] | null>(null);
  const [active, setActive] = useState<UniqueIdentifier | null>(null);
  const [overChapter, setOverChapter] = useState<string | null>(null);
  const [isOpen, toggle] = useExpanded(project.id);
  const [showRemote, toggleRemote] = useShowRemote(project.id);
  const upload = useRef<HTMLInputElement>(null);
  const uploadFolder = useRef<HTMLInputElement>(null);
  const uploadTarget = useRef<string | undefined>(undefined);
  const [fileOver, setFileOver] = useState(false);
  const listRef = useRef<HTMLDivElement>(null);
  const marquee = useMarquee(listRef);

  const layout = draft ?? base;
  const pages = useMemo(() => new Map(project.pages.map((page) => [page.id, page])), [project.pages]);
  const names = useMemo(() => new Map(project.chapters.map((chapter) => [chapter.id, chapter.name])), [project.chapters]);
  const draggingChapter = active !== null && kindOf(active) === "chapter";
  const busy = ws.job?.status === "running";
  const currentChapter = chapterOf(ws, ws.pageId) ?? project.chapters[project.chapters.length - 1];
  const entries = useMemo(() => mergeChapters(layout, ws.link, showRemote && !draggingChapter), [layout, ws.link, showRemote, draggingChapter]);
  const waiting = ws.link?.chapters.filter((c) => !c.chapter_id).length ?? 0;
  const shared = useMemo(() => {
    const seen = new Set<string>();
    const twice = new Set<string>();
    for (const c of ws.link?.chapters ?? []) (seen.has(c.name) ? twice : seen).add(c.name);
    return twice;
  }, [ws.link]);

  const getWorkspace = useWorkspaceGetter();
  const remoteActions = useMemo<RemoteActions>(
    () => ({
      download: (id) => void getWorkspace().downloadChapters([id]),
      cancel: (id) => void getWorkspace().cancelDownload(id),
      check: (url, id) => getWorkspace().openBrowser({ system: getWorkspace().link!.system, url }, () => void getWorkspace().downloadChapters([id])),
    }),
    [],
  );

  const sensors = useSensors(useSensor(PointerSensor, POINTER_SENSOR), useSensor(KeyboardSensor, KEYBOARD_SENSOR));
  const chapterIds = useMemo(() => layout.map((c) => CHAPTER + c.id), [layout]);

  const collision: CollisionDetection = useCallback((args) => {
    if (kindOf(args.active.id) === "chapter") {
      return closestCenter({ ...args, droppableContainers: args.droppableContainers.filter((c) => kindOf(c.id) === "chapter") });
    }
    const hits = pointerWithin(args);
    const page = hits.find((hit) => kindOf(hit.id) === "page");
    if (page) return [page];
    const chapter = hits.find((hit) => kindOf(hit.id) === "chapter");
    if (chapter) return [chapter];
    return closestCenter({ ...args, droppableContainers: args.droppableContainers.filter((c) => kindOf(c.id) === "page") });
  }, []);

  const onDragStart = ({ active }: DragStartEvent) => {
    setActive(active.id);
    setDraft(layoutOf(project));
  };

  const onDragOver = ({ active, over }: DragOverEvent) => {
    if (!over || kindOf(active.id) !== "page") return;
    const pageId = rawId(active.id);
    const overIsChapter = kindOf(over.id) === "chapter";
    setDraft((prev) => {
      if (!prev) return prev;
      const from = prev.findIndex((c) => c.pageIds.includes(pageId));
      const to = overIsChapter ? prev.findIndex((c) => c.id === rawId(over.id)) : prev.findIndex((c) => c.pageIds.includes(rawId(over.id)));
      if (to >= 0) setOverChapter(prev[to].id);
      if (from < 0 || to < 0 || from === to) return prev;
      const next = prev.map((c) => ({ ...c, pageIds: c.pageIds.filter((id) => id !== pageId) }));
      const target = next[to].pageIds;
      let index = target.length;
      if (!overIsChapter) {
        const translated = active.rect.current.translated;
        const below = translated ? translated.top > over.rect.top + over.rect.height / 2 : false;
        index = target.indexOf(rawId(over.id)) + (below ? 1 : 0);
      }
      target.splice(index, 0, pageId);
      return next;
    });
  };

  const onDragEnd = ({ active, over }: DragEndEvent) => {
    let next = draft;
    if (next && over) {
      if (kindOf(active.id) === "chapter" && kindOf(over.id) === "chapter") {
        const from = next.findIndex((c) => c.id === rawId(active.id));
        const to = next.findIndex((c) => c.id === rawId(over.id));
        if (from !== to) next = arrayMove(next, from, to);
      } else if (kindOf(active.id) === "page" && kindOf(over.id) === "page") {
        const chapter = next.find((c) => c.pageIds.includes(rawId(active.id)));
        if (chapter?.pageIds.includes(rawId(over.id))) {
          const from = chapter.pageIds.indexOf(rawId(active.id));
          const to = chapter.pageIds.indexOf(rawId(over.id));
          if (from !== to) next = next.map((c) => (c === chapter ? { ...c, pageIds: arrayMove(c.pageIds, from, to) } : c));
        }
      }
    }
    setActive(null);
    setOverChapter(null);
    setDraft(null);
    if (next && over && !sameLayout(next, base)) void ws.arrange(next);
  };

  const onDragCancel = () => {
    setActive(null);
    setOverChapter(null);
    setDraft(null);
  };

  const addPagesTo = (chapterId?: string) => {
    uploadTarget.current = chapterId;
    upload.current?.click();
  };

  const createChapter = async () => {
    await ws.createChapter(`Chapter ${project.chapters.length + 1}`);
  };

  return (
    <aside className="flex min-h-0 flex-1 flex-col bg-surface-sunk shadow-[inset_-1px_0_0_var(--border-soft)]" aria-label="Chapters and pages">
      <ProjectHead />
      <SourceBar />

      <div className="flex h-7 items-center justify-between pr-2 pl-3 text-xs text-fg-3">
        <span>Chapters</span>
        <span className="inline-flex gap-0.5">
          {ws.link && waiting > 0 && (
            <Button
              variant="ghost"
              size="icon-xs"
              className="aria-pressed:bg-transparent aria-pressed:text-fg-2 aria-pressed:[&_svg]:text-icon-2"
              title={showRemote ? `Hide chapters not downloaded (${waiting})` : `Show chapters not downloaded (${waiting})`}
              aria-label={showRemote ? "Hide chapters not downloaded" : "Show chapters not downloaded"}
              aria-pressed={showRemote}
              onClick={toggleRemote}
            >
              {showRemote ? <Eye size={14} /> : <EyeOff size={14} />}
            </Button>
          )}
          <ScriptButton />
          <Button variant="ghost" size="icon-xs" title="New chapter" aria-label="New chapter" disabled={busy} onClick={() => void createChapter()}>
            <Plus size={14} />
          </Button>
        </span>
      </div>
      <SelectionBar />

      <ScrollArea className="flex-1" contentClassName="flex min-h-full flex-col">
        <div ref={listRef} className="relative flex flex-1 flex-col px-1 pb-3 select-none" onPointerDown={marquee.onPointerDown}>
        <DndContext
          sensors={sensors}
          collisionDetection={collision}
          measuring={MEASURING}
          onDragStart={onDragStart}
          onDragOver={onDragOver}
          onDragEnd={onDragEnd}
          onDragCancel={onDragCancel}
        >
          <SortableContext items={chapterIds} strategy={verticalListSortingStrategy}>
            {entries.map((entry) =>
              entry.kind === "remote" ? (
                <RemoteChapterRow key={`remote:${entry.chapter.id}`} chapter={entry.chapter} showGroup={shared.has(entry.chapter.name)} actions={remoteActions} />
              ) : (
                <ChapterItem
                  key={entry.chapter.id}
                  chapter={entry.chapter}
                  name={names.get(entry.chapter.id) ?? `Chapter ${entry.index + 1}`}
                  pages={pages}
                  open={isOpen(entry.chapter.id) && !draggingChapter}
                  dropTarget={overChapter === entry.chapter.id && !isOpen(entry.chapter.id)}
                  disabled={busy}
                  onToggle={() => toggle(entry.chapter.id)}
                  onOpen={() => toggle(entry.chapter.id, true)}
                  onAddPages={() => addPagesTo(entry.chapter.id)}
                />
              ),
            )}
          </SortableContext>
          {entries.length === 0 && (
            <div className="px-2 py-1 text-xs text-fg-3">
              No chapters. <button className="cursor-pointer p-0 text-brand" onClick={() => void createChapter()}>Add chapter</button>
            </div>
          )}
          <DragOverlay dropAnimation={{ duration: 150, easing: "cubic-bezier(.2, 1, .2, 1)" }}>
            {active !== null && kindOf(active) === "chapter" && (
              <div className="cursor-grabbing rounded-control bg-surface-over shadow-overlay">
                <ChapterRowView name={names.get(rawId(active)) ?? ""} count={layout.find((c) => c.id === rawId(active))?.pageIds.length ?? 0} open={false} overlay />
              </div>
            )}
            {active !== null && kindOf(active) === "page" && pages.get(rawId(active)) && (
              <div className="cursor-grabbing rounded-control bg-surface-over shadow-overlay">
                <PageRowView page={pages.get(rawId(active))!} number={0} projectId={project.id} overlay />
              </div>
            )}
          </DragOverlay>
        </DndContext>
          {/* Room below the rows to start a rectangle selection, however long the list. */}
          <div data-marquee className="min-h-10 flex-1" aria-hidden />
          {marquee.box && (
            <div
              className="pointer-events-none absolute z-10 rounded-[2px] border border-brand bg-[color-mix(in_oklab,var(--brand)_12%,transparent)]"
              style={{ left: marquee.box.x, top: marquee.box.y, width: marquee.box.width, height: marquee.box.height }}
              aria-hidden
            />
          )}
        </div>
      </ScrollArea>

      <div className="flex flex-col gap-1 p-2 shadow-[inset_0_1px_0_var(--border-soft)]">
        <div className="flex gap-1">
          <div
            className={cn(
              "flex h-10 min-w-0 flex-1 cursor-pointer items-center justify-center gap-2 rounded-control border border-dashed text-xs text-fg-3 [transition:background-color_var(--t-hover),color_var(--t-ui)]",
              fileOver ? "border-brand bg-hover text-fg-2" : "border-line-strong hover:bg-hover hover:text-fg-2",
            )}
            role="button"
            tabIndex={0}
            onClick={() => addPagesTo(currentChapter?.id)}
            onKeyDown={(event) => (event.key === "Enter" || event.key === " ") && addPagesTo(currentChapter?.id)}
            onDragOver={(event) => {
              if (!event.dataTransfer.types.includes("Files")) return;
              event.preventDefault();
              setFileOver(true);
            }}
            onDragLeave={() => setFileOver(false)}
            onDrop={(event) => {
              event.preventDefault();
              setFileOver(false);
              void ws.uploadPages(event.dataTransfer, currentChapter?.id);
            }}
          >
            {ws.importing ? (
              <>
                <LoaderCircle size={14} className="animate-spin text-brand motion-reduce:animate-none" aria-hidden />
                <span className="truncate">
                  Importing {ws.importing} file{ws.importing === 1 ? "" : "s"}…
                </span>
              </>
            ) : (
              <>
                <Upload size={14} />
                <span className="truncate">Add pages{currentChapter ? ` to ${currentChapter.name}` : ""}</span>
              </>
            )}
          </div>
          <Tooltip content="Add a folder: each folder of images becomes a chapter" side="top">
            <Button variant="outline" className="h-10 w-10 shrink-0 px-0" aria-label="Add a folder" onClick={() => uploadFolder.current?.click()}>
              <FolderUp size={16} />
            </Button>
          </Tooltip>
        </div>
        <input
          ref={uploadFolder}
          type="file"
          {...{ webkitdirectory: "" }}
          multiple
          hidden
          onChange={(event) => {
            if (event.target.files) void ws.uploadPages(event.target.files, currentChapter?.id);
            event.target.value = "";
          }}
        />
        <input
          ref={upload}
          type="file"
          accept={PAGE_ACCEPT}
          multiple
          hidden
          onChange={(event) => {
            if (event.target.files) {
              const target = uploadTarget.current;
              if (target) toggle(target, true);
              void ws.uploadPages(event.target.files, target);
            }
            event.target.value = "";
          }}
        />
        <div className="flex items-center gap-1">
          <Tooltip content="Settings" side="right">
            <Button variant="ghost" size="icon-sm" aria-label="Settings" onClick={() => ws.setSettingsOpen(true)}>
              <Settings size={16} />
            </Button>
          </Tooltip>
          {features.models && (
            <Tooltip content="Models" side="top">
              <Button variant="ghost" size="icon-sm" aria-label="Models" onClick={() => ws.setModelsOpen(true)}>
                <Boxes size={16} />
              </Button>
            </Tooltip>
          )}
          {features.hardware && <MemoryMeter />}
        </div>
      </div>
    </aside>
  );
}

function ProjectHead() {
  const ws = useWorkspacePick("project");
  const project = ws.project!;
  const [editing, setEditing] = useState(false);
  return (
    <div className="flex h-12 items-center gap-1 px-2" data-titlebar>
      <TitleBarInset side="left" />
      <Button variant="ghost" size="icon-sm" title="All projects" aria-label="All projects" onClick={ws.closeProject}>
        <ArrowLeft size={16} />
      </Button>
      {editing ? (
        <InlineName
          value={project.name}
          label="Project name"
          onDone={(name) => {
            setEditing(false);
            if (name && name !== project.name) void ws.renameProject(name);
          }}
        />
      ) : (
        <span
          className="min-w-0 flex-1 cursor-text truncate rounded-control px-1 py-0.5 font-semibold hover:bg-hover"
          title="Rename project"
          onDoubleClick={() => setEditing(true)}
        >
          {project.name}
        </span>
      )}
      <ProjectFormatButton />
      {features.knowledge && <KnowledgeButton />}
      {features.komga && <KomgaButton />}
      {features.automations && <AutomationsButton />}
    </div>
  );
}

/** The linked series: its cover, title and source, or a way to link one. */
function SourceBar() {
  const ws = useWorkspacePick("project", "link");
  const project = ws.project!;
  const link = ws.link;
  const [broken, setBroken] = useState(false);
  if (link === undefined || !features.sources) return null;
  if (link === null) {
    return (
      <div className="mx-1 mb-1 flex items-center gap-2 rounded-card">
        <Button variant="ghost" size="sm" className="w-full justify-start" onClick={() => ws.setSourcesOpen(true)}>
          <Link2 size={14} /> Link a series
        </Button>
      </div>
    );
  }
  const downloaded = link.chapters.filter((c) => c.chapter_id).length;
  const pending = link.chapters.filter((c) => !c.chapter_id && !c.download);
  return (
    <div className="mx-1 mb-1 flex items-center gap-2 rounded-card bg-surface p-1 shadow-raised">
      {broken ? (
        <span className={COVER} />
      ) : (
        <img className={COVER} src={sources.projectCoverUrl(project.id, link.refreshed_at)} alt="" onError={() => setBroken(true)} />
      )}
      <div className="flex min-w-0 flex-1 flex-col">
        <span className="truncate font-medium" title={link.series.title}>
          {link.series.title}
        </span>
        <span className="truncate text-xs tracking-[0.005em] text-fg-3">
          {link.source_name} · <span className="tabular-nums">{downloaded}</span> of <span className="tabular-nums">{link.chapters.length}</span> downloaded
        </span>
      </div>
      <ActionMenu
        trigger={
          <Button variant="ghost" size="icon-xs" aria-label="Series options" title="Series options">
            <MoreHorizontal size={14} />
          </Button>
        }
        actions={[
          { label: "Check for new chapters", onSelect: () => void ws.refreshSource() },
          {
            label: `Download all ${pending.length} remaining`,
            disabled: pending.length === 0,
            onSelect: async () => {
              if (await confirm({ title: `Download ${pending.length} chapters of ${link.series.title}?`, action: "Download" })) void ws.downloadChapters(pending.map((c) => c.id));
            },
          },
          { label: "Change series", onSelect: () => ws.setSourcesOpen(true) },
          ...(link.series.url ? [{ label: "Open on the site", onSelect: () => void window.open(link.series.url!, "_blank", "noreferrer") }] : []),
          {
            label: "Unlink series",
            danger: true,
            onSelect: async () => {
              if (await confirm({ title: `Unlink ${link.series.title}?`, description: "Downloaded chapters stay in the project.", action: "Unlink", danger: true })) void ws.unlinkSource();
            },
          },
        ]}
      />
    </div>
  );
}

/** A chapter that is still on the source: grayed out until downloaded, and not openable. */
type RemoteActions = {
  download: (chapterId: string) => void;
  cancel: (chapterId: string) => void;
  /** Opens the site's check in the browser, then downloads the chapter again. */
  check: (url: string, chapterId: string) => void;
};

const RemoteChapterRow = memo(function RemoteChapterRow({ chapter, showGroup, actions }: { chapter: LinkedChapter; showGroup: boolean; actions: RemoteActions }) {
  const state = chapter.download;
  const number = chapterNumber(chapter);
  const detail = [number && !chapter.name.includes(String(chapter.number)) ? number : null, chapter.scanlator].filter(Boolean).join(" · ");
  const emphasized = state?.state === "downloading" || state?.state === "importing" || state?.state === "stitching" || state?.state === "queued";
  return (
    // Rows off screen skip style and layout: a long series lists a thousand of them.
    <div className="rounded-control [contain-intrinsic-size:auto_30px] [content-visibility:auto]">
      <div className={cn(ROW, "hover:bg-hover", emphasized ? "text-fg-2" : "text-fg-3")} title={detail ? `${chapter.name}\n${detail}` : chapter.name}>
        <span className="w-10 flex-none" aria-hidden />
        <span className="min-w-0 flex-1 truncate px-0.5 font-normal">
          {chapter.name}
          {showGroup && chapter.scanlator && <span className="text-fg-disabled"> · {chapter.scanlator}</span>}
        </span>
        {!state && (
          <Button variant="ghost" size="icon-xs" className="hover:[&_svg]:text-brand" aria-label={`Download ${chapter.name}`} title="Download chapter" onClick={() => actions.download(chapter.id)}>
            <Download size={14} />
          </Button>
        )}
        {state && state.state !== "failed" && (
          <>
            <span
              className="relative h-1 w-10 flex-none overflow-hidden rounded-full bg-surface-fill"
              role="progressbar"
              aria-label={`Downloading ${chapter.name}`}
              aria-valuemin={0}
              aria-valuemax={state.total || 1}
              aria-valuenow={state.done}
            >
              <span
                className="absolute inset-y-0 left-0 rounded-[inherit] bg-brand transition-[width] duration-200 ease-settle"
                style={{ width: state.total ? `${(100 * state.done) / state.total}%` : "0%" }}
              />
            </span>
            <span
              className="px-1 text-xs tabular-nums text-fg-3"
              title={state.state === "stitching" ? "Joining the pages into one strip and cutting it where no text is cut" : undefined}
            >
              {state.state === "queued" ? "Queued" : state.state === "importing" ? "Adding" : state.state === "stitching" ? "Stitching" : `${state.done}/${state.total || "?"}`}
            </span>
            {state.state !== "importing" && state.state !== "stitching" && (
              <Button variant="ghost" size="icon-xs" aria-label={`Cancel ${chapter.name}`} title="Cancel download" onClick={() => actions.cancel(chapter.id)}>
                <X size={14} />
              </Button>
            )}
          </>
        )}
        {state?.state === "failed" && state.challenge && (
          <Button
            variant="ghost"
            size="xs"
            className="gap-0.5 px-1 text-sm text-warning hover:text-warning"
            title={`${new URL(state.challenge).host} wants a quick check. Open the browser to continue.`}
            onClick={() => actions.check(state.challenge!, chapter.id)}
          >
            <ShieldCheck size={14} /> Check
          </Button>
        )}
        {state?.state === "failed" && !state.challenge && (
          <>
            <span className="px-1 text-xs tabular-nums text-danger" title={state.error ?? undefined}>
              Failed
            </span>
            <Button
              variant="ghost"
              size="icon-xs"
              aria-label={`Retry ${chapter.name}`}
              title={state.error ? `Retry. ${state.error}` : "Retry"}
              onClick={() => actions.download(chapter.id)}
            >
              <RotateCw size={14} />
            </Button>
          </>
        )}
      </div>
    </div>
  );
});

function InlineName({ value, label, onDone }: { value: string; label: string; onDone: (value: string | null) => void }) {
  const [text, setText] = useState(value);
  return (
    <input
      className="h-6 w-full rounded-pill border-0 bg-surface px-1 shadow-focus outline-none"
      aria-label={label}
      autoFocus
      value={text}
      onChange={(event) => setText(event.target.value)}
      onFocus={(event) => event.target.select()}
      onBlur={() => onDone(text.trim() || null)}
      onKeyDown={(event) => {
        if (event.key === "Enter") onDone(text.trim() || null);
        if (event.key === "Escape") onDone(null);
        event.stopPropagation();
      }}
      onPointerDown={(event) => event.stopPropagation()}
    />
  );
}

function ChapterItem({
  chapter,
  name,
  pages,
  open,
  dropTarget,
  disabled,
  onToggle,
  onOpen,
  onAddPages,
}: {
  chapter: ChapterLayout;
  name: string;
  pages: Map<string, Page>;
  open: boolean;
  dropTarget: boolean;
  disabled: boolean;
  onToggle: () => void;
  onOpen: () => void;
  onAddPages: () => void;
}) {
  const ws = useWorkspacePick("project", "pageId", "pageSelection", "chapterSelection", "job");
  const [editing, setEditing] = useState(false);
  const [fileOver, setFileOver] = useState(false);
  const sortable = useSortable({ id: CHAPTER + chapter.id, data: { type: "chapter" }, disabled: editing || disabled });
  const style = { transform: CSS.Translate.toString(sortable.transform), transition: sortable.transition };
  const items = useMemo(() => chapter.pageIds.filter((id) => pages.has(id)), [chapter.pageIds, pages]);
  // A stable list: SortableContext re-renders every row whenever it gets a new array.
  const sortableIds = useMemo(() => items.map((id) => PAGE + id), [items]);
  // Rows read the workspace through this when clicked, so they re-render only when their own props change.
  const live = useWorkspaceGetter();
  const selection = selectedPages(ws);
  const running = ws.job?.status === "running" ? ws.job.current : undefined;
  const complete = items.length > 0 && items.every((id) => pageComplete(pages.get(id)!));

  const webtoon = ws.project?.format?.kind === "webtoon";
  const [showSlices, setShowSlices] = useState(false);
  const [restitching, setRestitching] = useState(false);
  const chapterPages = useMemo(() => items.map((id) => pages.get(id)!), [items, pages]);
  const stripWidth = useMemo(() => (chapterPages.length ? Math.round(Math.max(...chapterPages.map((p) => p.width))) : 0), [chapterPages]);
  const stripHeight = useMemo(() => Math.round(chapterPages.reduce((sum, p) => sum + p.height, 0)), [chapterPages]);
  const thumbVersion = useMemo(
    () => chapterPages.slice(0, 4).map((p) => assetVersion(p, "source")).join("-"),
    [chapterPages],
  );
  const activeChapter = !!ws.pageId && items.includes(ws.pageId);
  /** Joins the chapter's pages and cuts them again; work done on the old pages goes with them. */
  const restitch = async () => {
    const worked = items.filter((id) => STAGES.some((stage) => stageDone(pages.get(id)!, stage))).length;
    const loss = worked ? ` Work on ${worked} of its pages (text, cleanup) is discarded.` : "";
    if (!(await confirm({ title: `Restitch ${name}?`, description: `Its ${items.length} pages are joined into one strip and cut again where no text is cut.${loss} You can undo this.`, action: "Restitch", danger: !!worked }))) return;
    setRestitching(true);
    try {
      await ws.restitchChapter(chapter.id);
    } finally {
      setRestitching(false);
    }
  };

  // Ctrl/Cmd adds or removes the chapter, Shift picks a run of chapters, as page rows do.
  const picked = ws.chapterSelection.includes(chapter.id);
  const group = picked ? selectedChapters(ws).map((c) => c.id) : [chapter.id];
  const select = (event: ReactMouseEvent<HTMLDivElement>) => {
    if ((event.target as HTMLElement).closest("button, input")) return;
    const add = event.ctrlKey || event.metaKey;
    const mode = event.shiftKey ? (add ? "add-range" : "range") : add ? "toggle" : "replace";
    ws.selectChapter(chapter.id, mode);
    if (webtoon && mode === "replace" && items.length > 0 && !activeChapter) {
      ws.selectPage(items[0]);
    }
  };

  const openCutEditor = () => {
    if (items.length === 0) return;
    if (!activeChapter) ws.selectPage(items[0]);
    ws.setAdjustingCuts(true);
  };

  const [exporting, setExporting] = useState<string>();
  /** Renders every page with its translation and saves the archive (every selected chapter when this one is picked). */
  const exportAs = async (format: ChapterFormat, image: ImageFormat = "png") => {
    if (!ws.project) return;
    setExporting(format);
    try {
      const { blob, filename } = await exportChapters(ws.project.id, group, format, image);
      saveBlob(blob, filename);
    } catch (error) {
      ws.reportError(describeError(error));
    } finally {
      setExporting(undefined);
    }
  };
  const exportScriptAs = async (format: ScriptFormat) => {
    if (!ws.project) return;
    setExporting(format);
    try {
      const { blob, filename } = await exportScript(ws.project.id, { format, chapterIds: group });
      saveBlob(blob, filename);
    } catch (error) {
      ws.reportError(describeError(error));
    } finally {
      setExporting(undefined);
    }
  };

  const remove = async () => {
    const count = items.length;
    const detail = count ? ` and its ${count} page${count === 1 ? "" : "s"}` : "";
    if (await confirm({ title: `Delete ${name}${detail}?`, description: "You can undo this.", action: "Delete", danger: true })) void ws.deleteChapter(chapter.id);
  };

  return (
    <div
      ref={sortable.setNodeRef}
      style={style}
      className={cn("rounded-control", sortable.isDragging && "opacity-40")}
      onDragOver={(event) => {
        if (!event.dataTransfer.types.includes("Files")) return;
        event.preventDefault();
        setFileOver(true);
      }}
      onDragLeave={() => setFileOver(false)}
      onDrop={(event) => {
        if (!event.dataTransfer.files.length) return;
        event.preventDefault();
        setFileOver(false);
        onOpen();
        void ws.uploadPages(event.dataTransfer, chapter.id);
      }}
    >
      <ChapterRowView
        name={name}
        count={items.length}
        open={open}
        complete={complete}
        dropTarget={dropTarget || fileOver}
        selected={picked}
        onToggle={onToggle}
        rowProps={{
          onPointerDown: pointerStart(sortable.listeners),
          onMouseDown: (event: ReactMouseEvent<HTMLDivElement>) => event.shiftKey && event.preventDefault(),
          onClick: select,
          onDoubleClick: () => setEditing(true),
        }}
        gripProps={{ ...sortable.attributes, ...sortable.listeners, ref: sortable.setActivatorNodeRef }}
        editor={
          editing ? (
            <InlineName
              value={name}
              label="Chapter name"
              onDone={(next) => {
                setEditing(false);
                if (next && next !== name) void ws.renameChapter(chapter.id, next);
              }}
            />
          ) : undefined
        }
        actions={
          <>
            <Button variant="ghost" size="icon-xs" title="Add pages" aria-label={`Add pages to ${name}`} onClick={onAddPages}>
              <ImagePlus size={14} />
            </Button>
            {items.length > 0 && (
              <ActionMenu
                trigger={
                  <Button
                    variant="ghost"
                    size="icon-xs"
                    title={exporting ? "Exporting" : group.length > 1 ? `Export ${group.length} chapters` : "Export chapter"}
                    aria-label={group.length > 1 ? `Export ${group.length} selected chapters` : `Export ${name}`}
                    disabled={!!exporting}
                  >
                    {exporting ? <LoaderCircle size={14} className="animate-spin motion-reduce:animate-none" /> : <FileDown size={14} />}
                  </Button>
                }
                actions={exportActions(
                  webtoon,
                  group.length,
                  (format, image) => void exportAs(format, image),
                  (format) => void exportScriptAs(format),
                  () => openScriptDialog({ tab: "import", chapterId: group.length === 1 ? group[0] : undefined }),
                )}
              />
            )}
            {webtoon && items.length > 0 && (
              <Button
                variant="ghost"
                size="icon-xs"
                title={restitching ? "Restitching" : "Restitch: join the pages and cut them again where no text is cut"}
                aria-label={`Restitch ${name}`}
                disabled={disabled || restitching}
                onClick={() => void restitch()}
              >
                {restitching ? <LoaderCircle size={14} className="animate-spin motion-reduce:animate-none" /> : <Scissors size={14} />}
              </Button>
            )}
            <Button variant="ghost" size="icon-xs" title="Rename" aria-label={`Rename ${name}`} onClick={() => setEditing(true)}>
              <Pencil size={14} />
            </Button>
            <Button variant="ghost" size="icon-xs" title="Delete chapter" aria-label={`Delete ${name}`} disabled={disabled} onClick={remove}>
              <Trash2 size={14} />
            </Button>
          </>
        }
      />
      <div
        className={cn(
          "grid",
          open
            ? "grid-rows-[1fr] opacity-100 [transition:grid-template-rows_200ms_var(--ease-settle),opacity_var(--t-in)]"
            : "grid-rows-[0fr] opacity-0 [transition:grid-template-rows_200ms_var(--ease-settle),opacity_var(--t-out)]",
        )}
        aria-hidden={!open}
      >
        <div className="min-h-0 overflow-hidden">
          {webtoon && items.length > 0 ? (
            <div className="flex flex-col gap-1 pt-1 pb-1.5 pl-4">
              <WebtoonChapterCard
                projectId={ws.project!.id}
                chapterId={chapter.id}
                chapterName={name}
                pages={chapterPages}
                width={stripWidth}
                height={stripHeight}
                thumbVersion={thumbVersion}
                active={activeChapter}
                runningStage={running && items.includes(running.page) ? running.stage : undefined}
                disabled={disabled || restitching}
                onOpen={() => {
                  if (!activeChapter && items[0]) ws.selectPage(items[0]);
                }}
                onAdjustCuts={openCutEditor}
              />
              <button
                type="button"
                className="flex h-6 w-full cursor-pointer items-center gap-1 rounded-control px-1.5 text-left text-xs text-fg-3 transition-colors hover:bg-hover hover:text-fg focus-visible:shadow-focus focus-visible:outline-none"
                aria-expanded={showSlices}
                onClick={() => setShowSlices((v) => !v)}
              >
                <ChevronRight size={12} className={cn("transition-transform duration-150 ease-settle", showSlices && "rotate-90")} />
                <span>
                  Slices ({items.length})
                </span>
              </button>
              {showSlices && (
                <SortableContext items={sortableIds} strategy={verticalListSortingStrategy}>
                  <div className="flex flex-col gap-0.5 pl-1" role="list">
                    {items.map((id, index) => (
                      <PageItem
                        key={id}
                        page={pages.get(id)!}
                        number={index + 1}
                        disabled={disabled}
                        projectId={ws.project!.id}
                        active={ws.pageId === id}
                        selectionCount={selection.includes(id) ? selection.length : 0}
                        activeStage={running?.page === id ? running.stage : undefined}
                        live={live}
                      />
                    ))}
                  </div>
                </SortableContext>
              )}
            </div>
          ) : (
            <SortableContext items={sortableIds} strategy={verticalListSortingStrategy}>
              <div className="flex flex-col gap-0.5 pt-0.5 pb-1 pl-4" role="list">
                {items.map((id, index) => (
                  <PageItem
                    key={id}
                    page={pages.get(id)!}
                    number={index + 1}
                    disabled={disabled}
                    projectId={ws.project!.id}
                    active={ws.pageId === id}
                    selectionCount={selection.includes(id) ? selection.length : 0}
                    activeStage={running?.page === id ? running.stage : undefined}
                    live={live}
                  />
                ))}
                {items.length === 0 && (
                  <div className="px-2 py-1 text-xs text-fg-3">
                    No pages in this chapter. <button className="cursor-pointer p-0 text-brand" onClick={onAddPages}>Add pages</button>
                  </div>
                )}
              </div>
            </SortableContext>
          )}
        </div>
      </div>
    </div>
  );
}

type GripProps = HTMLAttributes<HTMLButtonElement> & { ref?: (element: HTMLElement | null) => void };

function ChapterRowView({
  name,
  count,
  open,
  complete,
  dropTarget,
  selected,
  overlay,
  onToggle,
  rowProps,
  gripProps,
  editor,
  actions,
}: {
  name: string;
  count: number;
  open: boolean;
  complete?: boolean;
  dropTarget?: boolean;
  selected?: boolean;
  overlay?: boolean;
  onToggle?: () => void;
  rowProps?: HTMLAttributes<HTMLDivElement>;
  gripProps?: GripProps;
  editor?: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <div className={cn(ROW, "group", dropTarget || selected ? "bg-selected" : "hover:bg-hover")} data-selected={selected || undefined} {...rowProps}>
      <button className={cn(GRIP, overlay ? "opacity-100" : GRIP_HIDDEN)} aria-label={`Reorder ${name}`} {...gripProps}>
        <GripVertical size={12} />
      </button>
      <button className={DISCLOSURE} aria-expanded={open} aria-label={open ? `Collapse ${name}` : `Expand ${name}`} onClick={onToggle}>
        <ChevronRight size={14} className={cn("transition-transform duration-150 ease-settle", open && "rotate-90")} />
      </button>
      {editor ?? (
        <span className="min-w-0 flex-1 truncate px-0.5 font-medium" title={name}>
          {name}
        </span>
      )}
      {!editor && actions && <span className={cn(ACTIONS, "right-7", selected ? ACTIONS_BG_ACTIVE : ACTIONS_BG)}>{actions}</span>}
      {complete && <CircleCheck size={14} className="text-success" aria-label="All pages translated" />}
      <span className="px-1 text-xs tabular-nums text-fg-3" aria-label={`${count} pages`}>
        {count}
      </span>
    </div>
  );
}


/** The export formats for one chapter or several (several save as one ZIP of them). */
function exportActions(
  webtoon: boolean,
  count: number,
  exportAs: (format: ChapterFormat, image?: ImageFormat) => void,
  exportScriptAs: (format: ScriptFormat) => void,
  onImportScript: () => void,
): MenuAction[] {
  const several = count > 1;
  return [
    { label: several ? `${count} comic books (.cbz) in a .zip` : "Comic book (.cbz)", onSelect: () => exportAs("cbz") },
    { label: several ? `${count} folders of images (.zip)` : "Images (.zip)", onSelect: () => exportAs("zip") },
    ...(["avif", "jxl"] as const).map((image) => ({
      label: several ? `${count} folders of ${IMAGE_FORMATS[image].label} images (.zip)` : `${IMAGE_FORMATS[image].label} images (.zip)`,
      onSelect: () => exportAs("zip", image),
    })),
    ...(webtoon ? [{ label: several ? `${count} long strips (.png) in a .zip` : "Long strip (.png)", onSelect: () => exportAs("strip") }] : []),
    { label: "Photoshop layers (.psd in a .zip)", onSelect: () => exportAs("psd") },
    ...(Object.keys(SCRIPT_FORMATS) as ScriptFormat[]).map((format, index) => ({
      label: `Script · ${SCRIPT_FORMATS[format].shortLabel}`,
      separator: index === 0,
      onSelect: () => exportScriptAs(format),
    })),
    { label: "Import proofread script…", onSelect: onImportScript },
  ];
}

/** Asks, then removes the selected pages in one undo step. */
async function removeSelected(ws: Pick<Workspace, "removePages">, pageIds: string[]) {
  if (!pageIds.length) return;
  if (await confirm({ title: `Remove ${pageIds.length} pages?`, description: "You can undo this.", action: "Remove", danger: true })) await ws.removePages(pageIds);
}

/** "4 pages selected" or "3 chapters selected" with a way out, while a Shift/Ctrl selection is active. */
function SelectionBar() {
  const ws = useWorkspacePick("project", "pageId", "pageSelection", "chapterSelection", "job");
  const chapters = selectedChapters(ws);
  const pages = selectedPages(ws);
  const active = pages.length > 1 || chapters.length > 0;
  const clear = () => (chapters.length ? ws.clearChapterSelection() : ws.pageId && ws.selectPage(ws.pageId));
  const [exporting, setExporting] = useState(false);
  const exportAs = async (format: ChapterFormat, image: ImageFormat = "png") => {
    setExporting(true);
    try {
      const { blob, filename } = await exportChapters(ws.project!.id, chapters.map((c) => c.id), format, image);
      saveBlob(blob, filename);
    } catch (error) {
      ws.reportError(describeError(error));
    } finally {
      setExporting(false);
    }
  };
  const exportScriptAs = async (format: ScriptFormat) => {
    setExporting(true);
    try {
      const { blob, filename } = await exportScript(ws.project!.id, { format, chapterIds: chapters.map((c) => c.id) });
      saveBlob(blob, filename);
    } catch (error) {
      ws.reportError(describeError(error));
    } finally {
      setExporting(false);
    }
  };
  // Esc clears it, unless the key is for a field being typed in.
  useEffect(() => {
    if (!active) return;
    const onKey = (event: globalThis.KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target?.closest("input, textarea, [contenteditable]")) return;
      if (event.key === "Escape") clear();
      // Delete removes a page selection while the sidebar has focus (the canvas keeps Delete for its blocks).
      if ((event.key === "Delete" || event.key === "Backspace") && !chapters.length && pages.length > 1 && target?.closest('[aria-label="Chapters and pages"]')) {
        event.preventDefault();
        void removeSelected(ws, pages);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, ws.pageId, chapters.length, pages.join(",")]);
  if (!active) return null;
  const pageCount = chapters.reduce((sum, c) => sum + c.pageIds.length, 0);
  return (
    <div className="mx-2 mb-1 flex h-7 items-center gap-2 rounded-control bg-brand-weak pr-0.5 pl-2 text-xs text-fg" role="status">
      {chapters.length ? (
        <span className="min-w-0 flex-1 truncate" title={chapters.map((c) => c.name).join("\n")}>
          <span className="font-medium tabular-nums">{chapters.length}</span> chapter{chapters.length === 1 ? "" : "s"} selected
          <span className="text-fg-3">
            {" "}
            · <span className="tabular-nums">{pageCount}</span> page{pageCount === 1 ? "" : "s"}
          </span>
        </span>
      ) : (
        <span className="min-w-0 flex-1 truncate">
          <span className="font-medium tabular-nums">{pages.length}</span> pages selected
        </span>
      )}
      {chapters.length > 0 && pageCount > 0 && (
        <ActionMenu
          trigger={
            <Button variant="ghost" size="icon-xs" title={exporting ? "Exporting" : "Export selected chapters"} aria-label="Export selected chapters" disabled={exporting}>
              {exporting ? <LoaderCircle size={14} className="animate-spin motion-reduce:animate-none" /> : <FileDown size={14} />}
            </Button>
          }
          actions={exportActions(
            ws.project?.format?.kind === "webtoon",
            chapters.length,
            (format, image) => void exportAs(format, image),
            (format) => void exportScriptAs(format),
            () => openScriptDialog({ tab: "import", chapterId: chapters.length === 1 ? chapters[0].id : undefined }),
          )}
        />
      )}
      {!chapters.length && pages.length > 1 && (
        <Button
          variant="ghost"
          size="icon-xs"
          title={`Remove ${pages.length} pages (Delete)`}
          aria-label={`Remove ${pages.length} selected pages`}
          disabled={ws.job?.status === "running"}
          onClick={() => void removeSelected(ws, pages)}
        >
          <Trash2 size={14} />
        </Button>
      )}
      <Button variant="ghost" size="icon-xs" title="Clear selection (Esc)" aria-label={chapters.length ? "Clear chapter selection" : "Clear page selection"} onClick={clear}>
        <X size={14} />
      </Button>
    </div>
  );
}

/**
 * A page row. Memoized: it gets what it shows as props and reads the rest of the workspace
 * through `live` when acted on, so selecting a page re-renders two rows instead of all of them.
 */
const PageItem = memo(function PageItem({
  page,
  number,
  disabled,
  projectId,
  active,
  selectionCount,
  activeStage,
  live,
}: {
  page: Page;
  number: number;
  disabled: boolean;
  projectId: string;
  active: boolean;
  /** The size of the multi-selection this page is in, or 0. */
  selectionCount: number;
  activeStage?: string;
  live: () => Workspace;
}) {
  const sortable = useSortable({ id: PAGE + page.id, data: { type: "page" }, disabled });
  const style = { transform: CSS.Translate.toString(sortable.transform), transition: sortable.transition };
  // Shift selects a run of pages, Ctrl (Cmd on a Mac) adds or removes one, both add a run.
  const select = (event?: { shiftKey: boolean; ctrlKey: boolean; metaKey: boolean }) => {
    const add = !!event && (event.ctrlKey || event.metaKey);
    live().selectPage(page.id, event?.shiftKey ? (add ? "add-range" : "range") : add ? "toggle" : "replace");
  };
  const inSelection = selectionCount > 0;
  const [exporting, setExporting] = useState(false);
  const exportPng = async (psd = false, image: ImageFormat = "png") => {
    setExporting(true);
    try {
      await (psd ? exportPagePsd(projectId, page) : exportPage(projectId, page, image));
    } catch (error) {
      live().reportError(describeError(error));
    } finally {
      setExporting(false);
    }
  };
  const remove = async () => {
    const ws = live();
    if (inSelection) return void removeSelected(ws, selectedPages(ws));
    if (await confirm({ title: `Remove ${page.name}?`, description: "You can undo this.", action: "Remove", danger: true })) void ws.removePage(page.id);
  };
  return (
    <div ref={sortable.setNodeRef} style={style} role="listitem" data-page-id={page.id}>
      <ContextActions
        actions={[
          {
            label: inSelection ? `Swap ${selectionCount} source images` : "Swap source image",
            disabled,
            onSelect: () => {
              const ws = live();
              const pages = inSelection ? selectedPages(ws).map((id) => ws.project!.pages.find((p) => p.id === id)!) : [page];
              swapSources(pages, ws.swapPageSources, ws.reportError);
            },
          },
          ...(Object.keys(IMAGE_FORMATS) as ImageFormat[]).map((image) => ({
            label: `Export as ${IMAGE_FORMATS[image].label}`,
            disabled: exporting,
            onSelect: () => void exportPng(false, image),
          })),
          { label: "Export as PSD (layers)", disabled: exporting, onSelect: () => void exportPng(true) },
          { label: inSelection ? `Remove ${selectionCount} pages` : "Remove page", danger: true, disabled, onSelect: () => void remove() },
        ]}
      >
        <PageRowView
          page={page}
          number={number}
          projectId={projectId}
          active={active}
          selected={inSelection}
          dragging={sortable.isDragging}
          activeStage={activeStage}
          rowProps={{
            onPointerDown: pointerStart(sortable.listeners),
            // Shift-click would otherwise select the text between the rows.
            onMouseDown: (event: ReactMouseEvent<HTMLDivElement>) => event.shiftKey && event.preventDefault(),
            onClick: (event: ReactMouseEvent<HTMLDivElement>) => select(event),
            onKeyDown: (event: KeyboardEvent<HTMLDivElement>) => {
              if (event.target === event.currentTarget && (event.key === "Enter" || event.key === " ")) {
                event.preventDefault();
                select();
              }
            },
            tabIndex: 0,
            role: "button",
            "aria-current": active ? "page" : undefined,
          }}
          gripProps={{ ...sortable.attributes, ...sortable.listeners, ref: sortable.setActivatorNodeRef }}
          actions={
            <>
              <Button
                variant="ghost"
                size="icon-xs"
                title={exporting ? "Exporting" : "Export page as PNG"}
                aria-label={`Export ${page.name}`}
                disabled={exporting}
                onClick={(event) => {
                  event.stopPropagation();
                  void exportPng();
                }}
              >
                {exporting ? <LoaderCircle size={14} className="animate-spin motion-reduce:animate-none" /> : <FileDown size={14} />}
              </Button>
              <Button
                variant="ghost"
                size="icon-xs"
                title="Remove page"
                aria-label={`Remove ${page.name}`}
                disabled={disabled}
                onClick={(event) => {
                  event.stopPropagation();
                  void remove();
                }}
              >
                <X size={14} />
              </Button>
            </>
          }
        />
      </ContextActions>
    </div>
  );
});

function PageRowView({
  page,
  number,
  projectId,
  active,
  selected,
  dragging,
  overlay,
  activeStage,
  rowProps,
  gripProps,
  actions,
}: {
  page: Page;
  number: number;
  projectId: string;
  active?: boolean;
  /** In a sidebar multi-selection (the current page is `active` as well). */
  selected?: boolean;
  dragging?: boolean;
  overlay?: boolean;
  activeStage?: string;
  rowProps?: HTMLAttributes<HTMLDivElement>;
  gripProps?: GripProps;
  actions?: ReactNode;
}) {
  // A lazy <img> by URL: only on-screen rows load, after the canvas image, and the browser caches them.
  const thumb = assetHref(projectId, page.id, "thumbnail", assetVersion(page, "thumbnail"));

  return (
    <div
      className={cn(ROW, "group cursor-pointer pl-0", active ? "bg-selected" : selected ? "bg-[color-mix(in_oklab,var(--selected)_55%,transparent)] hover:bg-selected" : "hover:bg-hover", dragging && "opacity-40")}
      data-selected={selected || undefined}
      {...rowProps}
    >
      <button className={cn(GRIP, overlay ? "opacity-100" : GRIP_HIDDEN)} aria-label={`Reorder ${page.name}`} onClick={(event) => event.stopPropagation()} {...gripProps}>
        <GripVertical size={12} />
      </button>
      <img className={THUMB} src={thumb} alt="" loading="lazy" decoding="async" draggable={false} />
      <span className="flex min-w-0 flex-1 flex-col py-0.5">
        <span className="truncate" title={page.name}>
          {page.name}
        </span>
        {number > 0 && <span className="text-xs tabular-nums text-fg-3">Page {number}</span>}
      </span>
      {actions && <span className={cn(ACTIONS, "right-11", active ? ACTIONS_BG_ACTIVE : ACTIONS_BG)}>{actions}</span>}
      <span className="inline-flex gap-[3px] px-1" title={STAGES.map((s) => `${s}: ${stageDone(page, s) ? "done" : "pending"}`).join("\n")}>
        {STAGES.map((stage) => (
          <i
            key={stage}
            className={cn(
              "h-1.5 w-1.5 rounded-full",
              activeStage === stage ? "animate-[soft-pulse_1s_ease-in-out_infinite_alternate] bg-brand" : stageDone(page, stage) ? "bg-success" : "bg-line-strong",
            )}
          />
        ))}
      </span>
    </div>
  );
}

/** Stitched chapter preview card shown by default inside webtoon chapters in the sidebar. */
function WebtoonChapterCard({
  projectId,
  chapterId,
  chapterName,
  pages,
  width,
  height,
  thumbVersion,
  active,
  runningStage,
  disabled,
  onOpen,
  onAdjustCuts,
}: {
  projectId: string;
  chapterId: string;
  chapterName: string;
  pages: Page[];
  width: number;
  height: number;
  thumbVersion: string;
  active: boolean;
  runningStage?: string;
  disabled: boolean;
  onOpen: () => void;
  onAdjustCuts: () => void;
}) {
  const thumb = chapterThumbnailHref(projectId, chapterId, thumbVersion);
  const translated = pages.filter(pageComplete).length;
  const stageCounts = STAGES.map((stage) => ({
    stage,
    done: pages.filter((p) => stageDone(p, stage)).length,
  }));

  return (
    <div
      role="button"
      tabIndex={0}
      aria-current={active ? "true" : undefined}
      aria-label={`Open stitched strip for ${chapterName}`}
      className={cn(
        "flex cursor-pointer items-stretch gap-2.5 rounded-control p-1.5 text-left transition-colors duration-[20ms] ease-in outline-none select-none focus-visible:shadow-focus",
        active ? "bg-selected shadow-[inset_0_0_0_1px_var(--border-soft)]" : "bg-surface/60 hover:bg-hover",
      )}
      onClick={onOpen}
      onKeyDown={(event) => {
        if (event.target === event.currentTarget && (event.key === "Enter" || event.key === " ")) {
          event.preventDefault();
          onOpen();
        }
      }}
    >
      <img
        className="h-20 w-10 flex-none rounded-pill bg-surface-fill object-cover object-top shadow-[0_0_0_1px_var(--border-soft)]"
        src={thumb}
        alt=""
        loading="lazy"
        decoding="async"
        draggable={false}
      />
      <div className="flex min-w-0 flex-1 flex-col justify-between py-0.5">
        <div className="flex flex-col gap-0.5">
          <span className="inline-flex items-center gap-1 text-xs font-medium text-fg">
            <GalleryVertical size={12} className="flex-none text-brand" />
            <span className="truncate">Stitched strip</span>
          </span>
          <span className="truncate text-[11px] tabular-nums text-fg-3">
            {width} × {height} px · {pages.length} {pages.length === 1 ? "slice" : "slices"}
          </span>
        </div>
        <div className="flex items-center justify-between gap-1.5">
          <span
            className="inline-flex items-center gap-1"
            title={stageCounts.map(({ stage, done }) => `${stage}: ${done}/${pages.length}`).join("\n")}
          >
            {stageCounts.map(({ stage, done }) => (
              <i
                key={stage}
                className={cn(
                  "h-1.5 w-1.5 rounded-full",
                  runningStage === stage
                    ? "animate-[soft-pulse_1s_ease-in-out_infinite_alternate] bg-brand"
                    : done === pages.length
                      ? "bg-success"
                      : done > 0
                        ? "bg-brand/60"
                        : "bg-line-strong",
                )}
              />
            ))}
            <span className="ml-0.5 text-[11px] tabular-nums text-fg-3">
              {translated === pages.length ? "Done" : `${translated}/${pages.length}`}
            </span>
          </span>
          <button
            type="button"
            disabled={disabled}
            className="inline-flex h-5 cursor-pointer items-center gap-1 rounded-pill bg-surface px-1.5 text-[11px] font-medium text-fg-2 shadow-[0_0_0_1px_var(--border-soft)] transition-colors hover:bg-hover hover:text-fg disabled:opacity-40"
            title="Adjust stitch cut lines visually on the canvas"
            onClick={(event) => {
              event.stopPropagation();
              onAdjustCuts();
            }}
          >
            <Scissors size={11} /> Cuts
          </button>
        </div>
      </div>
    </div>
  );
}
