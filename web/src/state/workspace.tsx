// Workspace state: one React context owning projects, selection, jobs, and config.

import type { MessageInitShape } from "@bufbuild/protobuf";
import { createContext, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactNode } from "react";

import { assetUrl, assetVersion, client, describeError, forgetAssets, removePages as removePagesRequest, restitchChapterRequest, uploadPageSources } from "../api/client";
import { collect, importFiles, needsImport, type Incoming, type PageSource } from "../api/imports";
import { challengeOf, type CatalogRuntime, type Challenge } from "../api/catalog";
import { sources, type LinkView } from "../api/sources";
import type { RichStyle } from "../richText";
import { applyPalette, loadPalette, type Palette } from "../theme";
import { initialRoute, useHistorySync, type Route } from "./history";
import { features } from "../edition";
import type {
  Capabilities,
  Chapter,
  Config,
  Page,
  ProgressEvent,
  Project,
  ProjectFormatSchema,
  ProjectSummary,
  RasterLayer,
  TextBlock,
  TranslationModel,
  Typography,
} from "../gen/urakatsu/v1/urakatsu_pb";

/** A project's format (manga or webtoon) and webtoon stitch settings, as sent to the server. */
export type ProjectFormatInit = MessageInitShape<typeof ProjectFormatSchema>;
export type Theme = "light" | "dark" | "system";
export type ViewMode = "source" | "cleanup" | "render";
// Canvas tools, in tool-belt order, plus generative fill (Urakatsu's own).
export const TOOLS = ["select", "text", "draw", "eraser", "clone", "color_picker", "remove", "decensor", "fill", "pan", "rotate"] as const;
export type Tool = (typeof TOOLS)[number];
// Keyboard shortcuts (src/shortcuts.ts has the format: "v", "arrowleft", "mod+shift+z").
export const NUDGES = ["nudge_left", "nudge_right", "nudge_up", "nudge_down"] as const;
export const BRUSH_SIZES = ["brush_smaller", "brush_larger"] as const;
// Photoshop's type keys: the size a step up or down, the alignment, and Alt with an arrow for leading and tracking.
export const TYPE_KEYS = ["bigger_type", "smaller_type", "align_start", "align_center", "align_end", "tighter_leading", "looser_leading", "tighter_tracking", "looser_tracking"] as const;
export type ShortcutAction = Tool | "fit" | "undo" | "redo" | "free_transform" | (typeof NUDGES)[number] | (typeof BRUSH_SIZES)[number] | (typeof TYPE_KEYS)[number];
export const DEFAULT_SHORTCUTS: Record<ShortcutAction, string> = {
  select: "v",
  text: "t",
  draw: "b",
  eraser: "e",
  clone: "s",
  color_picker: "i",
  remove: "j",
  decensor: "u",
  fill: "g",
  pan: "h",
  rotate: "r",
  fit: "0",
  undo: "mod+z",
  redo: "mod+shift+z",
  // Photoshop's Free Transform: corner handles that move freely on the selected text (perspective).
  free_transform: "mod+t",
  nudge_left: "arrowleft",
  nudge_right: "arrowright",
  nudge_up: "arrowup",
  nudge_down: "arrowdown",
  // Photoshop's keys.
  brush_smaller: "[",
  brush_larger: "]",
  bigger_type: "mod+shift+>",
  smaller_type: "mod+shift+<",
  align_start: "mod+shift+l",
  align_center: "mod+shift+c",
  align_end: "mod+shift+r",
  tighter_leading: "alt+arrowup",
  looser_leading: "alt+arrowdown",
  tighter_tracking: "alt+arrowleft",
  looser_tracking: "alt+arrowright",
};
export const MIN_BRUSH = 1;
export interface Brush {
  color: string;
  diameter: number;
  /** A drawing tablet's pen pressure scales the size, and the opacity (Photoshop's pen pressure dynamics). */
  pressureSize: boolean;
  pressureOpacity: boolean;
  /** 0..1: how much of the brush's radius is solid before it fades out (clone stamp); unset is 1. */
  hardness?: number;
  /** 0..1, the clone stamp's opacity; unset is 1. */
  opacity?: number;
  /** Clone stamp: the source moves with each stroke (Photoshop's Aligned), else every stroke starts at the source. */
  cloneAligned?: boolean;
  /** Clone stamp: sample the page as shown (art, cleanup, paint and text) rather than the target layer alone. */
  cloneAll?: boolean;
}
/** How the generative fill tool selects: a dragged rectangle or a freehand lasso. */
export type FillShape = "rect" | "lasso";
export type RunScope = "page" | "chapter" | "project";
/** How a sidebar click changes the page selection: a plain click, Ctrl/Cmd, Shift, or Ctrl+Shift. */
export type SelectMode = "replace" | "toggle" | "range" | "add-range";
// The four pipeline stages; rendering happens on demand from the scene.
export const STAGES = ["detection", "ocr", "translation", "inpainting"] as const;
export type StageName = (typeof STAGES)[number];
/** Optional stages run on their own, outside the stage picker. */
export type RunStage = StageName | "censor_detection" | "decensor" | "colorization" | "lettering";

export interface JobState {
  id: string;
  status: "running" | "completed" | "stopped" | "failed";
  events: ProgressEvent[];
  completed: number;
  total: number;
  current?: { page: string; stage: string; model: string; kind: string };
  message?: string;
  /** Live diffusion previews, the newest per crop, until their page's stage finishes. */
  previews?: StepPreview[];
  /** The latest run was a Redo; Continue finishes it the same way. */
  force?: boolean;
  /** The run was of a painted mask, which is not kept, so it cannot be continued. */
  masked?: boolean;
}

export interface StepPreview {
  page: string;
  /** Object URL of the JPEG frame; revoked when it is replaced or cleared. */
  url: string;
  box: { x: number; y: number; width: number; height: number };
  step: number;
  steps: number;
}

/** Keeps the newest preview per crop of `event` in `job.previews`. */
function addPreview(job: JobState, event: ProgressEvent) {
  const box = event.previewBox;
  if (!box || event.preview.length === 0) return;
  const same = (p: StepPreview) => p.page === event.pageId && p.box.x === box.x && p.box.y === box.y && p.box.width === box.width && p.box.height === box.height;
  const kept = (job.previews ?? []).filter((p) => {
    if (same(p)) URL.revokeObjectURL(p.url);
    return !same(p);
  });
  const url = URL.createObjectURL(new Blob([event.preview as BlobPart], { type: "image/jpeg" }));
  job.previews = [...kept, { page: event.pageId, url, box: { x: box.x, y: box.y, width: box.width, height: box.height }, step: event.step, steps: event.steps }];
}

/** Drops the previews of `page` (all of them without one). */
function clearPreviews(job: JobState, page?: string) {
  if (!job.previews) return;
  for (const p of job.previews) if (!page || p.page === page) URL.revokeObjectURL(p.url);
  job.previews = page ? job.previews.filter((p) => p.page !== page) : undefined;
}

export interface RunOptions {
  kind: "full" | "through" | "only" | "stages";
  stage?: RunStage;
  stages?: StageName[];
  /** "selection" runs the sidebar's page multi-selection, "chapters" its selected chapters (the Run button, when one is active). */
  scope: RunScope | "selection" | "chapters";
  /** Remove or Decensor strokes: a page-sized PNG, white where the model should repaint. */
  mask?: Uint8Array;
  /** Generative fill of `mask` by the fill model; empty removes what is selected. */
  fillPrompt?: string;
  /** These pages instead of the scope's (Redo from the Activity tab). */
  pageIds?: string[];
  /** Redo: stages run on pages that already have their results; what the user edited is kept. */
  force?: boolean;
  /** Continue: `pageIds` are what the run in the Activity tab left undone. */
  resume?: boolean;
}

export interface BlockPatch {
  sourceText?: string;
  translation?: string;
  /** Rich text over `translation`, sent with it; a translation without styles is plain. */
  translationStyles?: RichStyle[];
  typography?: Typography;
  /** The typography properties the user changed (proto names); only these merge into the layer's style. */
  typographyFields?: string[];
  frame?: { x: number; y: number }[];
  visible?: boolean;
  /** Warp text: a shape and a bend of -1..1; null (or a zero bend) straightens the text. */
  warp?: { style: string; bend: number } | null;
  /** Free transform: where the box's corners go (TL, TR, BR, BL) as fractions of its size; [] for none. */
  distort?: { x: number; y: number }[];
}

export interface State {
  ready: boolean;
  capabilities?: Capabilities;
  config?: Config;
  translationModels: TranslationModel[];
  projects: ProjectSummary[];
  project?: Project;
  pageId?: string;
  pageSelection: string[];
  pageAnchor?: string;
  /** Chapters picked in the sidebar with Ctrl/Shift; while any are, Run and Export use them. */
  chapterSelection: string[];
  chapterAnchor?: string;
  blockId?: string;
  rasterId?: string;
  view: ViewMode;
  tool: Tool;
  brush: Brush;
  fillShape: FillShape;
  shortcuts: Record<ShortcutAction, string>;
  settingsOpen: boolean;
  settingsTab?: string;
  settingsFromModels?: boolean;
  settingsFromSources?: boolean;
  modelsOpen: boolean;
  modelsSearch?: { runtime: CatalogRuntime; query: string };
  sourcesOpen: boolean;
  link?: LinkView | null;
  browser?: Challenge & { resume?: () => void };
  runScope: RunScope;
  runStages: StageName[];
  theme: Theme;
  palette: Palette;
  showBlocks: boolean;
  showRegions: boolean;
  /** Free transform of the selected text block: its corners drag freely (perspective) until Enter or Esc. */
  freeTransform: boolean;
  /** Webtoon canvas: interactive cut-line adjustment overlay is open for the current chapter. */
  adjustingCuts: boolean;
  job?: JobState;
  importing?: number;
  error?: string;
}

/** A chapter's place in the project: its id and its pages in order. */
export interface ChapterLayout {
  id: string;
  pageIds: string[];
}

export interface Actions {
  refresh(): Promise<void>;
  refreshModels(): Promise<void>;
  reloadProject(projectId: string): Promise<void>;
  openProject(id: string, pageId?: string): Promise<void>;
  closeProject(): void;
  createProject(name: string): Promise<void>;
  renameProject(name: string): Promise<void>;
  deleteProject(id: string): Promise<void>;
  undo(): Promise<void>;
  redo(): Promise<void>;
  uploadPages(source: PageSource, chapterId?: string): Promise<void>;
  removePage(pageId: string): Promise<void>;
  /** Several pages removed in one undo step (the sidebar selection). */
  removePages(pageIds: string[]): Promise<void>;
  /** Sets the page selection to `pageIds` (a rectangle drag in the sidebar); "add" keeps the pages already picked. */
  selectPages(pageIds: string[], mode?: "replace" | "add"): void;
  swapPageSources(swaps: [pageId: string, file: File][]): Promise<void>;
  createChapter(name?: string): Promise<void>;
  renameChapter(chapterId: string, name: string): Promise<void>;
  deleteChapter(chapterId: string): Promise<void>;
  restitchChapter(chapterId: string, cuts?: number[], stripHeight?: number): Promise<void>;
  restitchChapters(chapterIds: string[]): Promise<void>;
  setAdjustingCuts(on: boolean): void;
  setProjectFormat(format: ProjectFormatInit): Promise<void>;
  arrange(layout: ChapterLayout[]): Promise<void>;
  selectPage(pageId: string, mode?: SelectMode): void;
  /** Ctrl/Shift picks chapters as pages are picked; "replace" (a plain click) clears the pick. */
  selectChapter(chapterId: string, mode?: SelectMode): void;
  clearChapterSelection(): void;
  selectBlock(blockId?: string): void;
  setFreeTransform(on: boolean): void;
  selectRaster(rasterId?: string): void;
  setView(view: ViewMode): void;
  setTool(tool: Tool): void;
  setBrush(brush: Brush): void;
  setFillShape(shape: FillShape): void;
  setShortcut(action: ShortcutAction, key: string): void;
  setSettingsOpen(open: boolean, tab?: string): void;
  setModelsOpen(open: boolean, search?: { runtime: CatalogRuntime; query: string }): void;
  setSourcesOpen(open: boolean): void;
  openBrowser(challenge: Challenge, resume?: () => void): void;
  closeBrowser(resumed: boolean): void;
  linkSeries(system: string, source: string, series: string): Promise<void>;
  unlinkSource(): Promise<void>;
  refreshSource(): Promise<void>;
  downloadChapters(chapterIds: string[]): Promise<void>;
  cancelDownload(chapterId: string): Promise<void>;
  setRunScope(scope: RunScope): void;
  setRunStages(stages: StageName[]): void;
  setLayerVisibility(layerIds: string[], visible?: boolean, opacity?: number): Promise<void>;
  moveLayer(layerId: string, delta: number): Promise<void>;
  setRasterLayer(kind: "paint" | "cleanup", layerId: string | undefined, png: Uint8Array, at?: { x: number; y: number }): Promise<Page | undefined>;
  deleteLayer(layerId: string): Promise<void>;
  addRasterLayer(): Promise<void>;
  /** Places a picture over the page (Photoshop's Place) and selects it. */
  placeImage(file: File): Promise<void>;
  /** Moves, scales or turns a placed image: its corners, from the top left clockwise. */
  setLayerFrame(layerId: string, frame: { x: number; y: number }[]): Promise<void>;
  setTheme(theme: Theme): void;
  setPalette(palette: Palette): void;
  toggleOverlay(kind: "blocks" | "regions"): void;
  /** True once the run, or a masked job it put first in the running job, has succeeded. */
  run(options: RunOptions): Promise<boolean>;
  stop(): Promise<void>;
  /** Next: `stages` run on `pageId` as soon as the running job's stage finishes (`force`: Redo);
   * a run of its own when no job is running. */
  runNext(pageId: string, stages: StageName[], force: boolean): Promise<void>;
  updateBlock(layerId: string, patch: BlockPatch): Promise<void>;
  /** Adds a text block and selects it; its layer id. */
  createBlock(bounds: { x: number; y: number; width: number; height: number }): Promise<string | undefined>;
  deleteBlock(layerId: string): Promise<void>;
  /** The editor's manual "Fit to bubble": the text framed in its speech bubble's inner contour. */
  fitBlockToBubble(layerId: string, margin?: number): Promise<void>;
  saveConfig(config: Config): Promise<void>;
  dismissError(): void;
  reportError(message: string): void;
}

const Ctx = createContext<(State & Actions) | null>(null);

/**
 * The workspace as an external store, beside the context. `useWorkspace()` re-renders its
 * component on every change; `useWorkspacePick()` only when a field it picked changes, so a
 * panel that does not show the selected block, say, skips re-rendering when it changes.
 */
interface Store {
  value: State & Actions;
  /** Every action, each calling the latest one: stable for the life of the provider. */
  actions: Actions;
  subscribe(listener: () => void): () => void;
  emit(): void;
}

function createStore(): Store {
  const listeners = new Set<() => void>();
  const calls = new Map<PropertyKey, (...args: unknown[]) => unknown>();
  const store: Store = {
    value: null as unknown as State & Actions,
    actions: new Proxy({} as Actions, {
      get(_, key) {
        // Only actions: a state field that was not picked reads as undefined, not as a function.
        if (typeof store.value?.[key as keyof Actions] !== "function") return undefined;
        let call = calls.get(key);
        if (!call) {
          call = (...args: unknown[]) => (store.value[key as keyof Actions] as (...a: unknown[]) => unknown)(...args);
          calls.set(key, call);
        }
        return call;
      },
    }),
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    emit() {
      for (const listener of listeners) listener();
    },
  };
  return store;
}

const StoreCtx = createContext<Store | null>(null);
const THEME_KEY = "urakatsu.theme";
const SHORTCUTS_KEY = "urakatsu.shortcuts";
const BRUSH_KEY = "urakatsu.brush";
const FILL_KEY = "urakatsu.fill";
const RUN_KEY = "urakatsu.run";

type StoredRun = { scope: RunScope; webtoonScope?: RunScope; stages: StageName[] };

function loadRun(): StoredRun {
  return loadJson<StoredRun>(RUN_KEY, { scope: "page", stages: [...STAGES] });
}

function defaultRunScope(webtoon: boolean): RunScope {
  const stored = loadRun();
  return webtoon ? (stored.webtoonScope ?? "chapter") : stored.scope;
}

function loadJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? { ...fallback, ...JSON.parse(raw) } : fallback;
  } catch {
    return fallback;
  }
}

function saveJson(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* storage unavailable */
  }
}

function loadTheme(): Theme {
  try {
    const stored = localStorage.getItem(THEME_KEY);
    if (stored === "light" || stored === "dark" || stored === "system") return stored;
    if (stored === "dark-blue") return "dark";
    if (stored === "light-blue" || stored === "yellow") return "light";
  } catch {
    /* storage unavailable */
  }
  return "system";
}

function applyTheme(theme: Theme): void {
  const dark = theme === "dark" || (theme === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.classList.toggle("dark", dark);
  document.documentElement.style.colorScheme = dark ? "dark" : "light";
}

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<State>({
    ready: false,
    projects: [],
    translationModels: [],
    view: "source",
    tool: "select",
    brush: loadJson<Brush>(BRUSH_KEY, { color: "#000000", diameter: 24, pressureSize: true, pressureOpacity: true }),
    fillShape: loadJson<{ shape: FillShape }>(FILL_KEY, { shape: "rect" }).shape,
    shortcuts: loadJson(SHORTCUTS_KEY, DEFAULT_SHORTCUTS),
    settingsOpen: initialRoute.view === "settings",
    settingsTab: initialRoute.tab,
    modelsOpen: initialRoute.view === "models",
    sourcesOpen: initialRoute.view === "sources",
    pageSelection: [],
    chapterSelection: [],
    runScope: loadRun().scope,
    runStages: loadRun().stages,
    theme: loadTheme(),
    palette: loadPalette(),
    showBlocks: true,
    showRegions: true,
    freeTransform: false,
    adjustingCuts: false,
  });
  const jobRef = useRef<JobState | undefined>(undefined);
  /** Called after each event of the running job, and when it ends (masked jobs waiting on it). */
  const jobListeners = useRef(new Set<() => void>());
  const notifyJob = () => jobListeners.current.forEach((listener) => listener());
  const linkRef = useRef<LinkView | null | undefined>(undefined);
  linkRef.current = state.link;

  useEffect(() => {
    applyTheme(state.theme);
    try {
      localStorage.setItem(THEME_KEY, state.theme);
    } catch {
      /* ignore */
    }
    if (state.theme !== "system") return;
    const query = window.matchMedia("(prefers-color-scheme: dark)");
    const follow = () => applyTheme("system");
    query.addEventListener("change", follow);
    return () => query.removeEventListener("change", follow);
  }, [state.theme]);

  useEffect(() => applyPalette(state.palette), [state.palette]);

  const fail = useCallback((error: unknown) => setState((s) => ({ ...s, error: describeError(error) })), []);

  const replacePage = useCallback((page: Page) => {
    setState((s) => {
      if (!s.project) return s;
      const pages = s.project.pages.map((p) => (p.id === page.id ? page : p));
      return withLiveSelection({ ...s, project: { ...s.project, pages } as Project });
    });
  }, []);

  const reloadProject = useCallback(async (projectId: string) => {
    const project = await client.getProject({ projectId });
    setState((s) => withLiveSelection({ ...s, project }));
  }, []);

  const refreshModels = useCallback(async () => {
    try {
      const list = await client.listTranslationModels({});
      setState((s) => ({ ...s, translationModels: list.models }));
    } catch (error) {
      fail(error);
    }
  }, [fail]);

  const refresh = useCallback(async () => {
    try {
      const [capabilities, config, list] = await Promise.all([client.getCapabilities({}), client.getConfig({}), client.listProjects({})]);
      setState((s) => ({ ...s, ready: true, capabilities, config, projects: list.projects }));
      void refreshModels();
    } catch (error) {
      setState((s) => ({ ...s, ready: true }));
      fail(error);
    }
  }, [fail, refreshModels]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const openProject = useCallback(
    async (id: string, pageId?: string) => {
      try {
        const project = await client.getProject({ projectId: id });
        const page = project.pages.some((p) => p.id === pageId) ? pageId : project.pages[0]?.id;
        const first = project.pages.find((p) => p.id === page);
        if (first) void assetUrl(id, first.id, "source", assetVersion(first, "source")).catch(() => undefined);
        const webtoon = project.format?.kind === "webtoon";
        setState((s) => ({
          ...s,
          project,
          link: undefined,
          pageId: page,
          blockId: undefined,
          job: undefined,
          view: "source",
          adjustingCuts: false,
          runScope: defaultRunScope(webtoon),
        }));
        const link = features.sources ? await sources.link(id) : null;
        setState((s) => (s.project?.id === id ? { ...s, link } : s));
      } catch (error) {
        fail(error);
      }
    },
    [fail],
  );

  const closeProject = useCallback(() => {
    setState((s) => ({ ...s, project: undefined, link: undefined, pageId: undefined, blockId: undefined, job: undefined, adjustingCuts: false }));
    void refresh();
  }, [refresh]);

  // Browser history: Back, Forward and reloads restore the view their URL names (history.ts).
  const openProjectId = useRef<string | undefined>(undefined);
  openProjectId.current = state.project?.id;
  const applyRoute = useCallback(
    async (route: Route) => {
      setState((s) => ({
        ...s,
        settingsOpen: route.view === "settings",
        settingsTab: route.view === "settings" ? route.tab : s.settingsTab,
        settingsFromModels: false,
        settingsFromSources: false,
        modelsOpen: route.view === "models",
        sourcesOpen: route.view === "sources",
      }));
      if (route.view === "home") {
        if (openProjectId.current) closeProject();
        return;
      }
      if (route.view === "project" && route.projectId) {
        if (openProjectId.current !== route.projectId) await openProject(route.projectId, route.pageId);
        const pageId = route.pageId;
        if (pageId) {
          setState((s) => (s.project?.pages.some((p) => p.id === pageId) ? { ...s, pageId, blockId: undefined, rasterId: undefined } : s));
        }
      }
    },
    [openProject, closeProject],
  );
  useHistorySync(state, applyRoute);

  const createProject = useCallback(
    async (name: string) => {
      try {
        const project = await client.createProject({ name });
        const list = await client.listProjects({});
        setState((s) => ({ ...s, project, link: null, projects: list.projects, pageId: undefined, blockId: undefined, job: undefined }));
      } catch (error) {
        fail(error);
      }
    },
    [fail],
  );

  const renameProject = useCallback(
    async (name: string) => {
      if (!state.project) return;
      try {
        const project = await client.renameProject({ projectId: state.project.id, name });
        const list = await client.listProjects({});
        setState((s) => ({ ...s, project, projects: list.projects }));
      } catch (error) {
        fail(error);
      }
    },
    [state.project, fail],
  );

  const deleteProject = useCallback(
    async (id: string) => {
      try {
        await client.deleteProject({ projectId: id });
        forgetAssets(id);
        setState((s) => ({
          ...s,
          project: s.project?.id === id ? undefined : s.project,
          pageId: s.project?.id === id ? undefined : s.pageId,
          projects: s.projects.filter((p) => p.id !== id),
        }));
      } catch (error) {
        fail(error);
      }
    },
    [fail],
  );

  const history = useCallback(
    async (direction: "undo" | "redo") => {
      const project = state.project;
      if (!project || jobRef.current?.status === "running") return;
      try {
        const next = direction === "undo" ? await client.undo({ projectId: project.id }) : await client.redo({ projectId: project.id });
        setState((s) => ({
          ...s,
          project: next,
          pageId: next.pages.some((p) => p.id === s.pageId) ? s.pageId : next.pages[0]?.id,
          blockId: undefined,
        }));
      } catch (error) {
        fail(error);
      }
    },
    [state.project, fail],
  );

  const uploadPages = useCallback(
    async (source: PageSource, chapterId?: string) => {
      const picked = collect(source);
      const project = state.project;
      if (!project) return;
      let items: Incoming[];
      try {
        items = await picked;
      } catch (error) {
        fail(error);
        return;
      }
      const webtoon = project.format?.kind === "webtoon";
      if (needsImport(items) || webtoon) {
        const target = chapterId ? project.chapters.find((c) => c.id === chapterId) : project.chapters[project.chapters.length - 1];
        const beforePages = target?.pageIds ?? [];
        setState((s) => ({ ...s, importing: (s.importing ?? 0) + items.length }));
        try {
          const { pages } = await importFiles(project.id, items, chapterId);
          const next = await client.getProject({ projectId: project.id });
          const live = new Set(next.pages.map((p) => p.id));
          for (const oldId of beforePages) if (!live.has(oldId)) forgetAssets(project.id, oldId);
          setState((s) =>
            withLiveSelection({
              ...s,
              project: next,
              pageId: s.pageId && live.has(s.pageId) ? s.pageId : (pages[0] ?? next.pages[0]?.id),
            }),
          );
        } catch (error) {
          fail(error);
        } finally {
          setState((s) => ({ ...s, importing: Math.max(0, (s.importing ?? 0) - items.length) || undefined }));
        }
        return;
      }
      const list = items.map((item) => item.file);
      list.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
      try {
        let first: string | undefined;
        for (const file of list) {
          const page = await client.addPage({
            projectId: project.id,
            name: file.name,
            data: new Uint8Array(await file.arrayBuffer()),
            chapterId: chapterId ?? "",
          });
          first ??= page.id;
        }
        await reloadProject(project.id);
        setState((s) => ({ ...s, pageId: s.pageId ?? first }));
      } catch (error) {
        fail(error);
      }
    },
    [state.project, fail, reloadProject],
  );

  const removePage = useCallback(
    async (pageId: string) => {
      if (!state.project) return;
      try {
        const project = await client.removePage({ projectId: state.project.id, pageId });
        forgetAssets(state.project.id, pageId);
        setState((s) => ({
          ...s,
          project,
          pageId: s.pageId === pageId ? project.pages[0]?.id : s.pageId,
          blockId: s.pageId === pageId ? undefined : s.blockId,
        }));
      } catch (error) {
        fail(error);
      }
    },
    [state.project, fail],
  );

  const removePages = useCallback(
    async (pageIds: string[]) => {
      const project = state.project;
      if (!project || !pageIds.length) return;
      try {
        await removePagesRequest(project.id, pageIds);
        const next = await client.getProject({ projectId: project.id });
        for (const pageId of pageIds) forgetAssets(project.id, pageId);
        const gone = new Set(pageIds);
        setState((s) => {
          // The current page stays if it is left, else the first page after the removed ones.
          const order = s.project?.chapters.flatMap((c) => c.pageIds) ?? [];
          const after = order.slice(order.indexOf(s.pageId ?? "") + 1).find((id) => !gone.has(id) && next.pages.some((p) => p.id === id));
          const pageId = s.pageId && !gone.has(s.pageId) ? s.pageId : (after ?? next.pages[0]?.id);
          return { ...s, project: next, pageId, pageSelection: pageId ? [pageId] : [], blockId: pageId === s.pageId ? s.blockId : undefined };
        });
      } catch (error) {
        fail(error);
      }
    },
    [state.project, fail],
  );

  const selectPages = useCallback((pageIds: string[], mode: "replace" | "add" = "replace") => {
    setState((s) => {
      const order = s.project?.chapters.flatMap((c) => c.pageIds) ?? [];
      const base = mode === "add" ? (selectedPages(s).length ? selectedPages(s) : s.pageId ? [s.pageId] : []) : [];
      const selection = order.filter((id) => base.includes(id) || pageIds.includes(id));
      if (!selection.length) return s;
      const pageId = s.pageId && selection.includes(s.pageId) ? s.pageId : selection[0];
      const same = pageId === s.pageId;
      return { ...s, pageId, pageSelection: selection, pageAnchor: pageIds[0] ?? s.pageAnchor, chapterSelection: [], blockId: same ? s.blockId : undefined, rasterId: same ? s.rasterId : undefined };
    });
  }, []);

  const swapPageSources = useCallback(
    async (swaps: [pageId: string, file: File][]) => {
      const project = state.project;
      if (!project || !swaps.length) return;
      try {
        await uploadPageSources(project.id, swaps);
        const next = await client.getProject({ projectId: project.id });
        for (const [pageId] of swaps) forgetAssets(project.id, pageId);
        setState((s) => withLiveSelection({ ...s, project: next }));
      } catch (error) {
        fail(error);
      }
    },
    [state.project, fail],
  );

  const restructure = useCallback(
    async (call: (projectId: string) => Promise<Project>) => {
      const project = state.project;
      if (!project) return;
      try {
        const next = await call(project.id);
        setState((s) => ({
          ...s,
          project: next,
          pageId: next.pages.some((p) => p.id === s.pageId) ? s.pageId : next.pages[0]?.id,
        }));
      } catch (error) {
        fail(error);
        await reloadProject(project.id).catch(() => undefined);
      }
    },
    [state.project, fail, reloadProject],
  );

  const createChapter = useCallback(
    (name?: string) => restructure((projectId) => client.createChapter({ projectId, name: name ?? "" })),
    [restructure],
  );

  const renameChapter = useCallback(
    (chapterId: string, name: string) => restructure((projectId) => client.renameChapter({ projectId, chapterId, name })),
    [restructure],
  );

  const deleteChapter = useCallback(
    async (chapterId: string) => {
      const project = state.project;
      const doomed = project?.chapters.find((c) => c.id === chapterId)?.pageIds ?? [];
      await restructure((projectId) => client.deleteChapter({ projectId, chapterId }));
      if (project) for (const pageId of doomed) forgetAssets(project.id, pageId);
    },
    [state.project, restructure],
  );

  const restitchChapter = useCallback(
    async (chapterId: string, cuts?: number[], stripHeight?: number) => {
      const project = state.project;
      if (!project) return;
      const old = project.chapters.find((c) => c.id === chapterId)?.pageIds ?? [];
      const viewing = !!state.pageId && old.includes(state.pageId);
      await restructure(async (projectId) => {
        if (cuts !== undefined) {
          await restitchChapterRequest(projectId, chapterId, cuts, stripHeight);
          return client.getProject({ projectId });
        }
        return client.restitchChapter({ projectId, chapterId });
      });
      for (const pageId of old) forgetAssets(project.id, pageId);
      // The page being viewed is gone: show the chapter's first new page.
      if (viewing) {
        setState((s) => ({
          ...s,
          pageId: s.project?.chapters.find((c) => c.id === chapterId)?.pageIds[0] ?? s.pageId,
          blockId: undefined,
          adjustingCuts: false,
        }));
      }
    },
    [state.project, state.pageId, restructure],
  );

  const restitchChapters = useCallback(
    async (chapterIds: string[]) => {
      const project = state.project;
      if (!project || !chapterIds.length) return;
      const oldByChapter = new Map(project.chapters.map((c) => [c.id, c.pageIds]));
      const viewingChapter = chapterIds.find((id) => state.pageId && (oldByChapter.get(id) ?? []).includes(state.pageId));
      try {
        let next: Project | undefined;
        for (const chapterId of chapterIds) {
          next = await client.restitchChapter({ projectId: project.id, chapterId });
          for (const pageId of oldByChapter.get(chapterId) ?? []) forgetAssets(project.id, pageId);
        }
        if (next) {
          const finalProject = next;
          setState((s) => {
            const targetPage = viewingChapter ? finalProject.chapters.find((c) => c.id === viewingChapter)?.pageIds[0] : undefined;
            const pageId = targetPage ?? (finalProject.pages.some((p) => p.id === s.pageId) ? s.pageId : finalProject.pages[0]?.id);
            return withLiveSelection({ ...s, project: finalProject, pageId, blockId: undefined, adjustingCuts: false });
          });
        }
      } catch (error) {
        fail(error);
        await reloadProject(project.id).catch(() => undefined);
      }
    },
    [state.project, state.pageId, fail, reloadProject],
  );

  const setProjectFormat = useCallback(
    async (format: ProjectFormatInit) => {
      const prevKind = state.project?.format?.kind === "webtoon" ? "webtoon" : "manga";
      await restructure((projectId) => client.setProjectFormat({ projectId, format }));
      const nextKind = format.kind === "webtoon" ? "webtoon" : "manga";
      if (nextKind !== prevKind) {
        setState((s) => ({
          ...s,
          runScope: defaultRunScope(nextKind === "webtoon"),
          adjustingCuts: nextKind === "webtoon" ? s.adjustingCuts : false,
        }));
      }
    },
    [state.project?.format?.kind, restructure],
  );

  const arrange = useCallback(
    async (layout: ChapterLayout[]) => {
      // Optimistic: the sidebar already shows the new order, so apply it locally first.
      setState((s) => {
        if (!s.project) return s;
        const byId = new Map(s.project.pages.map((p) => [p.id, p]));
        const known = new Map(s.project.chapters.map((c) => [c.id, c]));
        const chapters = layout.map((entry) => ({ ...known.get(entry.id)!, pageIds: entry.pageIds }) as Chapter);
        const pages = layout.flatMap((entry) => entry.pageIds.map((id) => byId.get(id))).filter((p): p is Page => !!p);
        return { ...s, project: { ...s.project, chapters, pages } as Project };
      });
      await restructure((projectId) =>
        client.arrangeProject({ projectId, chapters: layout.map((entry) => ({ chapterId: entry.id, pageIds: entry.pageIds })) }),
      );
    },
    [restructure],
  );

  /** A masked job (generative fill, remove brush) while a job runs: it goes first in that job
   * (Next with a mask) and resolves once it has run, true when it did. */
  const runMaskedNext = useCallback(
    async (job: JobState, pageId: string, options: RunOptions): Promise<boolean | undefined> => {
      const stage = options.stage ?? "inpainting";
      const from = job.events.length;
      const reply = await client.prioritize({ jobId: job.id, pageId, stages: [stage], inpaintingMask: options.mask, fillPrompt: options.fillPrompt });
      if (!reply.accepted) return undefined;
      return new Promise<boolean>((resolve) => {
        const check = () => {
          // Ours is the first start of the stage on the page after it was put first (nothing
          // else starts before it), and the step that settles after that.
          let queued = false;
          let started = false;
          for (let i = from; i < job.events.length; i++) {
            const event = job.events[i];
            if (event.pageId !== pageId) continue;
            if (event.kind === "requeued" && event.stages.includes(stage)) queued = true;
            else if (queued && event.stage === stage && (event.kind === "loading" || event.kind === "running")) started = true;
            else if (started && event.stage === stage && (event.kind === "finished" || event.kind === "skipped" || event.kind === "failed")) {
              done(event.kind !== "failed");
              return;
            }
          }
          if (job.status !== "running") done(false);
        };
        const done = (ok: boolean) => {
          jobListeners.current.delete(check);
          resolve(ok);
        };
        jobListeners.current.add(check);
        check();
      });
    },
    [],
  );

  const run = useCallback(
    async (options: RunOptions): Promise<boolean> => {
      const project = state.project;
      if (!project) return false;
      const busy = jobRef.current;
      if (busy?.status === "running") {
        // A painted mask joins the running job as its next work; anything else waits its turn.
        const pageId = options.pageIds?.[0] ?? state.pageId;
        if (!options.mask || !busy.id || !pageId) return false;
        const ok = await runMaskedNext(busy, pageId, options);
        if (ok !== undefined) return ok;
        // The job is ending: run on its own once it has.
        for (let i = 0; i < 50 && jobRef.current?.status === "running"; i++) await new Promise((r) => setTimeout(r, 100));
        if (jobRef.current?.status === "running") return false;
      }
      const chapterPages = project.chapters.find((c) => c.pageIds.includes(state.pageId ?? ""))?.pageIds ?? [];
      const pageIds =
        options.pageIds ??
        (options.scope === "selection"
          ? selectedPages(state)
          : options.scope === "chapters"
            ? selectedChapters(state).flatMap((c) => c.pageIds)
            : options.scope === "page" && state.pageId
              ? [state.pageId]
              : options.scope === "chapter"
                ? chapterPages
                : []);
      if (options.scope !== "page" && options.scope !== "project" && pageIds.length === 0) return false;
      // A redo or Continue adds to the run it was started from, so the Activity trace keeps that run in one place.
      const earlier = options.force || options.resume ? jobRef.current : undefined;
      const base = { completed: earlier?.completed ?? 0, total: earlier?.total ?? 0 };
      const job: JobState = earlier
        ? { ...earlier, id: "", status: "running", events: [...earlier.events], current: undefined, message: undefined }
        : { id: "", status: "running", events: [], completed: 0, total: 0, masked: !!options.mask };
      job.force = options.force ?? false;
      jobRef.current = job;
      setState((s) => ({ ...s, job: { ...job, events: [...job.events] } }));
      try {
        const stream = client.run({
          projectId: project.id,
          pageIds,
          operation: { kind: options.kind, stage: options.stage ?? "", stages: options.stages ?? [] },
          inpaintingMask: options.mask,
          fillPrompt: options.fillPrompt,
          force: options.force ?? false,
        });
        for await (const event of stream) {
          job.id = event.jobId;
          if (event.kind === "step") {
            addPreview(job, event);
            setState((s) => ({ ...s, job: { ...job } }));
            continue;
          }
          if (event.pageId && event.kind !== "loading" && event.kind !== "running") clearPreviews(job, event.pageId);
          job.events.push(event);
          // A redo comes on top of the earlier total; Continue is the last part of it.
          if (options.resume && event.kind === "started") base.completed = base.total = Math.max(0, base.total - event.total);
          if (event.total) job.total = base.total + event.total;
          if (event.completed) job.completed = base.completed + event.completed;
          if (event.kind === "loading" || event.kind === "running") {
            job.current = { page: event.pageId, stage: event.stage, model: event.model, kind: event.kind };
          }
          if (event.page) replacePage(event.page);
          if (!event.pageId && (event.kind === "completed" || event.kind === "stopped" || event.kind === "failed")) {
            job.status = event.kind === "completed" ? "completed" : event.kind === "stopped" ? "stopped" : "failed";
            job.message = event.message || undefined;
            job.current = undefined;
          }
          setState((s) => ({ ...s, job: { ...job, events: [...job.events] } }));
          notifyJob();
        }
        if (job.status === "running") job.status = "completed";
        notifyJob();
        job.current = undefined;
        clearPreviews(job);
        const fresh = await client.getProject({ projectId: project.id });
        setState((s) => ({
          ...s,
          job: { ...job, events: [...job.events] },
          project: fresh,
          view: s.view === "source" && job.status === "completed" ? "render" : s.view,
        }));
        return job.status === "completed";
      } catch (error) {
        job.status = "failed";
        notifyJob();
        job.message = describeError(error);
        job.current = undefined;
        clearPreviews(job);
        setState((s) => ({ ...s, job: { ...job, events: [...job.events] } }));
        fail(error);
        return false;
      }
    },
    [state.project, state.pageId, state.pageSelection, state.chapterSelection, replacePage, fail, runMaskedNext],
  );

  const stop = useCallback(async () => {
    const job = jobRef.current;
    if (!job?.id) return;
    try {
      await client.stop({ jobId: job.id });
    } catch (error) {
      fail(error);
    }
  }, [fail]);

  const runNext = useCallback(
    async (pageId: string, stages: StageName[], force: boolean) => {
      const job = jobRef.current;
      try {
        if (job?.status === "running" && job.id) {
          const reply = await client.prioritize({ jobId: job.id, pageId, stages, force });
          if (reply.accepted) return;
          // The run is ending: wait for its stream to close, then run the page on its own.
          for (let i = 0; i < 50 && jobRef.current?.status === "running"; i++) await new Promise((r) => setTimeout(r, 100));
        }
        await run({ kind: "stages", stages, scope: "page", pageIds: [pageId], force });
      } catch (error) {
        fail(error);
      }
    },
    [run, fail],
  );

  const updateBlock = useCallback(
    async (layerId: string, patch: BlockPatch) => {
      const project = state.project;
      const pageId = state.pageId;
      if (!project || !pageId) return;
      const fields: string[] = [];
      if (patch.sourceText !== undefined) fields.push("source_text");
      if (patch.translation !== undefined) fields.push("translation");
      if (patch.typography !== undefined) fields.push("typography", ...(patch.typographyFields ?? []).map((key) => `typography.${key}`));
      if (patch.frame !== undefined) fields.push("frame");
      if (patch.visible !== undefined) fields.push("visible");
      if (patch.warp !== undefined) fields.push("warp");
      if (patch.distort !== undefined) fields.push("distort");
      try {
        const page = await client.updateTextBlock({
          projectId: project.id,
          pageId,
          layerId,
          sourceText: patch.sourceText,
          translation: patch.translation,
          translationStyles: patch.translationStyles ?? [],
          typography: patch.typography,
          frame: patch.frame ?? [],
          visible: patch.visible,
          warp: patch.warp ?? undefined,
          distort: patch.distort ?? [],
          fields,
        });
        replacePage(page);
        setState((s) => (s.project ? { ...s, project: { ...s.project, canUndo: true, canRedo: false } as Project } : s));
      } catch (error) {
        fail(error);
      }
    },
    [state.project, state.pageId, replacePage, fail],
  );

  const createBlock = useCallback(
    async (bounds: { x: number; y: number; width: number; height: number }) => {
      const project = state.project;
      const pageId = state.pageId;
      if (!project || !pageId) return undefined;
      try {
        const before = new Set(project.pages.find((p) => p.id === pageId)?.blocks.map((b) => b.layerId));
        const page = await client.createTextBlock({ projectId: project.id, pageId, bounds });
        replacePage(page);
        const created = page.blocks.find((b) => !before.has(b.layerId));
        setState((s) => ({ ...s, blockId: created?.layerId, tool: "select" }));
        return created?.layerId;
      } catch (error) {
        fail(error);
        return undefined;
      }
    },
    [state.project, state.pageId, replacePage, fail],
  );

  const fitBlockToBubble = useCallback(
    async (layerId: string, margin?: number) => {
      const project = state.project;
      const pageId = state.pageId;
      if (!project || !pageId) return;
      try {
        replacePage(await client.fitTextBlockToBubble({ projectId: project.id, pageId, layerId, margin }));
        setState((s) => (s.project ? { ...s, project: { ...s.project, canUndo: true, canRedo: false } as Project } : s));
      } catch (error) {
        fail(error);
      }
    },
    [state.project, state.pageId, replacePage, fail],
  );

  const deleteBlock = useCallback(
    async (layerId: string) => {
      const project = state.project;
      const pageId = state.pageId;
      if (!project || !pageId) return;
      try {
        replacePage(await client.deleteTextBlock({ projectId: project.id, pageId, layerId }));
        setState((s) => ({ ...s, blockId: s.blockId === layerId ? undefined : s.blockId }));
      } catch (error) {
        fail(error);
      }
    },
    [state.project, state.pageId, replacePage, fail],
  );

  const pageCall = useCallback(
    async (call: (projectId: string, pageId: string) => Promise<Page>) => {
      const project = state.project;
      const pageId = state.pageId;
      if (!project || !pageId) return;
      try {
        replacePage(await call(project.id, pageId));
        setState((s) => (s.project ? { ...s, project: { ...s.project, canUndo: true, canRedo: false } as Project } : s));
      } catch (error) {
        fail(error);
      }
    },
    [state.project, state.pageId, replacePage, fail],
  );

  const setLayerVisibility = useCallback(
    (layerIds: string[], visible?: boolean, opacity?: number) =>
      pageCall((projectId, pageId) => client.setLayerVisibility({ projectId, pageId, layerIds, visible, opacity })),
    [pageCall],
  );

  const moveLayer = useCallback(
    (layerId: string, delta: number) => pageCall((projectId, pageId) => client.moveLayer({ projectId, pageId, layerId, delta })),
    [pageCall],
  );

  // Like pageCall, but hands back the saved page: the canvas keeps its revision to know the layer pixels it already shows.
  const setRasterLayer = useCallback(
    async (kind: "paint" | "cleanup", layerId: string | undefined, png: Uint8Array, at?: { x: number; y: number }) => {
      let saved: Page | undefined;
      const patch = at ? { patch: true, x: at.x, y: at.y } : {};
      await pageCall(async (projectId, pageId) => (saved = await client.setRasterLayer({ projectId, pageId, kind, layerId: layerId ?? "", png, ...patch })));
      return saved;
    },
    [pageCall],
  );

  const addRasterLayer = useCallback(async () => {
    const before = new Set(currentPage(state)?.rasterLayers.map((layer) => layer.id));
    const above = state.rasterId && before.has(state.rasterId) ? state.rasterId : "";
    let saved: Page | undefined;
    await pageCall(async (projectId, pageId) => (saved = await client.addRasterLayer({ projectId, pageId, aboveLayerId: above })));
    const created = saved?.rasterLayers.find((layer) => !before.has(layer.id));
    if (created) setState((s) => ({ ...s, rasterId: created.id, blockId: undefined }));
  }, [state, pageCall]);

  const placeImage = useCallback(
    async (file: File) => {
      const before = new Set(currentPage(state)?.rasterLayers.map((layer) => layer.id));
      const above = state.rasterId && before.has(state.rasterId) ? state.rasterId : "";
      let saved: Page | undefined;
      await pageCall(async (projectId, pageId) => {
        const image = new Uint8Array(await file.arrayBuffer());
        return (saved = await client.placeImage({ projectId, pageId, image, name: file.name.replace(/\.[^.]+$/, ""), aboveLayerId: above }));
      });
      const created = saved?.rasterLayers.find((layer) => !before.has(layer.id));
      // Ready to be moved and scaled, in a view that shows it.
      if (created) setState((s) => ({ ...s, rasterId: created.id, blockId: undefined, tool: "select", view: s.view === "source" ? "render" : s.view }));
    },
    [state, pageCall],
  );

  const setLayerFrame = useCallback(
    (layerId: string, frame: { x: number; y: number }[]) => pageCall((projectId, pageId) => client.setLayerFrame({ projectId, pageId, layerId, frame })),
    [pageCall],
  );

  const deleteLayer = useCallback(
    async (layerId: string) => {
      await pageCall((projectId, pageId) => client.deleteLayer({ projectId, pageId, layerId }));
      setState((s) => ({
        ...s,
        blockId: s.blockId === layerId ? undefined : s.blockId,
        rasterId: s.rasterId === layerId ? undefined : s.rasterId,
      }));
    },
    [pageCall],
  );

  const linkSeries = useCallback(
    async (system: string, source: string, series: string) => {
      try {
        const project = state.project ?? (await client.createProject({ name: "Untitled" }));
        let link: LinkView;
        try {
          link = await sources.setLink(project.id, { system, source, series });
        } catch (error) {
          const challenge = challengeOf(error);
          if (!challenge) throw error;
          setState((s) => ({ ...s, browser: { ...challenge, resume: () => void linkSeries(system, source, series) } }));
          return;
        }
        const [fresh, list] = await Promise.all([client.getProject({ projectId: project.id }), client.listProjects({})]);
        setState((s) => ({
          ...s,
          project: fresh,
          link,
          projects: list.projects,
          sourcesOpen: false,
          pageId: fresh.pages.some((p) => p.id === s.pageId) ? s.pageId : fresh.pages[0]?.id,
        }));
      } catch (error) {
        fail(error);
      }
    },
    [state.project, fail],
  );

  const linkCall = useCallback(
    async (call: (projectId: string) => Promise<LinkView | null | void>) => {
      const project = state.project;
      if (!project) return;
      try {
        const link = await call(project.id);
        setState((s) => (s.project?.id === project.id ? { ...s, link: link ?? null } : s));
      } catch (error) {
        const challenge = challengeOf(error);
        if (challenge) setState((s) => ({ ...s, browser: { ...challenge, resume: () => void linkCall(call) } }));
        else fail(error);
      }
    },
    [state.project, fail],
  );

  const unlinkSource = useCallback(() => linkCall((projectId) => sources.unlink(projectId)), [linkCall]);
  const refreshSource = useCallback(() => linkCall((projectId) => sources.refresh(projectId)), [linkCall]);
  const downloadChapters = useCallback((ids: string[]) => linkCall((projectId) => sources.download(projectId, ids)), [linkCall]);
  const cancelDownload = useCallback((id: string) => linkCall((projectId) => sources.cancel(projectId, id)), [linkCall]);

  // While chapters download, follow their progress; a finished chapter means new pages to load.
  const downloading = !!state.link?.chapters.some((c) => c.download && c.download.state !== "failed");
  const linkedProject = state.project?.id;
  useEffect(() => {
    if (!downloading || !linkedProject) return;
    const timer = window.setInterval(async () => {
      try {
        const link = await sources.link(linkedProject);
        const landed = (current?: LinkView | null) => {
          const before = new Set(current?.chapters.filter((c) => c.chapter_id).map((c) => c.id));
          return !!link?.chapters.some((c) => c.chapter_id && !before.has(c.id));
        };
        let fresh: Project | undefined;
        if (landed(linkRef.current)) fresh = await client.getProject({ projectId: linkedProject });
        setState((s) =>
          s.project?.id !== linkedProject ? s : fresh ? { ...s, link, project: fresh, pageId: s.pageId ?? fresh.pages[0]?.id } : { ...s, link },
        );
      } catch {
        /* the next tick retries */
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [downloading, linkedProject]);

  const saveConfig = useCallback(
    async (config: Config) => {
      try {
        const saved = await client.setConfig(config);
        const capabilities = await client.getCapabilities({});
        setState((s) => ({ ...s, config: saved, capabilities }));
        void refreshModels();
      } catch (error) {
        fail(error);
      }
    },
    [fail, refreshModels],
  );

  const actions: Actions = useMemo(
    () => ({
      refresh,
      refreshModels,
      reloadProject,
      openProject,
      closeProject,
      createProject,
      renameProject,
      deleteProject,
      undo: () => history("undo"),
      redo: () => history("redo"),
      uploadPages,
      removePage,
      removePages,
      selectPages,
      swapPageSources,
      createChapter,
      renameChapter,
      deleteChapter,
      restitchChapter,
      restitchChapters,
      setAdjustingCuts: (adjustingCuts) => setState((s) => (s.adjustingCuts === adjustingCuts ? s : { ...s, adjustingCuts })),
      setProjectFormat,
      arrange,
      selectPage: (pageId, mode = "replace") =>
        setState((s) => ({ ...s, ...nextSelection(s, pageId, mode), chapterSelection: [], blockId: undefined, rasterId: undefined })),
      selectChapter: (chapterId, mode = "replace") => setState((s) => ({ ...s, ...nextChapterSelection(s, chapterId, mode) })),
      clearChapterSelection: () => setState((s) => (s.chapterSelection.length ? { ...s, chapterSelection: [] } : s)),
      selectBlock: (blockId) => setState((s) => ({ ...s, blockId, rasterId: blockId ? undefined : s.rasterId, freeTransform: s.freeTransform && blockId === s.blockId })),
      setFreeTransform: (freeTransform) => setState((s) => ({ ...s, freeTransform: freeTransform && !!s.blockId })),
      selectRaster: (rasterId) => setState((s) => ({ ...s, rasterId, blockId: rasterId ? undefined : s.blockId })),
      setView: (view) => setState((s) => ({ ...s, view })),
      setTool: (tool) => setState((s) => ({ ...s, tool })),
      setBrush: (brush) => {
        saveJson(BRUSH_KEY, brush);
        setState((s) => ({ ...s, brush }));
      },
      setFillShape: (fillShape) => {
        saveJson(FILL_KEY, { shape: fillShape });
        setState((s) => ({ ...s, fillShape }));
      },
      setShortcut: (action, key) =>
        setState((s) => {
          const shortcuts = { ...s.shortcuts, [action]: key.toLowerCase() };
          saveJson(SHORTCUTS_KEY, shortcuts);
          return { ...s, shortcuts };
        }),
      setSettingsOpen: (settingsOpen, settingsTab) =>
        setState((s) =>
          settingsOpen
            ? { ...s, settingsOpen, settingsTab, settingsFromModels: s.modelsOpen, modelsOpen: false, settingsFromSources: s.sourcesOpen, sourcesOpen: false }
            : { ...s, settingsOpen, modelsOpen: !!s.settingsFromModels, settingsFromModels: false, sourcesOpen: !!s.settingsFromSources, settingsFromSources: false },
        ),
      setModelsOpen: (modelsOpen, modelsSearch) => setState((s) => ({ ...s, modelsOpen, modelsSearch, settingsOpen: false })),
      setSourcesOpen: (sourcesOpen) => setState((s) => ({ ...s, sourcesOpen, settingsOpen: false, modelsOpen: false })),
      openBrowser: (challenge, resume) => setState((s) => ({ ...s, browser: { ...challenge, resume } })),
      closeBrowser: (resumed) =>
        setState((s) => {
          if (resumed) window.setTimeout(() => s.browser?.resume?.(), 0);
          return { ...s, browser: undefined };
        }),
      linkSeries,
      unlinkSource,
      refreshSource,
      downloadChapters,
      cancelDownload,
      setRunScope: (runScope) =>
        setState((s) => {
          const stored = loadRun();
          const webtoon = s.project?.format?.kind === "webtoon";
          saveJson(RUN_KEY, {
            ...stored,
            ...(webtoon ? { webtoonScope: runScope } : { scope: runScope }),
            stages: s.runStages,
          });
          return { ...s, runScope };
        }),
      setRunStages: (runStages) =>
        setState((s) => {
          const stored = loadRun();
          saveJson(RUN_KEY, { ...stored, stages: runStages });
          return { ...s, runStages };
        }),
      setLayerVisibility,
      moveLayer,
      setRasterLayer,
      deleteLayer,
      addRasterLayer,
      placeImage,
      setLayerFrame,
      setTheme: (theme) => setState((s) => ({ ...s, theme })),
      setPalette: (palette) => setState((s) => ({ ...s, palette })),
      toggleOverlay: (kind) => setState((s) => (kind === "blocks" ? { ...s, showBlocks: !s.showBlocks } : { ...s, showRegions: !s.showRegions })),
      run,
      stop,
      runNext,
      updateBlock,
      createBlock,
      deleteBlock,
      fitBlockToBubble,
      saveConfig,
      dismissError: () => setState((s) => ({ ...s, error: undefined })),
      reportError: (message) => setState((s) => ({ ...s, error: message })),
    }),
    [
      refresh,
      refreshModels,
      reloadProject,
      openProject,
      closeProject,
      createProject,
      renameProject,
      deleteProject,
      history,
      uploadPages,
      removePage,
      removePages,
      selectPages,
      swapPageSources,
      createChapter,
      renameChapter,
      deleteChapter,
      restitchChapter,
      restitchChapters,
      setProjectFormat,
      arrange,
      run,
      stop,
      runNext,
      updateBlock,
      createBlock,
      deleteBlock,
      fitBlockToBubble,
      saveConfig,
      setLayerVisibility,
      moveLayer,
      setRasterLayer,
      deleteLayer,
      addRasterLayer,
      placeImage,
      setLayerFrame,
      linkSeries,
      unlinkSource,
      refreshSource,
      downloadChapters,
      cancelDownload,
    ],
  );

  const value = useMemo(() => ({ ...state, ...actions }), [state, actions]);
  const [store] = useState(createStore);
  // Set while rendering, so picks rendered in this pass read the same workspace as the context
  // (the app renders no transitions or Suspense, so a render is never thrown away); picks that
  // did not re-render with it hear about it before paint.
  store.value = value;
  useLayoutEffect(() => store.emit(), [store, value]);
  return (
    <StoreCtx.Provider value={store}>
      <Ctx.Provider value={value}>{children}</Ctx.Provider>
    </StoreCtx.Provider>
  );
}

export type Workspace = State & Actions;

/** A stable getter for the latest workspace, for event handlers: reading it subscribes to nothing. */
export function useWorkspaceGetter(): () => Workspace {
  const store = useContext(StoreCtx);
  if (!store) throw new Error("useWorkspaceGetter outside WorkspaceProvider");
  return useCallback(() => store.value, [store]);
}
/** The picked fields of the workspace and every action. */
export type WorkspacePick<K extends keyof State> = Pick<State, K> & Actions;

/**
 * Only the `keys` of the workspace state, plus every action (stable, always the latest). The
 * component re-renders when a picked field changes, not on every workspace change.
 */
export function useWorkspacePick<K extends keyof State>(...keys: K[]): WorkspacePick<K> {
  const store = useContext(StoreCtx);
  if (!store) throw new Error("useWorkspacePick outside WorkspaceProvider");
  const last = useRef<Pick<State, K> | null>(null);
  const picked = useSyncExternalStore(store.subscribe, () => {
    const value = store.value;
    const prev = last.current;
    if (prev && keys.every((key) => prev[key] === value[key])) return prev;
    const next = {} as Pick<State, K>;
    for (const key of keys) next[key] = value[key];
    last.current = next;
    return next;
  });
  return useMemo(() => Object.assign(Object.create(store.actions) as Actions, picked), [store, picked]);
}

export function useWorkspace(): State & Actions {
  const value = useContext(Ctx);
  if (!value) throw new Error("useWorkspace outside WorkspaceProvider");
  return value;
}

/** Drops a selected block or raster layer the page no longer has: a re-run, an undo or the agent
 * replaced the page's layers, and an edit sent for the old id would fail ("has no text layer"). */
function withLiveSelection(state: State): State {
  const page = currentPage(state);
  const blockId = state.blockId && page?.blocks.some((b) => b.layerId === state.blockId) ? state.blockId : undefined;
  const rasterId = state.rasterId && page?.rasterLayers.some((r) => r.id === state.rasterId) ? state.rasterId : undefined;
  return blockId === state.blockId && rasterId === state.rasterId ? state : { ...state, blockId, rasterId };
}

export function currentPage(state: Pick<State, "project" | "pageId">): Page | undefined {
  return state.project?.pages.find((p) => p.id === state.pageId);
}

export function currentRaster(state: State): RasterLayer | undefined {
  return currentPage(state)?.rasterLayers.find((layer) => layer.id === state.rasterId);
}

export function currentBlock(state: State): TextBlock | undefined {
  return currentPage(state)?.blocks.find((b) => b.layerId === state.blockId);
}

export function stageDone(page: Page, stage: StageName): boolean {
  return page.stages.some((s) => s.stage === stage && s.done);
}

/** Pages finished through every stage. */
export function pageComplete(page: Page): boolean {
  return STAGES.every((stage) => stageDone(page, stage));
}

/** The pages a sidebar multi-selection holds, in project order; empty unless 2+ pages including the current one. */
export function selectedPages(state: Pick<State, "project" | "pageId" | "pageSelection">): string[] {
  const order = state.project?.chapters.flatMap((c) => c.pageIds) ?? [];
  const picked = order.filter((id) => state.pageSelection.includes(id));
  return picked.length > 1 && state.pageId && picked.includes(state.pageId) ? picked : [];
}

/** The chapters picked in the sidebar, in project order; only those still in the project. */
export function selectedChapters(state: Pick<State, "project" | "chapterSelection">): Chapter[] {
  return state.project?.chapters.filter((c) => state.chapterSelection.includes(c.id)) ?? [];
}

/**
 * Applies a Ctrl/Shift click on a chapter row, as `nextSelection` does for pages; the anchor starts
 * at the current page's chapter. Picking chapters drops a page multi-selection, so one pick rules.
 */
function nextChapterSelection(s: State, chapterId: string, mode: SelectMode): Pick<State, "chapterSelection" | "chapterAnchor" | "pageSelection"> {
  const order = s.project?.chapters.map((c) => c.id) ?? [];
  const base = selectedChapters(s).map((c) => c.id);
  const fallback = chapterOf(s, s.pageId)?.id;
  let anchor = s.chapterAnchor && order.includes(s.chapterAnchor) && base.length ? s.chapterAnchor : (fallback ?? chapterId);
  let selection: string[];
  if (mode === "toggle") {
    selection = base.includes(chapterId) ? base.filter((id) => id !== chapterId) : [...base, chapterId];
    anchor = chapterId;
  } else if (mode === "range" || mode === "add-range") {
    const from = order.indexOf(anchor);
    const to = order.indexOf(chapterId);
    const run = from < 0 || to < 0 ? [chapterId] : order.slice(Math.min(from, to), Math.max(from, to) + 1);
    selection = mode === "add-range" ? [...base, ...run] : run;
  } else {
    selection = [];
    anchor = chapterId;
  }
  return { chapterSelection: order.filter((id) => selection.includes(id)), chapterAnchor: anchor, pageSelection: s.pageId ? [s.pageId] : [] };
}

/**
 * Applies a sidebar click, as file managers do: a plain click selects one page, Ctrl/Cmd adds or
 * removes one, Shift selects the run from the anchor (the last page clicked without Shift), and
 * Ctrl+Shift adds that run to the selection. The clicked page becomes the current one.
 */
function nextSelection(s: State, pageId: string, mode: SelectMode): Pick<State, "pageId" | "pageSelection" | "pageAnchor"> {
  const order = s.project?.chapters.flatMap((c) => c.pageIds) ?? [];
  const current = selectedPages(s);
  const base = current.length ? current : s.pageId ? [s.pageId] : [];
  let selection: string[];
  let anchor = s.pageAnchor && order.includes(s.pageAnchor) ? s.pageAnchor : s.pageId;
  if (mode === "toggle") {
    selection = base.includes(pageId) ? base.filter((id) => id !== pageId) : [...base, pageId];
    anchor = pageId;
  } else if (mode === "range" || mode === "add-range") {
    const from = order.indexOf(anchor ?? pageId);
    const to = order.indexOf(pageId);
    const run = from < 0 || to < 0 ? [pageId] : order.slice(Math.min(from, to), Math.max(from, to) + 1);
    selection = mode === "add-range" ? [...base, ...run] : run;
  } else {
    selection = [pageId];
    anchor = pageId;
  }
  selection = order.filter((id) => selection.includes(id));
  const page = selection.includes(pageId) ? pageId : (selection[selection.length - 1] ?? pageId);
  return { pageId: page, pageSelection: selection.length ? selection : [page], pageAnchor: anchor };
}

export function chapterOf(state: Pick<State, "project">, pageId: string | undefined): Chapter | undefined {
  if (!pageId) return undefined;
  return state.project?.chapters.find((c) => c.pageIds.includes(pageId));
}
