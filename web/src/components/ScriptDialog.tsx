// Proofreader script round-trip dialog: export text blocks as .docx, LabelPlus .txt, or .json,
// and preview/apply edited translations back onto matching blocks in one undoable step.

import { AlertTriangle, CheckCircle2, Download, FileText, LoaderCircle, Upload } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { cn } from "cn";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { ScrollArea } from "@/components/ui/scroll-area";
import { describeError, saveBlob } from "../api/client";
import {
  SCRIPT_ACCEPT,
  SCRIPT_FORMATS,
  exportScript,
  importScript,
  type ScriptBlockChange,
  type ScriptFormat,
  type ScriptImportReport,
} from "../api/scripts";
import { plural } from "../format";
import { chapterOf, selectedChapters, selectedPages, useWorkspacePick } from "../state/workspace";
import { Select, Switch, Tooltip, type Option } from "./primitives";
import { Badge, Segmented } from "./ui";

export type ScriptTab = "export" | "import";

export interface ScriptDialogOptions {
  tab?: ScriptTab;
  chapterId?: string;
  chapterIds?: string[];
  pageIds?: string[];
}

let openHost: ((options?: ScriptDialogOptions) => void) | undefined;

/** Opens the proofreader script dialog from anywhere in the workspace (Export menu, sidebar, header). */
export function openScriptDialog(options?: ScriptDialogOptions): void {
  openHost?.(options);
}

/** Sidebar Chapters header icon button for proofreader script export & import. */
export function ScriptButton() {
  return (
    <Tooltip content="Proofreader script (export & import)" side="bottom">
      <Button variant="ghost" size="icon-xs" aria-label="Proofreader script" onClick={() => openScriptDialog({ tab: "export" })}>
        <FileText size={14} />
      </Button>
    </Tooltip>
  );
}

/** Mounted once at the top of the app (alongside ConfirmHost). */
export function ScriptDialogHost() {
  const ws = useWorkspacePick("project");
  const [request, setRequest] = useState<ScriptDialogOptions | null>(null);

  useEffect(() => {
    openHost = (options) => setRequest(options ?? { tab: "export" });
    return () => {
      openHost = undefined;
    };
  }, []);

  if (!request || !ws.project) return null;
  return <ScriptDialog initial={request} onClose={() => setRequest(null)} />;
}

// ---- dialog ------------------------------------------------------------------------------------

type ScopeKey = "chapter" | "chapters" | "pages" | "project";

function ScriptDialog({ initial, onClose }: { initial: ScriptDialogOptions; onClose: () => void }) {
  const ws = useWorkspacePick("project", "pageId", "pageSelection", "chapterSelection", "job");
  const project = ws.project!;
  const busy = ws.job?.status === "running";

  const activeChapter = useMemo(() => {
    if (initial.chapterId) return project.chapters.find((c) => c.id === initial.chapterId) ?? chapterOf(ws, ws.pageId);
    if (initial.chapterIds?.length === 1) return project.chapters.find((c) => c.id === initial.chapterIds![0]) ?? chapterOf(ws, ws.pageId);
    return chapterOf(ws, ws.pageId) ?? project.chapters[0];
  }, [initial.chapterId, initial.chapterIds, project.chapters, ws]);

  const pickedChapters = useMemo(() => {
    if (initial.chapterIds && initial.chapterIds.length > 1) {
      const set = new Set(initial.chapterIds);
      return project.chapters.filter((c) => set.has(c.id) && c.pageIds.length > 0);
    }
    return selectedChapters(ws).filter((c) => c.pageIds.length > 0);
  }, [initial.chapterIds, project.chapters, ws]);

  const pickedPages = useMemo(() => {
    if (initial.pageIds && initial.pageIds.length > 0) return initial.pageIds;
    const sel = selectedPages(ws);
    return sel.length > 1 ? sel : [];
  }, [initial.pageIds, ws]);

  const defaultScope: ScopeKey =
    initial.pageIds && initial.pageIds.length > 0
      ? "pages"
      : pickedChapters.length > 1
        ? "chapters"
        : activeChapter && activeChapter.pageIds.length > 0
          ? "chapter"
          : "project";

  const [tab, setTab] = useState<ScriptTab>(initial.tab ?? "export");
  const [scope, setScope] = useState<ScopeKey>(defaultScope);
  const [format, setFormat] = useState<ScriptFormat>("docx");
  const [includeSource, setIncludeSource] = useState(true);
  const [exporting, setExporting] = useState(false);

  // Import state
  const [importScope, setImportScope] = useState<ScopeKey>(defaultScope === "chapters" ? "project" : defaultScope);
  const [file, setFile] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [loadingPreview, setLoadingPreview] = useState(false);
  const [applying, setApplying] = useState(false);
  const [report, setReport] = useState<ScriptImportReport | null>(null);
  const [appliedSummary, setAppliedSummary] = useState<ScriptImportReport | null>(null);
  const [error, setError] = useState<string>();
  const fileInput = useRef<HTMLInputElement>(null);

  const pageMap = useMemo(() => new Map(project.pages.map((p) => [p.id, p])), [project.pages]);

  const exportTargetPages = useMemo(() => {
    if (scope === "pages" && pickedPages.length > 0) return pickedPages;
    if (scope === "chapters" && pickedChapters.length > 0) return pickedChapters.flatMap((c) => c.pageIds);
    if (scope === "chapter" && activeChapter) return activeChapter.pageIds;
    return project.chapters.flatMap((c) => c.pageIds);
  }, [scope, pickedPages, pickedChapters, activeChapter, project.chapters]);

  const exportBlockCount = useMemo(
    () => exportTargetPages.reduce((sum, id) => sum + (pageMap.get(id)?.blocks.length ?? 0), 0),
    [exportTargetPages, pageMap],
  );

  const exportScopeOptions = useMemo<Option<ScopeKey>[]>(() => {
    const opts: Option<ScopeKey>[] = [];
    if (activeChapter && activeChapter.pageIds.length > 0) {
      opts.push({
        value: "chapter",
        label: `Chapter · ${activeChapter.name}`,
        detail: plural(activeChapter.pageIds.length, "page"),
      });
    }
    if (pickedPages.length > 0) {
      opts.push({
        value: "pages",
        label: "Selected pages",
        detail: plural(pickedPages.length, "page"),
      });
    }
    if (pickedChapters.length > 1) {
      const count = pickedChapters.reduce((sum, c) => sum + c.pageIds.length, 0);
      opts.push({
        value: "chapters",
        label: `${pickedChapters.length} selected chapters`,
        detail: plural(count, "page"),
      });
    }
    opts.push({
      value: "project",
      label: "Entire project",
      detail: plural(project.pages.length, "page"),
    });
    return opts;
  }, [activeChapter, pickedPages, pickedChapters, project.pages.length]);

  const importScopeOptions = useMemo<Option<ScopeKey>[]>(() => {
    const opts: Option<ScopeKey>[] = [];
    if (activeChapter && activeChapter.pageIds.length > 0) {
      opts.push({
        value: "chapter",
        label: `Chapter · ${activeChapter.name}`,
        detail: plural(activeChapter.pageIds.length, "page"),
      });
    }
    if (pickedPages.length > 0) {
      opts.push({
        value: "pages",
        label: "Selected pages",
        detail: plural(pickedPages.length, "page"),
      });
    }
    opts.push({
      value: "project",
      label: "Entire project",
      detail: plural(project.pages.length, "page"),
    });
    return opts;
  }, [activeChapter, pickedPages, project.pages.length]);

  const importTargetArgs = useCallback(
    (target: ScopeKey) => {
      if (target === "pages" && pickedPages.length > 0) return { pageIds: pickedPages };
      if (target === "chapter" && activeChapter) return { chapterId: activeChapter.id };
      return {};
    },
    [pickedPages, activeChapter],
  );

  const runPreview = useCallback(
    async (nextFile: File, target: ScopeKey) => {
      setError(undefined);
      setAppliedSummary(null);
      setLoadingPreview(true);
      try {
        const preview = await importScript(project.id, nextFile, { ...importTargetArgs(target), dryRun: true });
        setReport(preview);
      } catch (failure) {
        setReport(null);
        setError(describeError(failure));
      } finally {
        setLoadingPreview(false);
      }
    },
    [project.id, importTargetArgs],
  );

  const chooseFile = (next: File | null) => {
    if (!next) return;
    setFile(next);
    void runPreview(next, importScope);
  };

  const changeImportScope = (nextScope: ScopeKey) => {
    setImportScope(nextScope);
    if (file) void runPreview(file, nextScope);
  };

  const handleExport = async () => {
    setError(undefined);
    setExporting(true);
    try {
      const chapterIds =
        scope === "chapters" && pickedChapters.length > 0
          ? pickedChapters.map((c) => c.id)
          : scope === "chapter" && activeChapter
            ? [activeChapter.id]
            : undefined;
      const pageIds = scope === "pages" && pickedPages.length > 0 ? pickedPages : undefined;
      const { blob, filename } = await exportScript(project.id, {
        format,
        chapterIds,
        pageIds,
        includeSource: SCRIPT_FORMATS[format].supportsSource ? includeSource : undefined,
      });
      saveBlob(blob, filename);
    } catch (failure) {
      setError(describeError(failure));
    } finally {
      setExporting(false);
    }
  };

  const handleApply = async () => {
    if (!file || !report || report.changed_blocks === 0) return;
    setError(undefined);
    setApplying(true);
    try {
      const result = await importScript(project.id, file, { ...importTargetArgs(importScope), dryRun: false });
      await ws.reloadProject(project.id);
      setAppliedSummary(result);
      setReport(result);
    } catch (failure) {
      setError(describeError(failure));
    } finally {
      setApplying(false);
    }
  };

  const groupedChanges = useMemo(() => {
    if (!report) return [];
    const groups = new Map<string, { pageName: string; items: ScriptBlockChange[] }>();
    for (const change of report.changes) {
      const existing = groups.get(change.page_id);
      if (existing) existing.items.push(change);
      else groups.set(change.page_id, { pageName: change.page_name, items: [change] });
    }
    return [...groups.entries()];
  }, [report]);

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="flex max-h-[min(680px,calc(100vh-48px))] flex-col gap-0 p-0 sm:max-w-2xl">
        <DialogHeader className="px-5 pt-5 pb-3">
          <DialogTitle>Proofreader Script</DialogTitle>
          <DialogDescription>
            Export text blocks to edit in Word, Google Docs, LabelPlus, or JSON, then import changes back without losing styles, coordinates, or masks.
          </DialogDescription>
        </DialogHeader>

        <div className="flex items-center gap-3 px-5 pb-3">
          <Segmented<ScriptTab>
            label="Script mode"
            value={tab}
            onChange={(next) => {
              setTab(next);
              setError(undefined);
            }}
            options={[
              { value: "export", label: "Export script", title: "Download a numbered script for proofreading" },
              { value: "import", label: "Import & write-back", title: "Preview and apply edited translations" },
            ]}
          />
        </div>

        {error && <div className="mx-5 mb-3 rounded-control bg-danger-weak px-3 py-2 text-xs text-danger">{error}</div>}

        {tab === "export" ? (
          <>
            <div className="flex flex-col gap-4 px-5 pb-5">
              <div className="flex flex-col gap-1.5">
                <span className="text-xs font-medium text-fg-2">Scope</span>
                <Select<ScopeKey> label="Export scope" value={scope} options={exportScopeOptions} onChange={setScope} />
                <span className="text-xs text-fg-3">
                  {plural(exportTargetPages.length, "page")} · {plural(exportBlockCount, "text block")}
                </span>
              </div>

              <div className="flex flex-col gap-1.5">
                <span className="text-xs font-medium text-fg-2">Format</span>
                <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-3">
                  {(Object.keys(SCRIPT_FORMATS) as ScriptFormat[]).map((key) => {
                    const info = SCRIPT_FORMATS[key];
                    const selected = format === key;
                    return (
                      <button
                        key={key}
                        type="button"
                        onClick={() => setFormat(key)}
                        className={cn(
                          "flex cursor-pointer flex-col gap-1 rounded-control p-2.5 text-left transition-colors duration-[20ms]",
                          selected
                            ? "bg-brand-weak shadow-[inset_0_0_0_1px_var(--brand)]"
                            : "bg-surface-sunk shadow-[inset_0_0_0_1px_var(--border-soft)] hover:bg-hover",
                        )}
                      >
                        <span className="text-xs font-medium text-fg">{info.shortLabel}</span>
                        <span className="text-[11px] leading-4 text-fg-3">{info.detail}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {SCRIPT_FORMATS[format].supportsSource && (
                <label className="flex items-center justify-between gap-3 rounded-control bg-surface-sunk px-3 py-2.5 text-xs">
                  <div className="flex flex-col gap-0.5">
                    <span className="font-medium text-fg">Include original OCR source text</span>
                    <span className="text-fg-3">Shows the source text alongside each editable translation block.</span>
                  </div>
                  <Switch label="Include original OCR source text" checked={includeSource} onChange={setIncludeSource} />
                </label>
              )}
            </div>

            <DialogFooter className="border-t border-line-soft px-5 py-3">
              <Button variant="outline" onClick={onClose}>
                Close
              </Button>
              <Button disabled={exporting || exportTargetPages.length === 0} onClick={() => void handleExport()}>
                {exporting ? <LoaderCircle size={14} className="animate-spin motion-reduce:animate-none" /> : <Download size={14} />}
                Export {SCRIPT_FORMATS[format].shortLabel}
              </Button>
            </DialogFooter>
          </>
        ) : (
          <>
            <div className="flex min-h-0 flex-1 flex-col gap-3 px-5 pb-3">
              <div className="flex items-center gap-3">
                <div className="flex min-w-0 flex-1 flex-col gap-1">
                  <span className="text-xs font-medium text-fg-2">Match against</span>
                  <Select<ScopeKey> label="Import target scope" value={importScope} options={importScopeOptions} onChange={changeImportScope} />
                </div>
                {file && (
                  <div className="flex flex-col gap-1 pt-4">
                    <Button variant="outline" size="sm" onClick={() => fileInput.current?.click()} disabled={loadingPreview || applying}>
                      Choose another file
                    </Button>
                  </div>
                )}
              </div>

              <input
                ref={fileInput}
                type="file"
                accept={SCRIPT_ACCEPT}
                hidden
                onChange={(event) => {
                  chooseFile(event.target.files?.[0] ?? null);
                  event.target.value = "";
                }}
              />

              {!file ? (
                <div
                  role="button"
                  tabIndex={0}
                  onClick={() => fileInput.current?.click()}
                  onKeyDown={(event) => (event.key === "Enter" || event.key === " ") && fileInput.current?.click()}
                  onDragOver={(event) => {
                    if (!event.dataTransfer.types.includes("Files")) return;
                    event.preventDefault();
                    setDragOver(true);
                  }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={(event) => {
                    event.preventDefault();
                    setDragOver(false);
                    chooseFile(event.dataTransfer.files?.[0] ?? null);
                  }}
                  className={cn(
                    "flex h-40 cursor-pointer flex-col items-center justify-center gap-2 rounded-control border border-dashed px-4 text-center transition-colors",
                    dragOver ? "border-brand bg-brand-weak text-fg" : "border-line-strong bg-surface-sunk text-fg-2 hover:bg-hover",
                  )}
                >
                  <Upload size={20} className="text-icon-2" />
                  <div className="text-sm font-medium text-fg">Drop a proofread script here, or click to browse</div>
                  <div className="text-xs text-fg-3">Supports Word (.docx), LabelPlus (.txt), and Urakatsu JSON (.json)</div>
                </div>
              ) : loadingPreview ? (
                <div className="flex h-36 items-center justify-center gap-2 rounded-control bg-surface-sunk text-xs text-fg-2">
                  <LoaderCircle size={16} className="animate-spin text-brand motion-reduce:animate-none" />
                  Analyzing {file.name}…
                </div>
              ) : report ? (
                <div className="flex min-h-0 flex-1 flex-col gap-2.5">
                  {appliedSummary && (
                    <div className="flex items-center gap-2 rounded-control bg-success-weak px-3 py-2 text-xs text-success">
                      <CheckCircle2 size={14} className="shrink-0" />
                      <span>
                        Applied {plural(appliedSummary.changed_blocks, "translation update")} across {plural(appliedSummary.pages_changed, "page")}. Press Ctrl+Z to undo.
                      </span>
                    </div>
                  )}

                  <div className="flex flex-wrap items-center gap-1.5 rounded-control bg-surface-sunk px-3 py-2 text-xs">
                    <span className="truncate font-medium text-fg" title={file.name}>
                      {file.name}
                    </span>
                    <Badge tone="neutral">{SCRIPT_FORMATS[report.format].shortLabel}</Badge>
                    <span className="ml-auto flex flex-wrap items-center gap-1.5">
                      <Badge tone="info">{report.matched_blocks} matched</Badge>
                      <Badge tone={report.changed_blocks > 0 ? "success" : "neutral"}>{report.changed_blocks} changed</Badge>
                      {report.unchanged_blocks > 0 && <Badge tone="neutral">{report.unchanged_blocks} unchanged</Badge>}
                      {report.unmatched_entries > 0 && <Badge tone="warning">{report.unmatched_entries} unmatched</Badge>}
                    </span>
                  </div>

                  <ScrollArea className="min-h-0 flex-1 rounded-control border border-line-soft bg-surface-sunk" viewportClassName="max-h-72 p-2.5">
                    <div className="flex flex-col gap-3">
                      {groupedChanges.length === 0 && report.unmatched.length === 0 && (
                        <div className="py-6 text-center text-xs text-fg-3">
                          All {plural(report.matched_blocks, "matched block")} already match this script — nothing to update.
                        </div>
                      )}

                      {groupedChanges.map(([pageId, group]) => (
                        <div key={pageId} className="flex flex-col gap-1.5">
                          <div className="flex items-center justify-between text-xs font-medium text-fg-2">
                            <span className="truncate">{group.pageName}</span>
                            <span className="tabular-nums text-fg-3">{plural(group.items.length, "change")}</span>
                          </div>
                          {group.items.map((item) => (
                            <div
                              key={`${item.page_id}:${item.layer_id}`}
                              className="flex flex-col gap-1 rounded-control bg-surface px-2.5 py-2 text-xs shadow-[inset_0_0_0_1px_var(--border-soft)]"
                            >
                              <div className="flex items-center gap-2">
                                <span className="rounded bg-surface-fill px-1.5 py-0.5 font-mono text-[11px] tabular-nums text-fg-2">#{item.block_index}</span>
                                {item.source_text && (
                                  <span className="truncate text-fg-3" title={item.source_text}>
                                    {item.source_text}
                                  </span>
                                )}
                              </div>
                              {item.before && (
                                <div className="whitespace-pre-wrap text-fg-3 line-through">{item.before}</div>
                              )}
                              <div className="whitespace-pre-wrap font-medium text-fg">
                                {item.after || <span className="italic text-fg-3">(cleared)</span>}
                              </div>
                            </div>
                          ))}
                        </div>
                      ))}

                      {report.unmatched.length > 0 && (
                        <div className="flex flex-col gap-1.5">
                          <div className="flex items-center gap-1.5 text-xs font-medium text-warning">
                            <AlertTriangle size={13} />
                            <span>
                              Unmatched / skipped ({report.unmatched.length}) — existing blocks will not be overwritten
                            </span>
                          </div>
                          {report.unmatched.map((entry, idx) => (
                            <div
                              key={idx}
                              className="flex flex-col gap-0.5 rounded-control bg-surface px-2.5 py-1.5 text-xs shadow-[inset_0_0_0_1px_var(--border-soft)]"
                            >
                              <div className="flex items-center gap-2 text-fg-2">
                                <span className="font-medium">{entry.page_name || "Unknown page"}</span>
                                {entry.block_index != null && <span className="font-mono text-[11px] text-fg-3">#{entry.block_index}</span>}
                                <span className="ml-auto text-[11px] text-warning">{entry.reason}</span>
                              </div>
                              {entry.translation && <div className="truncate text-fg-3">{entry.translation}</div>}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </ScrollArea>
                </div>
              ) : null}
            </div>

            <DialogFooter className="border-t border-line-soft px-5 py-3">
              <Button variant="outline" onClick={onClose}>
                {appliedSummary ? "Done" : "Cancel"}
              </Button>
              {!appliedSummary && (
                <Button
                  disabled={busy || loadingPreview || applying || !report || report.changed_blocks === 0}
                  onClick={() => void handleApply()}
                  title={busy ? "Wait for the running pipeline job to finish before importing" : undefined}
                >
                  {applying && <LoaderCircle size={14} className="animate-spin motion-reduce:animate-none" />}
                  {report ? `Apply ${plural(report.changed_blocks, "change")}` : "Apply changes"}
                </Button>
              )}
            </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  );
}
