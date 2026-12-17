import {
  BookOpen,
  Boxes,
  Bot,
  Check,
  ChevronLeft,
  ChevronDown,
  ChevronRight,
  Eye,
  EyeOff,
  FileImage,
  GalleryVertical,
  Layers,
  LoaderCircle,
  Monitor,
  Moon,
  Play,
  Redo2,
  Settings,
  Square,
  Sun,
  Undo2,
} from "lucide-react";
import { useMemo, useState, type ReactNode } from "react";

import { Button } from "@/components/ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuGroup, DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { describeError, exportChapters, exportPage, exportPagePsd, exportPages, IMAGE_FORMATS, saveBlob, type ChapterFormat, type ImageFormat } from "../api/client";
import { exportScript, SCRIPT_FORMATS, type ScriptFormat } from "../api/scripts";
import { openScriptDialog } from "./ScriptDialog";
import { Input } from "@/components/ui/input";
import { cn } from "cn";
import type { Config, TranslationModel } from "../gen/urakatsu/v1/urakatsu_pb";
import { STAGES, chapterOf, currentPage, selectedChapters, selectedPages, useWorkspacePick, type RunScope, type RunStage, type StageName, type Theme, type ViewMode } from "../state/workspace";
import { Popover, Tooltip } from "./primitives";
import { Segmented } from "./ui";
import { ScrollArea } from "@/components/ui/scroll-area";
import { features } from "../edition";

export const STAGE_LABEL: Record<StageName, string> = {
  detection: "Detection",
  ocr: "OCR",
  translation: "Translation",
  inpainting: "Inpainting",
};

const STAGE_DETAIL: Record<StageName, string> = {
  detection: "Find text, balloons and panels",
  ocr: "Read the source text",
  translation: "Translate every text block",
  inpainting: "Remove the original lettering",
};

const SCOPE_LABEL: Record<RunScope, string> = {
  page: "Current page",
  chapter: "Current chapter",
  project: "Entire project",
};

const popupItem =
  "flex min-h-[30px] w-full cursor-default items-center gap-2 rounded-control bg-transparent px-2 py-0.5 text-left text-fg transition-colors duration-[20ms] ease-in outline-none select-none hover:bg-hover focus-visible:bg-hover data-[highlighted]:bg-hover [&_svg]:shrink-0";

export function CommandBar() {
  const ws = useWorkspacePick("project", "pageId", "view", "showBlocks", "showRegions", "adjustingCuts");
  const page = currentPage(ws);
  const chapter = chapterOf(ws, ws.pageId);
  const project = ws.project!;
  const webtoon = project.format?.kind === "webtoon";
  const hasLayers = !!page && page.rasterLayers.length > 0;

  return (
    <header className="flex h-12 items-center gap-2 py-0 pr-2 pl-3 shadow-[inset_0_-1px_0_var(--border-soft)]" data-titlebar>
      <nav className="flex min-w-0 flex-1 items-center gap-1.5 text-fg-2 [&_svg]:shrink-0 [&_svg]:text-icon-2" aria-label="Location">
        {chapter && page && webtoon ? (
          <>
            <GalleryVertical size={14} />
            <span className="truncate font-medium text-fg">{chapter.name}</span>
            <span className="flex-none rounded-pill bg-surface-fill px-1.5 py-0.5 text-[11px] tabular-nums text-fg-3">
              {ws.adjustingCuts ? "Adjusting cuts" : `Strip · ${chapter.pageIds.length} ${chapter.pageIds.length === 1 ? "slice" : "slices"}`}
            </span>
          </>
        ) : chapter && page ? (
          <>
            <BookOpen size={14} />
            <span className="truncate">{chapter.name}</span>
            <ChevronRight size={14} />
            <FileImage size={14} />
            <span className="truncate text-fg">{page.name}</span>
          </>
        ) : (
          <span className="truncate text-fg">{project.name}</span>
        )}
      </nav>

      {page && (
        <>
          <Segmented<ViewMode>
            label="View"
            value={ws.view}
            onChange={ws.setView}
            options={[
              { value: "source", label: "Source", title: "Original page (1)" },
              { value: "cleanup", label: "Layers", title: hasLayers ? "Page with cleanup and paint layers (2)" : "Page with your layers (2)" },
              { value: "render", label: "Rendered", title: "Typeset result (3)" },
            ]}
          />
          <div className="flex items-center gap-0.5">
            <Tooltip content={ws.showBlocks ? "Hide text frames" : "Show text frames"} side="bottom">
              <Button variant="ghost" size="icon-sm" aria-pressed={ws.showBlocks} aria-label="Text frames" onClick={() => ws.toggleOverlay("blocks")}>
                {ws.showBlocks ? <Eye size={16} /> : <EyeOff size={16} />}
              </Button>
            </Tooltip>
            <Tooltip content={ws.showRegions ? "Hide balloons, panels and censor bars" : "Show balloons, panels and censor bars"} side="bottom">
              <Button variant="ghost" size="icon-sm" aria-pressed={ws.showRegions} aria-label="Balloons, panels and censor bars" onClick={() => ws.toggleOverlay("regions")}>
                <Layers size={16} />
              </Button>
            </Tooltip>
            <span className="mx-0.5 h-[18px] w-px bg-line-soft" />
            <Tooltip content="Undo (Ctrl+Z)" side="bottom">
              <Button variant="ghost" size="icon-sm" onClick={() => void ws.undo()} disabled={!project.canUndo} aria-label="Undo">
                <Undo2 size={16} />
              </Button>
            </Tooltip>
            <Tooltip content="Redo (Ctrl+Shift+Z)" side="bottom">
              <Button variant="ghost" size="icon-sm" onClick={() => void ws.redo()} disabled={!project.canRedo} aria-label="Redo">
                <Redo2 size={16} />
              </Button>
            </Tooltip>
          </div>
        </>
      )}

      <InferenceControl />
    </header>
  );
}


function ExportMenu({ variant }: { variant: "default" | "outline" }) {
  const ws = useWorkspacePick("project", "pageId", "pageSelection", "chapterSelection");
  const page = currentPage(ws);
  const chapter = chapterOf(ws, ws.pageId);
  const picked = selectedChapters(ws).filter((c) => c.pageIds.length > 0);
  const group = picked.length ? picked : chapter && chapter.pageIds.length > 0 ? [chapter] : [];
  const webtoon = ws.project?.format?.kind === "webtoon";
  const pages = selectedPages(ws);
  const [exporting, setExporting] = useState(false);

  const save = async (task: () => Promise<void>) => {
    setExporting(true);
    try {
      await task();
    } catch (error) {
      ws.reportError(describeError(error));
    } finally {
      setExporting(false);
    }
  };
  const exportAs = (format: ChapterFormat, image: ImageFormat = "png") =>
    save(async () => {
      const { blob, filename } = await exportChapters(ws.project!.id, group.map((c) => c.id), format, image);
      saveBlob(blob, filename);
    });
  const exportPicked = (format: ChapterFormat, image: ImageFormat = "png") =>
    save(async () => {
      const { blob, filename } = await exportPages(ws.project!.id, pages, format, image);
      saveBlob(blob, filename);
    });
  const exportScriptAs = (format: ScriptFormat) =>
    save(async () => {
      const options =
        pages.length > 1
          ? { format, pageIds: pages }
          : group.length > 0
            ? { format, chapterIds: group.map((c) => c.id) }
            : page
              ? { format, pageIds: [page.id] }
              : { format };
      const { blob, filename } = await exportScript(ws.project!.id, options);
      saveBlob(blob, filename);
    });
  const scriptScopeLabel =
    pages.length > 1
      ? `Script · ${pages.length} selected pages`
      : group.length > 1
        ? `Script · ${group.length} selected chapters`
        : group.length === 1
          ? `Script · ${group[0].name}`
          : "Script";

  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        render={
          <Button
            variant={variant}
            size="sm"
            className={cn(
              "w-5 rounded-l-none px-0",
              variant === "default" ? "shadow-[inset_1px_0_0_color-mix(in_oklab,var(--on-brand)_30%,transparent)]" : "-ml-px",
            )}
            disabled={!page || exporting}
            aria-label={exporting ? "Exporting" : "Export"}
            title={exporting ? "Exporting" : "Export the translated page or chapter"}
          >
            {exporting ? <LoaderCircle size={12} className="animate-spin motion-reduce:animate-none" /> : <ChevronDown size={12} />}
          </Button>
        }
      />
      <DropdownMenuContent align="end" className="max-h-[min(var(--available-height,640px),640px)] w-60">
        {pages.length > 1 ? (
          <DropdownMenuGroup>
            <DropdownMenuLabel className="truncate">Export {pages.length} selected pages</DropdownMenuLabel>
            <DropdownMenuItem onClick={() => void exportPicked("zip")}>Images (.zip)</DropdownMenuItem>
            <DropdownMenuItem onClick={() => void exportPicked("zip", "avif")}>AVIF images (.zip)</DropdownMenuItem>
            <DropdownMenuItem onClick={() => void exportPicked("zip", "jxl")}>JPEG XL images (.zip)</DropdownMenuItem>
            <DropdownMenuItem onClick={() => void exportPicked("cbz")}>Comic book (.cbz)</DropdownMenuItem>
            {webtoon && <DropdownMenuItem onClick={() => void exportPicked("strip")}>Long strip (.png)</DropdownMenuItem>}
            <DropdownMenuItem onClick={() => void exportPicked("psd")}>Photoshop layers (.psd in a .zip)</DropdownMenuItem>
          </DropdownMenuGroup>
        ) : page && (
          <DropdownMenuGroup>
            <DropdownMenuLabel className="truncate">Export page · {page.name}</DropdownMenuLabel>
            {(Object.keys(IMAGE_FORMATS) as ImageFormat[]).map((image) => (
              <DropdownMenuItem key={image} onClick={() => void save(() => exportPage(ws.project!.id, page, image))}>
                Image (.{IMAGE_FORMATS[image].extension})
              </DropdownMenuItem>
            ))}
            <DropdownMenuItem onClick={() => void save(() => exportPagePsd(ws.project!.id, page))}>Photoshop layers (.psd)</DropdownMenuItem>
          </DropdownMenuGroup>
        )}
        {group.length > 0 && (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuGroup>
              <DropdownMenuLabel className="truncate" title={group.map((c) => c.name).join("\n")}>
                {group.length > 1 ? `Export ${group.length} selected chapters · one .zip` : `Export chapter · ${group[0].name}`}
              </DropdownMenuLabel>
              <DropdownMenuItem onClick={() => void exportAs("zip", "avif")}>{group.length > 1 ? "Folders of AVIF images" : "AVIF images (.zip)"}</DropdownMenuItem>
              <DropdownMenuItem onClick={() => void exportAs("zip", "jxl")}>{group.length > 1 ? "Folders of JPEG XL images" : "JPEG XL images (.zip)"}</DropdownMenuItem>
              <DropdownMenuItem onClick={() => void exportAs("cbz")}>{group.length > 1 ? "Comic books (.cbz)" : "Comic book (.cbz)"}</DropdownMenuItem>
              <DropdownMenuItem onClick={() => void exportAs("zip")}>{group.length > 1 ? "Folders of images" : "Images (.zip)"}</DropdownMenuItem>
              {webtoon && <DropdownMenuItem onClick={() => void exportAs("strip")}>{group.length > 1 ? "Long strips (.png)" : "Long strip (.png)"}</DropdownMenuItem>}
              <DropdownMenuItem onClick={() => void exportAs("psd")}>Photoshop layers (.psd in a .zip)</DropdownMenuItem>
            </DropdownMenuGroup>
          </>
        )}
        <DropdownMenuSeparator />
        <DropdownMenuGroup>
          <DropdownMenuLabel className="truncate">{scriptScopeLabel}</DropdownMenuLabel>
          {(Object.keys(SCRIPT_FORMATS) as ScriptFormat[]).map((fmt) => (
            <DropdownMenuItem key={fmt} onClick={() => void exportScriptAs(fmt)}>
              {SCRIPT_FORMATS[fmt].label}
            </DropdownMenuItem>
          ))}
          <DropdownMenuItem
            onClick={() =>
              openScriptDialog({
                tab: "import",
                chapterId: group.length === 1 ? group[0].id : undefined,
                pageIds: pages.length > 1 ? pages : undefined,
              })
            }
          >
            Import proofread script…
          </DropdownMenuItem>
        </DropdownMenuGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

type View = "root" | "model" | "scope" | "stages";

function InferenceControl() {
  const ws = useWorkspacePick("project", "pageId", "pageSelection", "chapterSelection", "config", "job", "runScope", "runStages", "translationModels");
  const [open, setOpen] = useState(false);
  const [view, setView] = useState<View>("root");
  const running = ws.job?.status === "running";
  const config = ws.config;
  const translation = config?.translation;
  const selected = ws.translationModels.find((m) => m.provider === translation?.provider && m.model === translation?.model);
  const modelName = selected?.name || translation?.model || "No model";
  const progress = ws.job && ws.job.total ? Math.round((ws.job.completed / ws.job.total) * 100) : 0;

  const chapters = selectedChapters(ws);
  const chapterPages = chapters.reduce((sum, c) => sum + c.pageIds.length, 0);
  const picked = selectedPages(ws).length;
  const scope = chapters.length ? "chapters" : picked > 1 ? "selection" : ws.runScope;
  const chaptersLabel = `${chapters.length} chapter${chapters.length === 1 ? "" : "s"}`;
  const run = () => {
    const stages = STAGES.filter((s) => ws.runStages.includes(s));
    if (stages.length === STAGES.length) void ws.run({ kind: "full", scope });
    else if (stages.length === 1) void ws.run({ kind: "only", stage: stages[0], scope });
    else void ws.run({ kind: "stages", stages, scope });
  };

  const censorship = config?.censorship || "off";
  const colorization = config?.colorization || "off";
  const lettering = config?.lettering || "off";
  const runAlone = (stage: RunStage) => {
    setOpen(false);
    void ws.run({ kind: "only", stage, scope });
  };

  const toggleStage = (stage: StageName) => {
    const has = ws.runStages.includes(stage);
    if (has && ws.runStages.length === 1) return;
    ws.setRunStages(has ? ws.runStages.filter((s) => s !== stage) : STAGES.filter((s) => s === stage || ws.runStages.includes(s)));
  };

  const chooseModel = (model: TranslationModel) => {
    if (!config || !translation) return;
    void ws.saveConfig({
      ...config,
      translation: {
        ...translation,
        provider: model.provider,
        model: model.model,
        quantization: model.quantizations[0]?.id ?? "",
        vision: model.vision,
        reasoning: model.reasoning,
      },
    } as Config);
    setView("root");
  };

  const stagesLabel = ws.runStages.length === STAGES.length ? "All stages" : ws.runStages.length === 1 ? STAGE_LABEL[ws.runStages[0]] : `${ws.runStages.length} stages`;

  return (
    <div className="ml-1 flex items-center gap-1">
      {running && (
        <div
          className="relative h-1 w-24 overflow-hidden rounded-full bg-surface-fill"
          role="progressbar"
          aria-label="Run progress"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={progress}
        >
          <span
            className="absolute inset-y-0 left-0 rounded-[inherit] bg-brand transition-[width] duration-200 ease-settle"
            style={{ width: `${progress}%` }}
          />
        </div>
      )}
      <Popover
        open={open}
        onOpenChange={(next) => {
          setOpen(next);
          if (!next) setView("root");
        }}
        align="end"
        className="w-80 p-0.5"
        trigger={
          <Button variant="outline" size="sm" aria-label="Run settings" className="group/model max-w-60 font-normal">
            <Bot size={14} />
            <span className="truncate">{modelName}</span>
            <ChevronRight size={14} className="rotate-90 transition-transform duration-150 ease-settle group-data-[popup-open]/model:-rotate-90" />
          </Button>
        }
      >
        {view === "root" && (
          <div className="flex flex-col">
            <SelectorRow label="Model" value={modelName} onClick={() => setView("model")} />
            <SelectorRow
              label="Scope"
              value={chapters.length ? `${chaptersLabel} selected` : picked > 1 ? `${picked} selected pages` : SCOPE_LABEL[ws.runScope]}
              onClick={() => setView("scope")}
            />
            <SelectorRow label="Stages" value={stagesLabel} onClick={() => setView("stages")} />
            <hr />
            <button
              className={popupItem}
              onClick={() => {
                setOpen(false);
                ws.setSettingsOpen(true);
              }}
            >
              <Settings size={14} className="text-icon-2" /> Settings
            </button>
            {features.models && (
              <button
                className={popupItem}
                onClick={() => {
                  setOpen(false);
                  ws.setModelsOpen(true);
                }}
              >
                <Boxes size={14} className="text-icon-2" /> Find more models
              </button>
            )}
          </div>
        )}
        {view === "model" && (
          <SelectorPanel title="Model" onBack={() => setView("root")}>
            <ModelList current={selected} onChoose={chooseModel} />
          </SelectorPanel>
        )}
        {view === "scope" && (
          <SelectorPanel title="Scope" onBack={() => setView("root")}>
            {(chapters.length > 0 || picked > 1) && (
              <p className="px-2 pt-1 pb-1.5 text-xs leading-4 text-fg-2">
                {chapters.length ? `${chaptersLabel} (${chapterPages} pages) are` : `${picked} pages are`} selected in the sidebar, so Run uses them. Clear the
                selection to use a scope below.
              </p>
            )}
            {(Object.keys(SCOPE_LABEL) as RunScope[]).map((scope) => (
              <SelectorOption
                key={scope}
                label={SCOPE_LABEL[scope]}
                detail={
                  scope === "page" ? "Only the page on the canvas" : scope === "chapter" ? `Every page in ${chapterOf(ws, ws.pageId)?.name ?? "this chapter"}` : `All ${ws.project?.pages.length ?? 0} pages`
                }
                selected={ws.runScope === scope}
                onClick={() => {
                  ws.setRunScope(scope);
                  setView("root");
                }}
              />
            ))}
          </SelectorPanel>
        )}
        {view === "stages" && (
          <SelectorPanel title="Pipeline stages" onBack={() => setView("root")}>
            {STAGES.map((stage) => (
              <SelectorOption key={stage} label={STAGE_LABEL[stage]} detail={STAGE_DETAIL[stage]} selected={ws.runStages.includes(stage)} onClick={() => toggleStage(stage)} />
            ))}
            {lettering !== "off" && (
              <>
                <hr />
                <SelectorOption label="Run Lettering" detail="Match each text's style to the original's lettering" selected={false} onClick={() => runAlone("lettering")} />
              </>
            )}
            {censorship !== "off" && (
              <>
                <hr />
                <SelectorOption label="Run Censor detection" detail="Mark censor bars for review" selected={false} onClick={() => runAlone("censor_detection")} />
                <SelectorOption label="Run Decensor" detail="Reconstruct the marked bars" selected={false} onClick={() => runAlone("decensor")} />
              </>
            )}
            {colorization !== "off" && (
              <>
                <hr />
                <SelectorOption label="Run Colorization" detail="Paint black-and-white pages in color" selected={false} onClick={() => runAlone("colorization")} />
              </>
            )}
          </SelectorPanel>
        )}
      </Popover>
      <div className="flex">
        {running ? (
          <Button variant="outline" size="sm" className="min-w-18 rounded-r-none" onClick={() => void ws.stop()}>
            <Square size={12} /> Stop
          </Button>
        ) : (
          <Button
            size="sm"
            className="min-w-18 rounded-r-none"
            disabled={!ws.pageId || (chapters.length > 0 && chapterPages === 0)}
            onClick={run}
            title={chapters.length ? `Run on the ${chapterPages} pages of the selected ${chaptersLabel}` : picked > 1 ? `Run on the ${picked} selected pages` : undefined}
          >
            <Play size={14} /> {chapters.length ? `Run ${chaptersLabel}` : picked > 1 ? `Run ${picked} pages` : "Run"}
          </Button>
        )}
        <ExportMenu variant={running ? "outline" : "default"} />
      </div>
    </div>
  );
}

function ModelList({ current, onChoose }: { current?: TranslationModel; onChoose: (model: TranslationModel) => void }) {
  const ws = useWorkspacePick("translationModels");
  const [query, setQuery] = useState("");
  const groups = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const map = new Map<string, TranslationModel[]>();
    for (const model of ws.translationModels) {
      if (needle && !`${model.name} ${model.model} ${model.providerName}`.toLowerCase().includes(needle)) continue;
      map.set(model.providerName || model.provider, [...(map.get(model.providerName || model.provider) ?? []), model]);
    }
    return [...map.entries()];
  }, [ws.translationModels, query]);
  return (
    <>
      <Input
        className="mx-0.5 mt-0.5 mb-1 h-7 w-[calc(100%-4px)] focus:shadow-focus"
        placeholder="Filter models"
        aria-label="Filter models"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        autoFocus
      />
      <ScrollArea viewportClassName="max-h-80">
        {groups.length === 0 && <p className="p-2 text-xs tracking-[0.005em] text-fg-2">No models match.</p>}
        {groups.map(([provider, models]) => (
          <div key={provider}>
            <div className="px-2 pt-2 pb-1 text-xs text-fg-3">{provider}</div>
            {models.map((model) => (
              <SelectorOption
                key={`${model.provider}:${model.model}`}
                label={model.name || model.model}
                detail={[model.vision && "Vision", model.reasoning && "Reasoning"].filter(Boolean).join(" · ") || undefined}
                selected={current?.provider === model.provider && current?.model === model.model}
                onClick={() => onChoose(model)}
              />
            ))}
          </div>
        ))}
      </ScrollArea>
    </>
  );
}

function SelectorRow({ label, value, onClick }: { label: string; value: string; onClick: () => void }) {
  return (
    <button className={popupItem} onClick={onClick}>
      <span className="text-fg-2">{label}</span>
      <span className="min-w-0 flex-1 truncate text-right">{value}</span>
      <ChevronRight size={14} className="text-icon-2" />
    </button>
  );
}

function SelectorPanel({ title, onBack, children }: { title: string; onBack: () => void; children: ReactNode }) {
  return (
    <div className="flex flex-col">
      <button className={cn(popupItem, "font-medium")} onClick={onBack}>
        <ChevronLeft size={14} className="text-icon-2" /> {title}
      </button>
      <hr />
      {children}
    </div>
  );
}

function SelectorOption({ label, detail, selected, onClick }: { label: string; detail?: string; selected: boolean; onClick: () => void }) {
  return (
    <button className={popupItem} aria-pressed={selected} onClick={onClick}>
      <span className="flex min-w-0 flex-1 flex-col py-0.5">
        <span>{label}</span>
        {detail && <span className="text-[12px] whitespace-normal text-fg-3">{detail}</span>}
      </span>
      {selected && <Check size={14} className="cursor-pointer text-brand" />}
    </button>
  );
}

export function ThemeSwitch({ value, onChange }: { value: Theme; onChange: (theme: Theme) => void }) {
  return (
    <Segmented<Theme>
      label="Theme"
      value={value}
      onChange={onChange}
      options={[
        { value: "light", label: <Sun size={14} />, title: "Light" },
        { value: "dark", label: <Moon size={14} />, title: "Dark" },
        { value: "system", label: <Monitor size={14} />, title: "Match system" },
      ]}
    />
  );
}
