// Right panel: Properties (Type + Layers) and Activity, plus the Agent chat.

import {
  Activity as ActivityIcon,
  AlignCenter,
  AlignLeft,
  AlignRight,
  ArrowDown,
  ArrowUp,
  Brush,
  ChevronDown,
  Eye,
  MessageCircle,
  Move3d,
  EyeOff,
  Image as ImageIcon,
  ImagePlus,
  Layers3,
  Lock,
  Plus,
  Sparkles,
  SlidersHorizontal,
  Trash2,
  Type,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";

import { cn } from "cn";

import type { RasterLayer, TextBlock, Typography } from "../gen/urakatsu/v1/urakatsu_pb";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { currentBlock, currentPage, useWorkspace } from "../state/workspace";
import { ActivityPanel } from "./ActivityTrace";
import { AgentPanel } from "./AgentPanel";
import { ColorWell, NumberField, RadioMenu, Select, Slider, Tooltip, type Option } from "./primitives";
import { COMMON_STYLES, STYLES as LETTERING_STYLES, blockFace, styleLabel, useStyles } from "../lettering";
import { IMAGE_ACCEPT } from "../api/imports";
import { setFontPreview } from "../fontPreview";
import { useTextLayout } from "../textLayout";
import { FontPicker, useDefaultFont } from "./FontPicker";
import { GradientField } from "./GradientField";
import { RichTextField } from "./RichTextField";
import { DEFAULT_TYPOGRAPHY, MAX_LEADING, MAX_TRACKING, MIN_LEADING, MIN_TRACKING, TRACKING_STEP, typographyFields } from "../typography";
import { Badge } from "./ui";
import { ScrollArea } from "@/components/ui/scroll-area";
import { TitleBarInset } from "./WindowControls";
import { features } from "../edition";
import { format } from "../shortcuts";
import { WARP_STYLES } from "../warp";

const PANEL_TAB = "inline-flex h-[30px] flex-1 cursor-pointer items-center justify-center gap-1 rounded-control text-fg-2 transition-colors duration-[20ms] ease-in focus-visible:outline-none focus-visible:shadow-focus";
const TAB_LABEL = "in-data-[shell=windows]:@max-[26rem]:sr-only";
const panelTab = (active: boolean) => cn(PANEL_TAB, active ? "bg-surface font-medium text-fg shadow-raised" : "hover:bg-hover hover:text-fg");

export function RightPanel() {
  const ws = useWorkspace();
  const [tab, setTab] = useState<"properties" | "activity" | "agent">("properties");
  useEffect(() => {
    if (ws.job?.status === "running") setTab((current) => (current === "agent" ? current : "activity"));
  }, [ws.job?.status]);
  return (
    <aside className="flex min-h-0 flex-1 flex-col bg-surface-sunk shadow-[inset_1px_0_0_var(--border-soft)] max-md:bg-transparent max-md:shadow-none">
      <div className="@container flex h-12 items-center gap-0.5 px-2 shadow-[inset_0_-1px_0_var(--border-soft)]" role="tablist" data-titlebar>
        <button role="tab" aria-selected={tab === "properties"} className={panelTab(tab === "properties")} title="Properties" onClick={() => setTab("properties")}>
          <SlidersHorizontal size={14} /> <span className={TAB_LABEL}>Properties</span>
        </button>
        <button role="tab" aria-selected={tab === "activity"} className={panelTab(tab === "activity")} title="Activity" onClick={() => setTab("activity")}>
          <ActivityIcon size={14} /> <span className={TAB_LABEL}>Activity</span>{" "}
          {ws.job?.status === "running" && <span className="size-1.5 animate-[soft-pulse_1s_ease-in-out_infinite_alternate] rounded-full bg-brand" aria-label="Running" />}
        </button>
        {features.agent && (
          <button role="tab" aria-selected={tab === "agent"} className={panelTab(tab === "agent")} title="Agent" onClick={() => setTab("agent")}>
            <Sparkles size={14} /> <span className={TAB_LABEL}>Agent</span>
          </button>
        )}
        <span aria-hidden className="flex-1" />
        <TitleBarInset side="right" />
      </div>
      {tab === "properties" ? (
        <div className="flex min-h-0 flex-1 flex-col">
          <header className="flex h-[34px] flex-none items-center gap-1 px-3 shadow-[inset_0_-1px_0_var(--border-soft)]">
            <Type size={14} className="text-brand" />
            <h2 className="text-xs font-semibold">Type</h2>
          </header>
          <TypeInspector />
          <LayersInspector />
        </div>
      ) : tab === "agent" ? (
        <AgentPanel />
      ) : (
        <ScrollArea className="flex-1" contentClassName="p-4">
          <ActivityPanel />
        </ScrollArea>
      )}
    </aside>
  );
}

// ---- type ------------------------------------------------------------------------------------

const WEIGHTS: Option[] = [100, 200, 300, 400, 500, 600, 700, 800, 900].map((w) => ({ value: String(w), label: String(w) }));
const STYLES: Option[] = [
  { value: "normal", label: "Regular" },
  { value: "italic", label: "Italic" },
  { value: "oblique", label: "Oblique" },
];
const DIRECTIONS: Option[] = [
  { value: "auto", label: "Auto" },
  { value: "Horizontal", label: "Horizontal" },
  { value: "Vertical", label: "Vertical" },
];
const SIZE_PRESETS = [8, 9, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 48, 64, 72, 96];

const rgb = (value?: string) => (value && value.length >= 7 ? value.slice(0, 7) : null);
const alpha = (value?: string) => (value && value.length === 9 ? parseInt(value.slice(7), 16) : 255);

function TypeInspector() {
  const ws = useWorkspace();
  const block = currentBlock(ws);
  const disabled = !block;
  const typography = block?.typography ?? DEFAULT_TYPOGRAPHY;
  // Only the properties named here merge into the layer's style, so a guess the pipeline made
  // (a vertical writing mode for vertical Japanese) never becomes the user's choice by accident.
  const apply = (patch: Partial<Typography>) => {
    if (!block) return Promise.resolve();
    return ws.updateBlock(block.layerId, { typography: { ...typography, ...patch } as Typography, typographyFields: typographyFields(patch) });
  };
  const defaultFont = useDefaultFont();
  // The size auto-fit chose, so stepping it starts from what is on the page.
  const layouts = useTextLayout(ws.project?.id, currentPage(ws));
  const fitted = block && typography.autoFit ? layouts?.[block.layerId]?.font_size : undefined;
  const size = typography.autoFit ? (fitted ? Math.round(fitted * 2) / 2 : null) : (typography.size ?? null);
  // The block's lettering style: the one chosen for it, else the one matched from the original.
  // It sets the font, weight and slant wherever the block sets none.
  const face = blockFace(useStyles(), block);
  const matched = block?.letteringStyle ?? "";
  const letteringOptions: Option[] = [
    { value: "", label: matched ? `Matched: ${styleLabel(matched)}` : "None" },
    ...COMMON_STYLES.map((style) => ({ value: style, label: styleLabel(style) })),
    ...LETTERING_STYLES.filter((style) => !COMMON_STYLES.includes(style)).map((style) => ({ value: style as string, label: styleLabel(style) })),
  ];
  // A pipeline-made style's writing mode is only a hint the renderer ignores for horizontal
  // scripts, so it shows as Auto until the user picks one.
  const writingMode = typography.authored ? typography.writingMode : "";
  const vertical = writingMode === "Vertical";
  const alignment = typography.alignment || (vertical ? "Start" : "Center");
  const strokeOn = (typography.strokeWidth ?? 0) > 0 && alpha(typography.strokeColor) > 0;

  return (
    <section className="flex flex-none flex-col gap-2 px-3 pt-2 pb-3 shadow-[inset_0_-1px_0_var(--border-soft)] aria-disabled:opacity-[0.55]" aria-disabled={disabled}>
      <InspectorField label="Lettering style">
        <Select size="sm" label="Lettering style" disabled={disabled} value={typography.style || ""} options={letteringOptions} onChange={(style) => apply({ style })} />
      </InspectorField>
      <div className="grid min-w-0 grid-cols-[minmax(0,1fr)_40px_52px] gap-1">
        <InspectorField label="Font">
          <FontPicker
            value={typography.preferredFont}
            disabled={disabled}
            defaultFont={face.family || defaultFont}
            onChange={(preferredFont) => void apply({ preferredFont }).finally(() => setFontPreview(null))}
            onPreview={(font) => setFontPreview(font === null || !block ? null : { blockId: block.layerId, font })}
          />
        </InspectorField>
        <InspectorField label="Color">
          <ColorWell size="sm" label="Text color" disabled={disabled} value={rgb(typography.color) ?? "#000000"} onChange={(color) => color && apply({ color: `${color}ff` })} />
        </InspectorField>
        <InspectorField label="Gradient">
          <GradientField label="Text gradient" disabled={disabled} value={typography.fillGradient} startColor={`${rgb(typography.color) ?? "#000000"}ff`} onChange={(fillGradient) => apply({ fillGradient })} />
        </InspectorField>
      </div>
      <div className="grid min-w-0 grid-cols-[minmax(0,1fr)_72px_84px] gap-1">
        <InspectorField label={typography.autoFit ? "Size (auto)" : "Size"}>
          <NumberField
            label="Font size"
            stepper={false}
            disabled={disabled}
            value={size}
            placeholder="Auto"
            min={0.5}
            max={300}
            step={0.5}
            onCommit={(next) => {
              // Leaving the field as it was keeps the text fitting its box; emptying it goes back to that.
              if (next === size) return;
              void (next === null ? apply({ autoFit: true }) : apply({ size: next, autoFit: false }));
            }}
            suffix={
              <RadioMenu
                value={typography.autoFit ? "auto" : String(typography.size ?? "")}
                options={[{ value: "auto", label: "Auto" }, ...SIZE_PRESETS.map((size) => ({ value: String(size), label: String(size) }))]}
                onChange={(choice) => (choice === "auto" ? apply({ autoFit: true }) : apply({ size: Number(choice), autoFit: false }))}
                trigger={
                  <button
                    type="button"
                    className="grid w-6 flex-none cursor-default place-items-center text-icon-2 shadow-[inset_1px_0_0_var(--border)] transition-colors duration-[20ms] ease-in hover:bg-hover hover:text-icon disabled:pointer-events-none disabled:opacity-[0.35]"
                    aria-label="Choose font size"
                    disabled={disabled}
                  >
                    <ChevronDown size={12} />
                  </button>
                }
              />
            }
          />
        </InspectorField>
        <InspectorField label="Weight">
          <Select size="sm" label="Font weight" disabled={disabled} value={String(typography.fontWeight ?? face.weight ?? 400)} options={WEIGHTS} onChange={(w) => apply({ fontWeight: Number(w) })} />
        </InspectorField>
        <InspectorField label="Style">
          <Select size="sm" label="Font style" disabled={disabled} value={typography.fontStyle || (face.italic ? "italic" : "normal")} options={STYLES} onChange={(fontStyle) => apply({ fontStyle })} />
        </InspectorField>
      </div>
      <div className="grid min-w-0 grid-cols-2 gap-1">
        <InspectorField label="Alignment">
          <div className="grid h-[26px] grid-cols-[repeat(3,1fr)] rounded-control bg-surface p-0.5 shadow-[inset_0_0_0_1px_var(--border)]" role="group" aria-label="Alignment">
            {(
              [
                ["Start", AlignLeft, vertical ? "Align top" : "Align left"],
                ["Center", AlignCenter, vertical ? "Align middle" : "Align center"],
                ["End", AlignRight, vertical ? "Align bottom" : "Align right"],
              ] as const
            ).map(([value, Icon, label]) => (
              <button
                key={value}
                type="button"
                aria-label={label}
                aria-pressed={alignment === value}
                disabled={disabled}
                className={cn(
                  "grid place-items-center rounded-[4px] transition-colors duration-[20ms] ease-in focus-visible:outline-none focus-visible:shadow-focus",
                  alignment === value ? "bg-brand text-on-brand" : "text-icon-2 hover:text-icon",
                )}
                onClick={() => apply({ alignment: value })}
              >
                <Icon size={14} />
              </button>
            ))}
          </div>
        </InspectorField>
        <InspectorField label="Direction">
          <Select
            size="sm"
            label="Text direction"
            disabled={disabled}
            value={writingMode || "auto"}
            options={DIRECTIONS}
            onChange={(mode) => apply({ writingMode: mode === "auto" ? "" : mode })}
          />
        </InspectorField>
      </div>
      <div className="grid min-w-0 grid-cols-2 gap-1">
        <InspectorField label="Leading">
          <NumberField
            label="Leading"
            stepper={false}
            disabled={disabled}
            value={typography.lineHeight ? Math.round(typography.lineHeight * 100) : null}
            placeholder="Auto"
            min={MIN_LEADING * 100}
            max={MAX_LEADING * 100}
            step={5}
            onCommit={(percent) => apply({ lineHeight: percent === null ? undefined : percent / 100 })}
            suffix={<span className="grid w-6 flex-none place-items-center text-fg-3 shadow-[inset_1px_0_0_var(--border)]">%</span>}
          />
        </InspectorField>
        <InspectorField label="Tracking">
          <NumberField
            label="Tracking"
            stepper={false}
            disabled={disabled}
            value={typography.tracking ?? 0}
            min={MIN_TRACKING}
            max={MAX_TRACKING}
            step={TRACKING_STEP / 2}
            onCommit={(tracking) => apply({ tracking: tracking ? tracking : undefined })}
          />
        </InspectorField>
      </div>
      <div className="grid min-w-0 grid-cols-[44px_minmax(0,1fr)_52px] gap-1">
        <InspectorField label="Border">
          <ColorWell
            size="sm"
            label="Border color"
            allowNone
            disabled={disabled}
            value={strokeOn ? rgb(typography.strokeColor) : null}
            onChange={(color) =>
              apply(
                color
                  ? { strokeColor: `${color}ff`, strokeWidth: (typography.strokeWidth ?? 0) > 0 ? typography.strokeWidth : 1.5 }
                  : { strokeColor: `${rgb(typography.strokeColor) ?? "#ffffff"}00`, strokeGradient: undefined },
              )
            }
          />
        </InspectorField>
        <InspectorField label="Width">
          <NumberField
            label="Border width"
            disabled={disabled}
            value={(typography.strokeWidth ?? 0) > 0 ? (typography.strokeWidth ?? 1.5) : 1.5}
            min={0.5}
            max={32}
            step={0.5}
            onCommit={(width) => width !== null && apply({ strokeWidth: width })}
          />
        </InspectorField>
        <InspectorField label="Gradient">
          <GradientField
            label="Border gradient"
            disabled={disabled}
            value={typography.strokeGradient}
            startColor={`${rgb(typography.strokeColor) ?? "#ffffff"}ff`}
            // A border gradient needs a border: one appears at the default width if there was none.
            onChange={(strokeGradient) => apply(strokeGradient && !((typography.strokeWidth ?? 0) > 0) ? { strokeGradient, strokeWidth: 1.5 } : { strokeGradient })}
          />
        </InspectorField>
      </div>
      <ShapeFields block={block} />
    </section>
  );
}

const WARP_OPTIONS: Option[] = [{ value: "none", label: "None" }, ...WARP_STYLES.map(({ value, label }) => ({ value, label }))];

/** Warp text (a shape and a bend), free transform, and the manual fit of the text to its speech bubble. */
function ShapeFields({ block }: { block?: TextBlock }) {
  const ws = useWorkspace();
  const disabled = !block;
  const saved = block?.warp && block.warp.bend ? block.warp : undefined;
  const [bend, setBend] = useState(Math.round((saved?.bend ?? 0) * 100));
  useEffect(() => setBend(Math.round((saved?.bend ?? 0) * 100)), [saved?.bend, block?.layerId]);
  const setWarp = (style: string, percent: number) => {
    if (!block) return;
    void ws.updateBlock(block.layerId, { warp: style === "none" || !percent ? null : { style, bend: percent / 100 } });
  };
  const style = saved?.style || "none";
  const distorted = (block?.distort.length ?? 0) === 4;
  const freeTransform = ws.freeTransform && !!block && ws.blockId === block.layerId;
  return (
    <>
      <div className="grid min-w-0 grid-cols-[minmax(0,1fr)_72px] gap-1">
        <InspectorField label="Warp">
          {/* A shape picked for straight text starts at Photoshop's default bend, 50%. */}
          <Select size="sm" label="Warp" disabled={disabled} value={style} options={WARP_OPTIONS} onChange={(next) => setWarp(next, next === "none" ? 0 : bend || 50)} />
        </InspectorField>
        <InspectorField label="Bend">
          <NumberField
            label="Bend"
            stepper={false}
            disabled={disabled || !saved}
            value={saved ? bend : null}
            placeholder="0"
            min={-100}
            max={100}
            step={5}
            onCommit={(percent) => setWarp(style, percent ?? 0)}
            suffix={<span className="grid w-6 flex-none place-items-center text-fg-3 shadow-[inset_1px_0_0_var(--border)]">%</span>}
          />
        </InspectorField>
      </div>
      {saved && <Slider label="Bend" min={-100} max={100} value={bend} disabled={disabled} onChange={setBend} onCommit={(percent) => setWarp(style, percent)} />}
      <div className="flex min-w-0 flex-wrap gap-1">
        <Tooltip content="Lay the text out in the inner contour of its speech bubble">
          <Button size="xs" variant="outline" disabled={disabled} onClick={() => block && void ws.fitBlockToBubble(block.layerId)}>
            <MessageCircle size={12} /> Fit to bubble
          </Button>
        </Tooltip>
        <Tooltip
          content={
            <>
              Drag the corners freely, Alt for perspective <kbd>{format(ws.shortcuts.free_transform)}</kbd>
            </>
          }
        >
          <Button
            size="xs"
            variant={freeTransform ? "default" : "outline"}
            aria-pressed={freeTransform}
            disabled={disabled}
            onClick={() => {
              if (!block) return;
              if (ws.tool !== "select") ws.setTool("select");
              ws.setFreeTransform(!freeTransform);
            }}
          >
            <Move3d size={12} /> Free transform
          </Button>
        </Tooltip>
        {distorted && (
          <Button size="xs" variant="ghost" disabled={disabled} onClick={() => block && void ws.updateBlock(block.layerId, { distort: [] })}>
            Reset transform
          </Button>
        )}
      </div>
    </>
  );
}

const FIELD_LABEL = "text-[10px] leading-3.5 font-medium tracking-[0.06em] text-fg-3 uppercase";

function InspectorField({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex min-w-0 flex-col gap-0.5">
      <span className={FIELD_LABEL}>{label}</span>
      {children}
    </div>
  );
}

// ---- layers ----------------------------------------------------------------------------------

type Row =
  | { kind: "text"; id: string; block: TextBlock; index: number }
  | { kind: "raster"; id: string; layer: RasterLayer }
  | { kind: "artwork"; id: "artwork" };

function roleName(block: TextBlock): string {
  const role = block.role.split(/[./]/).at(-1) ?? "";
  if (role === "dialogue") return "Dialogue";
  if (role === "free-text" || role === "free_text") return "Free text";
  if (role) return role[0].toUpperCase() + role.slice(1).replace(/-/g, " ");
  return block.balloonId ? "Dialogue" : "Text";
}

const LAYER_MAIN = "flex min-w-0 flex-1 items-center gap-2 rounded-control px-1 py-1.5 text-left transition-colors duration-[20ms] ease-in hover:bg-hover-faint focus-visible:outline-none focus-visible:shadow-focus";
const LAYER_EYE = "grid size-7 flex-none cursor-pointer place-items-center rounded-control text-icon-2 transition-colors duration-[20ms] ease-in hover:bg-hover hover:text-icon focus-visible:outline-none focus-visible:shadow-focus";
const LAYER_MOVE_BUTTON = "grid size-5 cursor-pointer place-items-center rounded-pill text-icon-2 hover:bg-hover hover:text-icon disabled:pointer-events-none disabled:opacity-30";

function LayersInspector() {
  const ws = useWorkspace();
  const page = currentPage(ws);
  const rows = useMemo<Row[]>(() => {
    if (!page) return [];
    return [
      ...page.blocks.map((block, index) => ({ kind: "text" as const, id: block.layerId, block, index })),
      ...[...page.rasterLayers].reverse().map((layer) => ({ kind: "raster" as const, id: layer.id, layer })),
      { kind: "artwork" as const, id: "artwork" as const },
    ];
  }, [page]);

  if (!page) return <p className="px-3 py-8 text-center text-fg-2">Choose a page to see its layers.</p>;
  const textCount = page.blocks.length;
  const rasterCount = page.rasterLayers.length;

  return (
    <section className="flex min-h-0 flex-1 flex-col">
      <header className="flex h-[34px] flex-none items-center gap-1 px-3 shadow-[inset_0_-1px_0_var(--border-soft)]">
        <Layers3 size={14} className="text-brand" />
        <h2 className="text-xs font-semibold">Layers</h2>
        <span className="text-xs text-fg-3 tabular-nums">{textCount + rasterCount + 1}</span>
        <PlaceImageButton />
        <Tooltip content="New layer" side="left">
          <Button type="button" variant="ghost" size="icon-xs" aria-label="New layer" onClick={() => void ws.addRasterLayer()}>
            <Plus size={14} />
          </Button>
        </Tooltip>
      </header>
      <ScrollArea className="flex-1" contentClassName="px-1 pt-0.5 pb-3">
        {rows.map((row) => {
          if (row.kind === "artwork") {
            return (
              <div key="artwork" className="relative flex items-center gap-0.5 rounded-card pr-0.5 transition-colors duration-[20ms] ease-in">
                <div className={cn(LAYER_MAIN, "cursor-default")}>
                  <ImageIcon size={14} className="flex-none text-icon-2" />
                  <span className="flex min-w-0 flex-1 flex-col">
                    <span className="truncate">Original artwork</span>
                    <span className="text-xs text-fg-3">Image</span>
                  </span>
                </div>
                <span className="w-9 flex-none text-right text-xs text-fg-3 tabular-nums">100%</span>
                <Tooltip content="Locked" side="left">
                  <span className="grid size-7 flex-none cursor-default place-items-center rounded-control text-icon-2" role="img" aria-label="Original artwork is locked">
                    <Lock size={14} />
                  </span>
                </Tooltip>
              </div>
            );
          }
          const isText = row.kind === "text";
          const visible = isText ? row.block.visible : row.layer.visible;
          const opacity = (isText ? row.block.opacity : row.layer.opacity) || 1;
          const name = isText ? (row.block.translation || row.block.sourceText || "").trim() || `Text ${row.index + 1}` : row.layer.name;
          const detail = isText ? roleName(row.block) : row.layer.kind === "cleanup" ? "Cleanup" : row.layer.kind === "edit" ? "Image edit" : row.layer.kind === "watermark" ? "Watermark removal" : row.layer.kind === "decensor" ? "Decensor" : row.layer.kind === "color" ? "Colorization" : row.layer.kind === "image" ? "Placed image" : "Paint";
          const selected = isText ? ws.blockId === row.id : ws.rasterId === row.id;
          // Text layers display in stored order; raster layers are shown top-most first.
          const siblings = isText ? textCount : rasterCount;
          const position = isText ? row.index : rasterCount - 1 - page.rasterLayers.findIndex((l) => l.id === row.id);
          const up = isText ? -1 : 1;
          return (
            <div key={row.id} className={cn("rounded-card transition-colors duration-[20ms] ease-in", selected && "bg-selected")}>
              <div className="group/line relative flex items-center gap-0.5 pr-0.5">
                <button
                  type="button"
                  className={cn(LAYER_MAIN, "cursor-pointer")}
                  aria-expanded={selected}
                  aria-label={`Edit ${name}`}
                  onClick={() => (isText ? ws.selectBlock(selected ? undefined : row.id) : ws.selectRaster(selected ? undefined : row.id))}
                >
                  {isText ? <Type size={14} className="flex-none text-icon-2" /> : row.layer.kind === "image" ? <ImageIcon size={14} className="flex-none text-icon-2" /> : <Brush size={14} className="flex-none text-icon-2" />}
                  <span className="flex min-w-0 flex-1 flex-col">
                    <span className="truncate">{name}</span>
                    <span className="text-xs text-fg-3">{detail}</span>
                  </span>
                </button>
                <div
                  className={cn(
                    "absolute top-1/2 flex -translate-y-1/2 rounded-control bg-surface-over p-0.5 shadow-raised opacity-0 pointer-events-none transition-opacity duration-100 ease-out group-hover/line:pointer-events-auto group-hover/line:opacity-100 group-focus-within/line:pointer-events-auto group-focus-within/line:opacity-100",
                    selected ? "right-[34px]" : "right-[72px]",
                  )}
                >
                  <button type="button" className={LAYER_MOVE_BUTTON} aria-label={`Move ${name} up`} disabled={position <= 0} onClick={() => void ws.moveLayer(row.id, up)}>
                    <ArrowUp size={12} />
                  </button>
                  <button type="button" className={LAYER_MOVE_BUTTON} aria-label={`Move ${name} down`} disabled={position >= siblings - 1} onClick={() => void ws.moveLayer(row.id, -up)}>
                    <ArrowDown size={12} />
                  </button>
                </div>
                {!selected && <span className="w-9 flex-none text-right text-xs text-fg-3 tabular-nums">{Math.round(opacity * 100)}%</span>}
                <button type="button" className={LAYER_EYE} aria-label={visible ? `Hide ${name}` : `Show ${name}`} onClick={() => void ws.setLayerVisibility([row.id], !visible)}>
                  {visible ? <Eye size={14} /> : <EyeOff size={14} />}
                </button>
              </div>
              {selected && <LayerEditor row={row} name={name} opacity={opacity} />}
            </div>
          );
        })}
      </ScrollArea>
    </section>
  );
}

/** Photoshop's Place: a picture from a file over the page, as a layer of its own that keeps its transparency. */
function PlaceImageButton() {
  const ws = useWorkspace();
  const input = useRef<HTMLInputElement>(null);
  const [placing, setPlacing] = useState(false);
  return (
    <>
      <input
        ref={input}
        type="file"
        accept={IMAGE_ACCEPT}
        hidden
        aria-label="Image to place"
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = ""; // the same file can be placed again
          if (!file) return;
          setPlacing(true);
          void ws.placeImage(file).finally(() => setPlacing(false));
        }}
      />
      <Tooltip content="Place image" side="left">
        <Button type="button" variant="ghost" size="icon-xs" className="ml-auto" aria-label="Place image" disabled={placing} onClick={() => input.current?.click()}>
          <ImagePlus size={14} />
        </Button>
      </Tooltip>
    </>
  );
}

function LayerEditor({ row, name, opacity }: { row: Exclude<Row, { kind: "artwork" }>; name: string; opacity: number }) {
  const ws = useWorkspace();
  const [value, setValue] = useState(opacity * 100);
  useEffect(() => setValue(opacity * 100), [opacity]);
  const block = row.kind === "text" ? row.block : undefined;
  return (
    <div className="flex animate-[fade-in_150ms] flex-col gap-2 pt-0.5 pb-2 px-2">
      <div className="flex items-center gap-2">
        <span className={FIELD_LABEL}>Opacity</span>
        <Slider label={`${name} opacity`} min={0} max={100} value={value} onChange={setValue} onCommit={(next) => void ws.setLayerVisibility([row.id], undefined, next / 100)} className="min-w-0 flex-1" />
        <span className="w-9 flex-none text-right text-xs text-fg-3 tabular-nums">{Math.round(value)}%</span>
        <Tooltip content="Delete layer" side="left">
          <Button type="button" variant="ghost" size="icon-xs" aria-label={`Delete ${name}`} onClick={() => void ws.deleteLayer(row.id)}>
            <Trash2 size={14} />
          </Button>
        </Tooltip>
      </div>
      {block && (
        <>
          <div className="flex items-center gap-2">
            <span className={FIELD_LABEL}>Placement</span>
            <Badge>{block.regionId ? "Detected region" : "Custom frame"}</Badge>
            {(block.sourceOrigin === "user" || block.translationOrigin === "user") && <Badge tone="warning">Edited</Badge>}
          </div>
          <CommitText label="Source" value={block.sourceText ?? ""} source onCommit={(text) => void ws.updateBlock(block.layerId, { sourceText: text })} />
          <RichTextField
            label="Translation"
            labelClassName={FIELD_LABEL}
            text={block.translation ?? ""}
            styles={block.translationStyles}
            onCommit={(text, styles) => void ws.updateBlock(block.layerId, { translation: text, translationStyles: styles })}
          />
        </>
      )}
    </div>
  );
}

function CommitText({ label, value, onCommit, source }: { label: string; value: string; onCommit: (value: string) => void; source?: boolean }) {
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  return (
    <label className="flex min-w-0 flex-col gap-0.5">
      <span className={FIELD_LABEL}>{label}</span>
      <Textarea
        className={cn(
          "max-h-[120px] min-h-11 p-1 text-xs leading-4",
          source ? "text-sm leading-5" : "shadow-[inset_0_0_0_1px_var(--brand-line)] focus:shadow-focus",
        )}
        value={text}
        onChange={(e) => setText(e.target.value)}
        onBlur={() => text !== value && onCommit(text)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) (e.target as HTMLTextAreaElement).blur();
        }}
      />
    </label>
  );
}
