// Settings: a left nav of sections and rows of label + control. Changes save
// automatically a moment after you stop editing.

import { ArrowDown, ArrowLeft, ArrowUp, Boxes, Cloud, Cpu, Download, Eye, EyeOff, Info, Keyboard, KeyRound, Languages, Library, Monitor, Moon, Palette, Plus, Server, Sun, Trash2, TriangleAlert, Type, X } from "lucide-react";
import { createContext, Fragment, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";

import { catalog, formatBytes, RUNTIME_LABEL, type InstalledModel, type LocalLora, type PendingDownload, type Release, type Runtimes as RuntimeList } from "../api/catalog";
import { workers as workersApi, type Worker } from "../api/workers";
import { describeError } from "../api/client";
import { formatDate, formatTimestamp } from "../format";

import type { Config, ProviderInfo, TranslationModel } from "../gen/urakatsu/v1/urakatsu_pb";
import { format as formatShortcut, fromEvent as shortcutFromEvent, MOD_NAME } from "../shortcuts";
import { BRUSH_SIZES, DEFAULT_SHORTCUTS, NUDGES, TOOLS, TYPE_KEYS, useWorkspace, type ShortcutAction, type StageName, type Theme } from "../state/workspace";
import { ModelsFolder, StorageBar, StorageBreakdown, useModelsStorage } from "./ModelsStorage";
import { NumberField, Select, Switch, type Option } from "./primitives";
import { FontPicker } from "./FontPicker";
import { useFontFaces } from "../fontFaces";
import { COMMON_STYLES, DEFAULT_STYLE, SCRIPTS, STYLES as LETTERING_STYLES, parseStyles, styleFace, styleLabel, type StyleFace } from "../lettering";
import { CensorshipPreview, type CensorshipMode } from "./CensorshipPreview";
import { ColorizationPreview, type ColorizationMode } from "./ColorizationPreview";
import { SoundEffectPreview, type SoundEffectMode } from "./SoundEffectPreview";
import { WatermarkPreview, type WatermarkMode } from "./WatermarkPreview";
import { SourcesSettings } from "./SourcesSettings";
import { confirm } from "./ConfirmDialog";
import { AboutSettings } from "./Updates";
import { WorkersSettings } from "./WorkersSettings";
import { TOOL_INFO } from "./ToolBelt";
import { ACCENTS, NEUTRALS } from "../theme";
import { Badge, Segmented } from "./ui";
import { Autocomplete, type AutocompleteOption } from "@/components/ui/autocomplete";
import { Button, buttonVariants } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "cn";
import { ScrollArea } from "@/components/ui/scroll-area";
import { TitleBarInset } from "./WindowControls";
import { features } from "../edition";

const TABS = [
  ["appearance", "Appearance", Palette],
  ["pipeline", "Pipeline", Cpu],
  ["workers", "Workers", Cloud],
  ["providers", "Providers", KeyRound],
  ["translation", "Translation", Languages],
  ["typesetting", "Typesetting", Type],
  ["runtimes", "Runtimes", Server],
  ["sources", "Sources", Library],
  ["shortcuts", "Shortcuts", Keyboard],
  ["about", "About", Info],
] as const;
type Tab = (typeof TABS)[number][0];

/** Whether this build offers a tab (edition.ts). */
function offered(tab: Tab): boolean {
  if (tab === "workers") return features.workers;
  if (tab === "runtimes") return features.runtimes;
  if (tab === "sources") return features.sources;
  if (tab === "providers") return features.translationProviders;
  return true;
}

const SAVE_DELAY = 260;

function parseJson(raw: string | undefined): Record<string, unknown> {
  try {
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}

export const SETTINGS_TABS = TABS;
export type SettingsTab = Tab;

/** The settings being edited: saved automatically a moment after the last change. */
export function useSettingsDraft() {
  const ws = useWorkspace();
  const [draft, setDraft] = useState<Config | undefined>(ws.config);
  const [status, setStatus] = useState<"saved" | "saving" | "idle">("idle");
  const saved = useRef(JSON.stringify(ws.config ?? null));

  // Opened straight from a URL, Settings mounts before the config has loaded: start the draft then.
  useEffect(() => {
    if (draft || !ws.config) return;
    saved.current = JSON.stringify(ws.config);
    setDraft(ws.config);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ws.config]);

  useEffect(() => {
    if (!draft || !ws.config) return;
    const serialized = JSON.stringify(draft);
    if (serialized === saved.current) return;
    const timer = window.setTimeout(() => {
      saved.current = serialized;
      setStatus("saving");
      void ws.saveConfig(draft).then(() => setStatus("saved"));
    }, SAVE_DELAY);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft]);

  const update = (patch: Partial<Config>) => setDraft((current) => (current ? ({ ...current, ...patch } as Config) : current));
  return { draft, update, status };
}

/** Provides the installed models the sections offer; wraps every settings layout. */
export function SettingsProvider({ children }: { children: ReactNode }) {
  const [installed, setInstalled] = useState<InstalledModel[]>([]);
  useEffect(() => {
    catalog.installed().then(setInstalled, () => undefined);
  }, []);
  return <InstalledContext.Provider value={installed}>{children}</InstalledContext.Provider>;
}

/** One section's page. */
export function SettingsSection({ tab, draft, update }: { tab: Tab; draft?: Config; update: (patch: Partial<Config>) => void }) {
  // The app's workers, for the runtime menus; read again when a section with those menus opens.
  const [workerList, setWorkerList] = useState<Worker[]>([]);
  useEffect(() => {
    if (features.workers && (tab === "pipeline" || tab === "providers")) workersApi.list(false).then((list) => setWorkerList(list.workers), () => undefined);
  }, [tab]);
  return (
    <WorkersContext.Provider value={workerList}>
      {tab === "appearance" && <Appearance />}
      {tab !== "appearance" && tab !== "shortcuts" && tab !== "runtimes" && tab !== "sources" && tab !== "workers" && tab !== "about" && !draft && <p className="text-fg-2">Loading settings.</p>}
      {tab === "pipeline" && draft && <Pipeline draft={draft} update={update} />}
      {tab === "providers" && draft && <Providers draft={draft} update={update} />}
      {tab === "translation" && draft && <Translation draft={draft} update={update} />}
      {tab === "typesetting" && draft && <Typesetting draft={draft} update={update} />}
      {tab === "shortcuts" && <Shortcuts />}
      {tab === "runtimes" && <Runtimes />}
      {tab === "sources" && <SourcesSettings />}
      {tab === "workers" && <WorkersSettings />}
      {tab === "about" && <AboutSettings />}
    </WorkersContext.Provider>
  );
}

export function SettingsPage() {
  const ws = useWorkspace();
  const [tab, setTab] = useState<Tab>(TABS.some(([id]) => id === ws.settingsTab) ? (ws.settingsTab as Tab) : "appearance");
  const { draft, update, status } = useSettingsDraft();

  return (
    <SettingsProvider>
      <div className="settings grid h-screen grid-cols-[256px_minmax(0,1fr)] bg-surface-sunk">
        <nav className="flex flex-col gap-0.5 px-2 pt-[calc(--spacing(3)+var(--window-controls-top))] pb-3" aria-label="Settings sections" data-titlebar>
          <Button variant="ghost" className="mb-4 justify-start font-normal" onClick={() => ws.setSettingsOpen(false)}>
            <ArrowLeft size={16} /> {ws.settingsFromModels ? "Back to models" : ws.settingsFromSources ? "Back to sources" : ws.project ? "Back to editor" : "Back to projects"}
          </Button>
          <p className="px-2 pb-1 text-xs leading-5 text-fg-3">Settings</p>
          {TABS.filter(([id]) => offered(id)).map(([id, label, Icon]) => (
            <button
              key={id}
              className={cn(
                "flex h-9 cursor-pointer items-center gap-2 rounded-control px-2 text-left transition-colors duration-[20ms] ease-in focus-visible:shadow-focus focus-visible:outline-none",
                tab === id ? "bg-selected font-medium text-fg [&_svg]:text-brand" : "text-fg-2 hover:bg-hover hover:text-fg [&_svg]:text-icon-2",
              )}
              aria-current={tab === id ? "page" : undefined}
              onClick={() => setTab(id)}
            >
              <Icon size={16} /> {label}
            </button>
          ))}
        </nav>
        <main className="flex min-h-0 min-w-0 flex-col overflow-hidden rounded-tl-modal bg-surface shadow-raised">
          <header className="flex h-12 flex-none items-center justify-between pl-8 shadow-[inset_0_-1px_0_var(--border-soft)]" data-titlebar>
            <h1 className="text-sm font-semibold">Settings</h1>
            <span className="flex h-full items-center pr-8 text-xs leading-4 tracking-[0.005em] text-fg-3" role="status">
              {status === "saving" ? "Saving" : status === "saved" ? "All changes saved" : ""}
              <TitleBarInset side="right" />
            </span>
          </header>
          <ScrollArea className="flex-1">
            <div className="mx-auto w-full max-w-[820px] px-8 pt-10 pb-16">
              <SettingsSection tab={tab} draft={draft} update={update} />
            </div>
          </ScrollArea>
        </main>
      </div>
    </SettingsProvider>
  );
}

/** Models installed from the Models page, for the per-provider model choice. */
const InstalledContext = createContext<InstalledModel[]>([]);
/** The app's workers (Settings, Workers), each a choice in a model's runtime menu. */
const WorkersContext = createContext<Worker[]>([]);

// ---- layout ------------------------------------------------------------------------------------

/** One label-and-control row: the grid shared by PreferenceRow and the rows built by hand. */
// On a phone the label stacks over its control, in an inset grouped cell.
const PREF_ROW =
  "grid grid-cols-[minmax(160px,0.9fr)_minmax(240px,1.1fr)] gap-5 py-3 shadow-[inset_0_-1px_0_var(--border-soft)] last:shadow-none max-md:grid-cols-1 max-md:gap-2 max-md:shadow-[inset_0_-0.5px_0_var(--border)] max-md:[&_p.font-medium]:text-body-lg max-md:[&_p.font-medium]:font-normal";
const CONTROL_PAIR = "flex min-w-0 items-center gap-1 [&>:first-child]:min-w-0 [&>:first-child]:flex-1";

export function PreferencePage({ title, description, children }: { title: string; description: string; children: ReactNode }) {
  return (
    <div>
      <header className="mb-8 max-md:mb-2 max-md:px-4">
        <h2 className="text-xl font-semibold tracking-[-0.01em] max-md:sr-only">{title}</h2>
        <p className="mt-0.5 max-w-[60ch] text-fg-2 max-md:text-[13px] max-md:leading-[18px]">{description}</p>
      </header>
      {children}
    </div>
  );
}

export function PreferenceSection({ title, description, action, children }: { title: string; description?: string; action?: ReactNode; children: ReactNode }) {
  return (
    <section className="[&+&]:mt-8 max-md:mt-7">
      <div className="mb-2 flex items-end justify-between gap-3 max-md:mb-1.5 max-md:px-4">
        <div>
          <h3 className="text-sm font-semibold max-md:text-[13px] max-md:leading-[18px] max-md:font-normal max-md:tracking-[0.02em] max-md:text-fg-2 max-md:uppercase">{title}</h3>
          {description && <p className="mt-0.5 text-xs leading-4 text-fg-2 max-md:text-[13px] max-md:leading-[18px]">{description}</p>}
        </div>
        {action}
      </div>
      <div className="rounded-card bg-surface px-4 shadow-raised max-md:rounded-group max-md:bg-grouped-cell max-md:shadow-none">{children}</div>
    </section>
  );
}

export function PreferenceRow({ title, description, children, align = "center" }: { title: string; description?: string; children: ReactNode; align?: "center" | "start" }) {
  return (
    <div className={cn(PREF_ROW, align === "start" ? "items-start" : "items-center")}>
      <div>
        <p className="font-medium">{title}</p>
        {description && <p className="mt-0.5 text-xs leading-4 text-fg-2">{description}</p>}
      </div>
      <div className="min-w-0">{children}</div>
    </div>
  );
}

// ---- appearance --------------------------------------------------------------------------------

function Appearance() {
  const ws = useWorkspace();
  const themes: [Theme, string, typeof Sun][] = [
    ["light", "Light", Sun],
    ["dark", "Dark", Moon],
    ["system", "System", Monitor],
  ];
  return (
    <PreferencePage title="Appearance" description="How Urakatsu looks on this device.">
      <PreferenceSection title="Interface">
        <PreferenceRow title="Theme" description="System follows your operating system setting.">
          <div className="grid grid-cols-3 rounded-control bg-surface-fill p-0.5" role="radiogroup" aria-label="Theme">
            {themes.map(([value, label, Icon]) => (
              <button
                key={value}
                role="radio"
                aria-checked={ws.theme === value}
                className={cn(
                  "inline-flex h-[30px] cursor-pointer items-center justify-center gap-1 rounded-[calc(var(--r-control)_-_2px)] text-fg-2 focus-visible:shadow-focus focus-visible:outline-none",
                  ws.theme === value && "bg-surface text-fg shadow-raised",
                )}
                onClick={() => ws.setTheme(value)}
              >
                <Icon size={14} /> {label}
              </button>
            ))}
          </div>
        </PreferenceRow>
        <PreferenceRow title="Accent" description="Buttons, selection and focus use it.">
          <div className="flex flex-wrap gap-2" role="radiogroup" aria-label="Accent">
            {ACCENTS.map((accent) => {
              const active = ws.palette.accent === accent.id;
              return (
                <button
                  key={accent.id}
                  type="button"
                  role="radio"
                  aria-checked={active}
                  aria-label={accent.label}
                  title={accent.label}
                  onClick={() => ws.setPalette({ ...ws.palette, accent: accent.id })}
                  className="grid size-7 cursor-pointer place-items-center rounded-full outline-none focus-visible:shadow-focus"
                >
                  <span
                    className={`block size-5 rounded-full ${active ? "shadow-[0_0_0_2px_var(--surface),0_0_0_4px_var(--text)]" : "shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--n-950)_18%,transparent)]"}`}
                    style={{ background: accent.swatch }}
                  />
                </button>
              );
            })}
          </div>
        </PreferenceRow>
        <PreferenceRow title="Neutrals" description="The temperature of the greys behind everything.">
          <Segmented
            label="Neutrals"
            value={ws.palette.neutral}
            onChange={(neutral) => ws.setPalette({ ...ws.palette, neutral })}
            options={NEUTRALS.map((n) => ({ value: n.id, label: n.label, title: n.hint }))}
          />
        </PreferenceRow>
      </PreferenceSection>
    </PreferencePage>
  );
}

// ---- pipeline ----------------------------------------------------------------------------------

const VISION: { stage: "detection" | "ocr" | "inpainting"; title: string; description: string }[] = [
  { stage: "detection", title: "Detection", description: "Finds text, speech balloons and panels." },
  { stage: "ocr", title: "Text recognition", description: "Reads the source text in each block." },
  { stage: "inpainting", title: "Inpainting", description: "Removes the original lettering." },
];

// The runtimes that run a model elsewhere: a Urakatsu worker, or Urakatsu Cloud (urakatsu/remote).
const REMOTE = "remote";
const CLOUD = "cloud";
// A model on a hosted API (Nano Banana on the Gemini API) declares the API as its runtime.
const GEMINI = "gemini";
const RUNTIME_LABELS: Record<string, string> = { [CLOUD]: "Urakatsu Cloud", [GEMINI]: "Gemini API" };
const CLOUD_KEYS_URL = "https://urakatsu.com/dashboard/keys";
const CLOUD_PROVIDER = "urakatsu-cloud";

/** Whether a model can run at all: here, on a worker, or on Urakatsu Cloud when this machine cannot run it. */
function usable(p: ProviderInfo): boolean {
  return p.available || p.runtimes.some((r) => r.name === REMOTE || ((r.name === CLOUD || r.name === GEMINI) && r.available));
}

/** Short reason a runtime is unavailable; the cloud's reasons come from urakatsu/remote/cloud.py. */
function runtimeDetail(r: ProviderInfo["runtimes"][number]): string | undefined {
  if (r.available) return r.name === REMOTE ? "On a worker" : r.name === CLOUD ? "Your plan" : undefined;
  if (r.name === CLOUD) return r.reason.includes("key") ? "Add a key" : r.reason.includes("not running") ? "Not running" : "Unavailable";
  if (r.name === GEMINI) return "Add a key";
  return "Unavailable";
}

function unavailableDetail(p: ProviderInfo): string | undefined {
  if (p.available) return undefined;
  // A model that runs only on an API or Urakatsu Cloud (Nano Banana) needs a key.
  if (p.runtimes.length > 0 && p.runtimes.every((r) => r.name === CLOUD || r.name === GEMINI)) return "Add a key";
  return usable(p) ? "Remote only" : "Unavailable";
}

function providerOptions(providers: ProviderInfo[]): Option[] {
  return providers.map((p) => ({ value: p.id, label: p.name, disabled: !usable(p), detail: unavailableDetail(p) }));
}

function selectedRuntime(provider: ProviderInfo, draft: Config): string {
  return draft.runtimes[provider.id] || provider.defaultRuntime;
}

const WORKER_KINDS: Record<Worker["kind"], string> = { kaggle: "Kaggle", colab: "Colab", manual: "Your machine" };

/** Where a provider's settings are kept: translation providers' with their service settings
 * (PipelineConfig.settings_for), every other model's with its processor profile. */
function settingsMap(provider: ProviderInfo): "processorJson" | "providersJson" {
  return provider.stage === "translation" ? "providersJson" : "processorJson";
}

/** The worker a model on the remote runtime was assigned to in its runtime menu, if any. */
function assignedWorker(provider: ProviderInfo, draft: Config): string | undefined {
  const id = parseJson(draft[settingsMap(provider)][provider.id]).remote_worker;
  return typeof id === "string" && id ? id : undefined;
}

/** The runtime menu: the model's runtimes, with each of the app's workers in place of "remote". */
function RuntimeSelect({ provider, draft, update }: { provider?: ProviderInfo; draft: Config; update: (patch: Partial<Config>) => void }) {
  const workers = useContext(WorkersContext);
  if (!provider || provider.runtimes.length < 2) return null;
  const runtime = selectedRuntime(provider, draft);
  const assigned = runtime === REMOTE ? assignedWorker(provider, draft) : undefined;
  const options: Option[] = provider.runtimes.flatMap((r) => {
    if (r.name !== REMOTE) return [{ value: r.name, label: RUNTIME_LABELS[r.name] ?? r.name, disabled: !r.available, detail: runtimeDetail(r) }];
    const choices: Option[] = workers.map((w) => ({ value: `${REMOTE}:${w.id}`, label: w.name, detail: w.name !== WORKER_KINDS[w.kind] ? WORKER_KINDS[w.kind] : undefined }));
    if (assigned && !workers.some((w) => w.id === assigned)) choices.push({ value: `${REMOTE}:${assigned}`, label: "Removed worker", detail: "Pick another" });
    if (workers.length === 0) choices.push({ value: `${REMOTE}:none`, label: "No workers", disabled: true, detail: "Settings, Workers" });
    return [...choices, { value: REMOTE, label: "Worker address", detail: "Enter below" }];
  });
  const choose = (value: string) => {
    const map = settingsMap(provider);
    const settings = parseJson(draft[map][provider.id]);
    delete settings.remote_worker;
    let next = value;
    if (value.startsWith(`${REMOTE}:`)) {
      next = REMOTE;
      settings.remote_worker = value.slice(REMOTE.length + 1);
      delete settings.remote_url; // the worker's address comes from Settings, Workers
      delete settings.remote_api_key;
    }
    update({ runtimes: { ...draft.runtimes, [provider.id]: next }, [map]: { ...draft[map], [provider.id]: JSON.stringify(settings) } } as Partial<Config>);
  };
  return (
    <Select
      size="md"
      label={`${provider.name} runtime`}
      value={assigned ? `${REMOTE}:${assigned}` : runtime}
      options={options}
      onChange={choose}
      className="w-[140px] flex-none"
    />
  );
}

/** The model the canvas's generative fill runs: an inpainting model, loaded only while it fills. */
function FillModelRow({ providers, draft, update }: { providers: ProviderInfo[]; draft: Config; update: (patch: Partial<Config>) => void }) {
  const inpainting = providers.find((p) => p.id === draft.inpainting);
  const options: Option[] = [
    { value: "", label: "Same as inpainting", detail: inpainting ? (inpainting.prompted ? inpainting.name : `${inpainting.name}, no prompts`) : undefined },
    ...providers.map((p) => ({ value: p.id, label: p.name, disabled: !usable(p), detail: unavailableDetail(p) ?? (p.prompted ? "Follows prompts" : "Removes only") })),
  ];
  const provider = draft.fill ? providers.find((p) => p.id === draft.fill) : undefined;
  return (
    <PreferenceRow title="Generative fill" description="Paints a canvas selection from a prompt. A model other than the inpainting one loads only when you generate.">
      <div className={CONTROL_PAIR}>
        <Select label="Generative fill model" value={draft.fill} options={options} onChange={(fill) => update({ fill })} />
        {provider && provider.id !== draft.inpainting && <RuntimeSelect provider={provider} draft={draft} update={update} />}
      </div>
    </PreferenceRow>
  );
}

const SOUND_EFFECT_MODES: { mode: SoundEffectMode; title: string; description: string }[] = [
  { mode: "off", title: "Leave as drawn", description: "The original lettering stays in the art." },
  { mode: "typeset", title: "Typeset", description: "Erased and lettered in a comic font, like dialogue." },
  { mode: "redraw", title: "Redraw", description: "An image model redraws it in the target language, in the original style." },
];

/** What happens to onomatopoeia drawn into the art (not a Koharu setting: Koharu leaves them). */
function SoundEffectsSection({ providers, draft, update }: { providers: ProviderInfo[]; draft: Config; update: (patch: Partial<Config>) => void }) {
  const mode = (draft.soundEffects || "off") as SoundEffectMode;
  const fillId = draft.fill || draft.inpainting;
  const fill = providers.find((p) => p.id === fillId);
  const redraw = providers.find((p) => p.id === (draft.soundEffectsModel || fillId));
  const options: Option[] = [
    { value: "", label: "Same as generative fill", detail: fill ? (fill.prompted ? fill.name : `${fill.name}, removes only`) : undefined },
    ...providers.map((p) => ({ value: p.id, label: p.name, disabled: !usable(p) || !p.prompted, detail: unavailableDetail(p) ?? (p.prompted ? "Follows prompts" : "Removes only") })),
  ];
  return (
    <PreferenceSection title="Sound effects" description="Onomatopoeia drawn into the art, such as ドン or 쾅. Applies to pages detected after you change it.">
      <div role="radiogroup" aria-label="Sound effects" className="grid grid-cols-3 gap-3 py-3 max-[640px]:grid-cols-1">
        {SOUND_EFFECT_MODES.map((option) => {
          const active = mode === option.mode;
          return (
            <button
              key={option.mode}
              type="button"
              role="radio"
              aria-checked={active}
              onClick={() => update({ soundEffects: option.mode })}
              className={cn(
                "flex min-w-0 cursor-pointer flex-col gap-2 rounded-card bg-surface p-2 text-left shadow-[inset_0_0_0_1px_var(--border)] outline-none focus-visible:shadow-focus",
                active ? "shadow-[inset_0_0_0_2px_var(--brand)]" : "hover:bg-hover-faint",
              )}
            >
              <SoundEffectPreview mode={option.mode} className="block w-full overflow-hidden rounded-control" />
              <span className="px-0.5">
                <span className="block font-medium">{option.title}</span>
                <span className="mt-0.5 block text-xs leading-4 text-fg-2">{option.description}</span>
              </span>
            </button>
          );
        })}
      </div>
      {mode === "redraw" && (
        <PreferenceRow
          title="Redraw model"
          description="An image model that follows prompts. Edit models such as Qwen Image Edit keep the style best. Expect about 30 seconds per sound effect on a mid-range GPU."
        >
          <div className="flex min-w-0 flex-col gap-1.5">
            <div className={CONTROL_PAIR}>
              <Select label="Redraw model" value={draft.soundEffectsModel} options={options} onChange={(soundEffectsModel) => update({ soundEffectsModel })} />
              {redraw && redraw.id !== draft.inpainting && redraw.id !== draft.fill && <RuntimeSelect provider={redraw} draft={draft} update={update} />}
            </div>
            {redraw && !redraw.prompted && (
              <p className="text-xs leading-4 text-warning">{redraw.name} only removes lettering, so redrawing will fail. Pick a model that follows prompts.</p>
            )}
          </div>
        </PreferenceRow>
      )}
    </PreferenceSection>
  );
}

const WATERMARK_MODES: { mode: WatermarkMode; title: string; description: string }[] = [
  { mode: "off", title: "Leave as drawn", description: "Logos and scanlator marks stay on the page." },
  { mode: "remove", title: "Remove repeated", description: "Marks that repeat across a chapter are lifted off, keeping the art under them." },
];

/** The Hugging Face repository a provider's weights come from (`hf://org/repo@revision/file`). */
function weightsRepo(provider?: ProviderInfo): string | undefined {
  const source = provider?.weights[0];
  const match = source?.match(/^hf:\/\/(?:datasets\/)?([^@]+)@/);
  return match?.[1];
}

/** Platform logos and scanlator marks over the art (not a Koharu setting: Koharu leaves them). */
function WatermarksSection({ providers, draft, update }: { providers: ProviderInfo[]; draft: Config; update: (patch: Partial<Config>) => void }) {
  const mode = (draft.watermarks || "off") as WatermarkMode;
  const provider = providers.find((p) => p.id === draft.watermarksModel) ?? providers[0];
  const repo = weightsRepo(provider);
  return (
    <PreferenceSection title="Watermarks" description="Logos and scanlator marks drawn over the art. Applies to pages detected after you change it.">
      <div role="radiogroup" aria-label="Watermarks" className="grid grid-cols-3 gap-3 py-3 max-[640px]:grid-cols-1">
        {WATERMARK_MODES.map((option) => {
          const active = mode === option.mode;
          return (
            <button
              key={option.mode}
              type="button"
              role="radio"
              aria-checked={active}
              onClick={() => update({ watermarks: option.mode })}
              className={cn(
                "flex min-w-0 cursor-pointer flex-col gap-2 rounded-card bg-surface p-2 text-left shadow-[inset_0_0_0_1px_var(--border)] outline-none focus-visible:shadow-focus",
                active ? "shadow-[inset_0_0_0_2px_var(--brand)]" : "hover:bg-hover-faint",
              )}
            >
              <WatermarkPreview mode={option.mode} className="block w-full overflow-hidden rounded-control" />
              <span className="px-0.5">
                <span className="block font-medium">{option.title}</span>
                <span className="mt-0.5 block text-xs leading-4 text-fg-2">{option.description}</span>
              </span>
            </button>
          );
        })}
      </div>
      <PreferenceRow
        title="Watermark detector"
        description="Finds candidate marks on every page. Only marks that repeat on three or more pages of a chapter are removed, so its false finds leave the art alone."
      >
        <div className="flex min-w-0 flex-col gap-1.5">
          <div className={CONTROL_PAIR}>
            <Select label="Watermark detector" value={provider?.id ?? ""} options={providerOptions(providers)} onChange={(watermarksModel) => update({ watermarksModel })} />
            <RuntimeSelect provider={provider} draft={draft} update={update} />
          </div>
          {repo && <p className="truncate text-xs leading-4 text-fg-3" title={provider?.weights[0]}>Runs {repo}</p>}
        </div>
      </PreferenceRow>
    </PreferenceSection>
  );
}

const CENSORSHIP_MODES: { mode: CensorshipMode; title: string; description: string }[] = [
  { mode: "off", title: "Leave as drawn", description: "Pages keep their censor bars." },
  { mode: "detect", title: "Mark for review", description: "Bars are mapped on each page. Reconstruct them when you have checked the marks." },
  { mode: "remove", title: "Reconstruct", description: "Bars are mapped and reconstructed in every run, on a layer of their own." },
];

/** "a", "a and b", "a, b and c". */
const listed = (items: string[]) => (items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`);

// The GGUF builds sd.cpp runs, ahead of the repacks a search for "klein" lists first.
const KLEIN_SEARCH = "FLUX.2-klein-9B-GGUF";

/** Censor bars over the art (not a Koharu setting). Local only: neither model goes to a worker or the cloud. */
function CensorshipSection({ detectors, models, draft, update }: { detectors: ProviderInfo[]; models: ProviderInfo[]; draft: Config; update: (patch: Partial<Config>) => void }) {
  const ws = useWorkspace();
  const mode = (draft.censorship || "off") as CensorshipMode;
  const detector = detectors.find((p) => p.id === draft.censorDetector) ?? detectors[0];
  const model = models.find((p) => p.id === draft.decensorModel) ?? models[0];
  // What this setup still has to download: nothing once it is on disk, so no warning.
  const [pending, setPending] = useState<PendingDownload[]>([]);
  const detectorSettings = detector ? draft.processorJson[detector.id] : undefined;
  const modelSettings = model ? draft.processorJson[model.id] : undefined;
  // A model on a worker or Urakatsu Cloud downloads its weights there, not here.
  const here = (provider: ProviderInfo) => ![REMOTE, CLOUD].includes(selectedRuntime(provider, draft));
  const detectorHere = !!detector && here(detector);
  const modelHere = !!model && here(model);
  useEffect(() => {
    if (mode === "off" || !detector || !model) return;
    const settings: Record<string, unknown> = {};
    if (detectorHere) settings[detector.id] = parseJson(detectorSettings);
    if (modelHere) settings[model.id] = parseJson(modelSettings);
    if (!Object.keys(settings).length) {
      setPending([]);
      return;
    }
    let current = true;
    catalog.pendingDownloads(settings).then(
      (found) => {
        if (current) setPending(found);
      },
      () => undefined,
    );
    return () => {
      current = false;
    };
  }, [mode, detector?.id, model?.id, detectorSettings, modelSettings, detectorHere, modelHere]);
  const needsModel = pending.some((item) => item.model);
  return (
    <PreferenceSection title="Censorship" description="Bars drawn over adult works. For works whose characters are all adults. Runs on this computer unless you pick one of your workers for a model.">
      <div role="radiogroup" aria-label="Censorship" className="grid grid-cols-3 gap-3 py-3 max-[640px]:grid-cols-1">
        {CENSORSHIP_MODES.map((option) => {
          const active = mode === option.mode;
          return (
            <button
              key={option.mode}
              type="button"
              role="radio"
              aria-checked={active}
              onClick={() => update({ censorship: option.mode })}
              className={cn(
                "flex min-w-0 cursor-pointer flex-col gap-2 rounded-card bg-surface p-2 text-left shadow-[inset_0_0_0_1px_var(--border)] outline-none focus-visible:shadow-focus",
                active ? "shadow-[inset_0_0_0_2px_var(--brand)]" : "hover:bg-hover-faint",
              )}
            >
              <CensorshipPreview mode={option.mode} className="block w-full overflow-hidden rounded-control" />
              <span className="px-0.5">
                <span className="block font-medium">{option.title}</span>
                <span className="mt-0.5 block text-xs leading-4 text-fg-2">{option.description}</span>
              </span>
            </button>
          );
        })}
      </div>
      {mode !== "off" && (
        <>
          {pending.length > 0 && (
            <div className="mb-3 flex items-center gap-2 rounded-control bg-warning-weak px-2.5 py-2 text-xs leading-4 text-fg shadow-[inset_0_0_0_1px_var(--warning-line)] max-[640px]:flex-col max-[640px]:items-stretch">
              <TriangleAlert size={14} aria-hidden className="shrink-0 text-warning max-[640px]:hidden" />
              <span className="min-w-0 flex-1">
                The first run downloads {listed(pending.map((item) => item.label))}.
                {needsModel && " This is not the Klein that cleans text. For a smaller size, install one from Models and pick it below."}
              </span>
              {needsModel && (
                <Button variant="outline" size="sm" className="shrink-0" onClick={() => ws.setModelsOpen(true, { runtime: "diffusion", query: KLEIN_SEARCH })}>
                  <Download size={14} /> Download Klein 9B
                </Button>
              )}
            </div>
          )}
          <PreferenceRow title="Bar detector" description="Marks the bars on each page. Check the marks with the Decensor brush, which shows them.">
            <div className={CONTROL_PAIR}>
              <Select label="Bar detector" value={detector?.id ?? ""} options={providerOptions(detectors)} onChange={(censorDetector) => update({ censorDetector })} />
              <RuntimeSelect provider={detector} draft={draft} update={update} />
            </div>
          </PreferenceRow>
          <PreferenceRow title="Reconstruction model" description="Repaints the art under the bars.">
            <div className={CONTROL_PAIR}>
              <Select label="Reconstruction model" value={model?.id ?? ""} options={providerOptions(models)} onChange={(decensorModel) => update({ decensorModel })} />
              <RuntimeSelect provider={model} draft={draft} update={update} />
            </div>
          </PreferenceRow>
        </>
      )}
    </PreferenceSection>
  );
}

function CensorshipOptions({ detectors, models, draft, update }: { detectors: ProviderInfo[]; models: ProviderInfo[]; draft: Config; update: (patch: Partial<Config>) => void }) {
  if ((draft.censorship || "off") === "off") return null;
  const detector = detectors.find((p) => p.id === draft.censorDetector) ?? detectors[0];
  const model = models.find((p) => p.id === draft.decensorModel) ?? models[0];
  return (
    <>
      {detector && <SchemaSection provider={detector} map="processorJson" draft={draft} update={update} title={`${detector.name} options`} />}
      {model && <SchemaSection provider={model} map="processorJson" draft={draft} update={update} title={`${model.name} reconstruction options`} />}
    </>
  );
}

const COLORIZATION_MODES: { mode: ColorizationMode; title: string; description: string }[] = [
  { mode: "off", title: "Leave as drawn", description: "Pages stay in black and white." },
  { mode: "colorize", title: "Colorize", description: "Black-and-white pages are painted in color, on a layer of their own." },
];

/** Black-and-white pages painted in color (not a Koharu setting). An image editing model is the user's
 * own, with its LoRA (`diffusion_colorizer.py`); the other colorizers bring their weights. */
function ColorizationSection({ providers, draft, update }: { providers: ProviderInfo[]; draft: Config; update: (patch: Partial<Config>) => void }) {
  const mode = (draft.colorization || "off") as ColorizationMode;
  const provider = providers.find((p) => p.id === draft.colorizationModel) ?? providers[0];
  const settings = provider ? parseJson(draft.processorJson[provider.id]) : {};
  const properties = (provider ? parseJson(provider.settingsSchemaJson).properties : undefined) as Record<string, unknown> | undefined;
  const installed = !!properties && "model" in properties;
  const repo = installed ? undefined : weightsRepo(provider);
  const setModel = (model: string) => {
    if (!provider) return;
    const next: Record<string, unknown> = { ...settings, model };
    if (!model) delete next.model;
    update({ processorJson: { ...draft.processorJson, [provider.id]: JSON.stringify(next) } });
  };
  return (
    <PreferenceSection title="Colorization" description="Paints black-and-white pages after they are cleaned.">
      <div role="radiogroup" aria-label="Colorization" className="grid grid-cols-3 gap-3 py-3 max-[640px]:grid-cols-1">
        {COLORIZATION_MODES.map((option) => {
          const active = mode === option.mode;
          return (
            <button
              key={option.mode}
              type="button"
              role="radio"
              aria-checked={active}
              onClick={() => update({ colorization: option.mode })}
              className={cn(
                "flex min-w-0 cursor-pointer flex-col gap-2 rounded-card bg-surface p-2 text-left shadow-[inset_0_0_0_1px_var(--border)] outline-none focus-visible:shadow-focus",
                active ? "shadow-[inset_0_0_0_2px_var(--brand)]" : "hover:bg-hover-faint",
              )}
            >
              <ColorizationPreview mode={option.mode} className="block w-full overflow-hidden rounded-control" />
              <span className="px-0.5">
                <span className="block font-medium">{option.title}</span>
                <span className="mt-0.5 block text-xs leading-4 text-fg-2">{option.description}</span>
              </span>
            </button>
          );
        })}
      </div>
      {mode !== "off" && providers.length > 1 && (
        <PreferenceRow
          title="Colorizer"
          description="An image editing model you install from Models, which follows a prompt and a LoRA, or a colorizer that downloads itself and paints a page in about a second."
        >
          <div className="flex min-w-0 flex-col gap-1.5">
            <Select label="Colorizer" value={provider?.id ?? ""} options={providerOptions(providers)} onChange={(colorizationModel) => update({ colorizationModel })} />
            {repo && <p className="truncate text-xs leading-4 text-fg-3" title={provider?.weights[0]}>Runs {repo}</p>}
          </div>
        </PreferenceRow>
      )}
      {mode !== "off" && provider && installed && (
        <PreferenceRow title="Model" description="Paints the page. Lists the installed models that edit images, with a colorizer LoRA if it needs one.">
          <InstalledModelSelect providerId={provider.id} builtIn={provider.weights.length > 0} value={typeof settings.model === "string" ? settings.model : ""} onChange={setModel} />
        </PreferenceRow>
      )}
      {mode !== "off" && provider && provider.runtimes.length > 1 && (
        <PreferenceRow title="Runs on" description="This computer, or one of your workers, such as a Colab or Kaggle notebook (Settings, Workers). A LoRA is sent to the worker the first time.">
          <RuntimeSelect provider={provider} draft={draft} update={update} />
        </PreferenceRow>
      )}
    </PreferenceSection>
  );
}

function ColorizationOptions({ providers, draft, update }: { providers: ProviderInfo[]; draft: Config; update: (patch: Partial<Config>) => void }) {
  if ((draft.colorization || "off") === "off") return null;
  const provider = providers.find((p) => p.id === draft.colorizationModel) ?? providers[0];
  return provider ? <SchemaSection provider={provider} map="processorJson" draft={draft} update={update} title="Colorization options" omit={["model"]} /> : null;
}

function Pipeline({ draft, update }: { draft: Config; update: (patch: Partial<Config>) => void }) {
  const ws = useWorkspace();
  const caps = ws.capabilities;
  const byStage = (stage: StageName) => caps?.providers.filter((p) => p.stage === stage) ?? [];
  const forStage = (stage: string) => caps?.providers.filter((p) => p.stage === stage) ?? [];
  const watermarkers = forStage("watermarks");
  const censorDetectors = forStage("censor_detection");
  const decensors = forStage("decensor");
  const colorizers = forStage("colorization");
  const devices: Option[] = [
    { value: "auto", label: `Automatic (${caps?.device?.description ?? "best available"})` },
    ...(caps?.devices ?? []).map((d) => ({
      value: d.backend === "cpu" ? "cpu" : `${d.backend}:${d.index}`,
      label: d.backend === "cpu" ? "CPU" : `${d.backend.toUpperCase()}:${d.index}`,
      detail: d.description,
    })),
  ];
  return (
    <PreferencePage title="Pipeline" description="The device, the models each stage uses, and how pages are stored.">
      {features.hardware && <PreferenceSection title="Hardware">
        <PreferenceRow title="Device" description="Where models run. Automatic picks the fastest available.">
          <Select label="Device" value={draft.device} options={devices} onChange={(device) => update({ device })} />
        </PreferenceRow>
        <PreferenceRow title="Unload idle models" description="Frees GPU and system memory once no stage has used the models for this long. The next run loads them again. Empty keeps them loaded.">
          <NumberField
            label="Unload idle models after"
            value={draft.idleUnloadMinutes || null}
            placeholder="Never"
            min={1}
            max={1440}
            step={5}
            suffix={<span className="pr-1.5 text-xs text-fg-3">min</span>}
            onCommit={(minutes) => update({ idleUnloadMinutes: minutes ?? 0 })}
          />
        </PreferenceRow>
      </PreferenceSection>}
      <PreferenceSection title="Vision models">
        {VISION.map(({ stage, title, description }) => {
          const providers = byStage(stage);
          const provider = providers.find((p) => p.id === draft[stage]);
          return (
            <PreferenceRow key={stage} title={title} description={description}>
              <div className={CONTROL_PAIR}>
                <Select label={`${title} model`} value={draft[stage]} options={providerOptions(providers)} onChange={(id) => update({ [stage]: id } as Partial<Config>)} />
                <RuntimeSelect provider={provider} draft={draft} update={update} />
              </div>
            </PreferenceRow>
          );
        })}
        <FillModelRow providers={byStage("inpainting")} draft={draft} update={update} />
      </PreferenceSection>
      {features.optionalStages && (
        <>
          <SoundEffectsSection providers={byStage("inpainting")} draft={draft} update={update} />
          <WatermarksSection providers={watermarkers} draft={draft} update={update} />
          <CensorshipSection detectors={censorDetectors} models={decensors} draft={draft} update={update} />
          <ColorizationSection providers={colorizers} draft={draft} update={update} />
        </>
      )}
      {VISION.map(({ stage }) => {
        const provider = byStage(stage).find((p) => p.id === draft[stage]);
        if (!provider) return null;
        return <SchemaSection key={stage} provider={provider} map="processorJson" draft={draft} update={update} title={`${provider.name} options`} />;
      })}
      {(() => {
        // A separate fill model has its own options; the same model shares the inpainting ones.
        const provider = draft.fill && draft.fill !== draft.inpainting ? byStage("inpainting").find((p) => p.id === draft.fill) : undefined;
        return provider && <SchemaSection provider={provider} map="processorJson" draft={draft} update={update} title={`${provider.name} options`} />;
      })()}
      {(() => {
        // A redraw model of its own has its own options; one shared with inpainting or fill shows them above.
        const id = draft.soundEffects === "redraw" ? draft.soundEffectsModel : "";
        const provider = id && id !== draft.inpainting && id !== draft.fill ? byStage("inpainting").find((p) => p.id === id) : undefined;
        return provider && <SchemaSection provider={provider} map="processorJson" draft={draft} update={update} title={`${provider.name} options`} />;
      })()}
      {features.optionalStages && <CensorshipOptions detectors={censorDetectors} models={decensors} draft={draft} update={update} />}
      {features.optionalStages && <ColorizationOptions providers={colorizers} draft={draft} update={update} />}
      {features.hardware && <PreferenceSection title="Storage" description="Where models are kept, and how pages are stored. JPEG and WebP pages are never re-encoded.">
        <ModelsFolderRow />
        <PreferenceRow
          title="Compress PNG pages losslessly"
          description="Stores PNG pages you add or download as lossless WebP: about 15% smaller, identical pixels. Importing a chapter takes about a second longer. Applies to new pages."
        >
          <Switch label="Compress PNG pages losslessly" checked={draft.losslessPages} onChange={(losslessPages) => update({ losslessPages })} />
        </PreferenceRow>
      </PreferenceSection>}
    </PreferencePage>
  );
}

/** The models folder and its drive's space; changing it can move the installed models along. */
function ModelsFolderRow() {
  const ws = useWorkspace();
  const { storage, setStorage } = useModelsStorage(() => void ws.refreshModels());
  return (
    <PreferenceRow title="Models folder" description="Downloads go here and every model loads from here." align="start">
      {storage ? (
        <div className="flex min-w-0 flex-col gap-2">
          <StorageBar storage={storage} />
          <ModelsFolder storage={storage} onChange={setStorage} />
          <StorageBreakdown storage={storage} />
        </div>
      ) : (
        <span className="text-xs leading-4 text-fg-3">Loading.</span>
      )}
    </PreferenceRow>
  );
}

/** A form for a provider's settings, generated from its JSON schema. */
function SchemaSection({
  provider,
  map,
  draft,
  update,
  title,
  description,
  action,
  omit = [],
}: {
  provider: ProviderInfo;
  map: "processorJson" | "providersJson";
  draft: Config;
  update: (patch: Partial<Config>) => void;
  title: string;
  description?: string;
  action?: ReactNode;
  /** Fields a section above already shows. */
  omit?: string[];
}) {
  const schema = parseJson(provider.settingsSchemaJson) as { properties?: Record<string, SchemaProperty> };
  // Fields for one runtime (a worker's address, an attached server) show only while it is selected.
  const runtime = selectedRuntime(provider, draft);
  // Urakatsu Cloud runs its models with its own settings: the model's options do not apply there.
  if (map === "processorJson" && runtime === CLOUD) return null;
  // A model assigned to one of the app's workers needs no address of its own.
  const assigned = runtime === REMOTE && assignedWorker(provider, draft) !== undefined;
  const fields = Object.entries(schema.properties ?? {}).filter(
    ([key, property]) => key !== "translation" && !omit.includes(key) && (!property.runtimes || (property.runtimes.includes(runtime) && !(assigned && property.runtimes.includes(REMOTE)))),
  );
  if (fields.length === 0) return null;
  const values = { ...parseJson(provider.defaultsJson), ...parseJson(draft[map][provider.id]) };
  delete values.translation;
  const set = (key: string, value: unknown) => {
    const next = { ...parseJson(draft[map][provider.id]), [key]: value };
    if (value === null || value === "") delete next[key];
    update({ [map]: { ...draft[map], [provider.id]: JSON.stringify(next) } } as Partial<Config>);
  };
  return (
    <PreferenceSection title={title} description={description} action={action}>
      {fields.map(([key, property]) => (
        <PreferenceRow key={key} title={FIELD_TITLES[key] ?? property.title ?? key} description={FIELD_DESCRIPTIONS[key] ?? property.description} align={schemaType(property) === "string" && key.includes("prompt") ? "start" : "center"}>
          {key === "model" ? (
            <InstalledModelSelect providerId={provider.id} builtIn={provider.weights.length > 0} value={typeof values.model === "string" ? values.model : ""} onChange={(value) => set("model", value || null)} />
          ) : key === "lora" ? (
            <LoraField builtIn={provider.stage === "decensor"} value={typeof values.lora === "string" ? values.lora : ""} onChange={(value) => set("lora", value || null)} />
          ) : (
            <SchemaField name={key} property={property} value={values[key]} onChange={(value) => set(key, value)} />
          )}
        </PreferenceRow>
      ))}
    </PreferenceSection>
  );
}

/** The LoRAs in the models folder, or any path typed in. */
function LoraField({ builtIn, value, onChange }: { builtIn: boolean; value: string; onChange: (value: string) => void }) {
  const [loras, setLoras] = useState<LocalLora[]>([]);
  useEffect(() => {
    catalog.loras().then(setLoras, () => undefined);
  }, []);
  const empty = builtIn ? "Built-in bar LoRA" : "No LoRA";
  const options: AutocompleteOption[] = [
    { value: "", label: empty, detail: builtIn ? "Klein 9B" : undefined },
    ...loras.map((lora) => ({ value: lora.path, label: lora.name, detail: formatBytes(lora.size) })),
  ];
  return <Autocomplete label="LoRA" value={value} options={options} placeholder={empty} onChange={onChange} />;
}

function InstalledModelSelect({ providerId, builtIn, value, onChange }: { providerId: string; builtIn: boolean; value: string; onChange: (value: string) => void }) {
  const ws = useWorkspace();
  const installed = useContext(InstalledContext).filter((m) => m.usable_by.some((u) => u.provider === providerId));
  const options: Option[] = [
    { value: "", label: builtIn ? "Built-in default" : "Pick an installed model" },
    ...installed.map((m) => ({ value: m.id, label: `${m.repo.split("/").pop()}${m.variant ? ` ${m.variant}` : ""}`, detail: m.compatibility?.status === "needs_update" ? "Needs newer runtime" : RUNTIME_LABEL[m.runtime] })),
  ];
  if (value && !installed.some((m) => m.id === value)) options.push({ value, label: value, detail: "Not installed" });
  return (
    <div className={CONTROL_PAIR}>
      <Select label="Model" value={value} options={options} onChange={onChange} />
      <Button variant="outline" onClick={() => ws.setModelsOpen(true)}>
        <Boxes size={14} /> Find
      </Button>
    </div>
  );
}

// Pydantic titles come from field names ("Api Key"); a few read better spelled out.
const FIELD_TITLES: Record<string, string> = {
  lora: "LoRA",
  lora_strength: "LoRA strength",
  api_key: "API key",
  base_url: "Base URL",
  cfg_scale: "Guidance scale",
  model: "Model",
  remote_url: "Worker URL",
  remote_api_key: "Worker token",
  server_url: "Server URL",
  server_api_key: "Server API key",
};
const FIELD_DESCRIPTIONS: Record<string, string> = { api_key: "Separate several keys with commas to rotate between them." };

// Mirrors ``credentials`` in remote/base.py: keys split on commas, semicolons or whitespace.
function apiKeyCount(value: unknown): number {
  return typeof value === "string" ? new Set(value.split(/[\s,;]+/).filter(Boolean)).size : 0;
}

interface SchemaProperty {
  type?: string;
  anyOf?: { type?: string }[];
  title?: string;
  description?: string;
  enum?: string[];
  runtimes?: string[];
}

function schemaType(property: SchemaProperty): string {
  return property.type ?? property.anyOf?.find((t) => t.type && t.type !== "null")?.type ?? "string";
}

function SchemaField({ name, property, value, onChange }: { name: string; property: SchemaProperty; value: unknown; onChange: (value: unknown) => void }) {
  const type = schemaType(property);
  const label = property.title ?? name;
  if (type === "number" || type === "integer") {
    return <NumberField label={label} stepper={false} value={typeof value === "number" ? value : null} placeholder="Default" step={type === "integer" ? 1 : 0.01} onCommit={(next) => onChange(next)} />;
  }
  if (type === "boolean") return <Switch label={label} checked={!!value} onChange={onChange} />;
  if (property.enum) {
    return <Select label={label} value={String(value ?? "")} options={property.enum.map((v) => ({ value: v, label: v }))} onChange={onChange} />;
  }
  const secret = /key|secret|token|password/i.test(name);
  if (secret) return <SecretInput label={label} value={String(value ?? "")} onChange={(next) => onChange(next || null)} />;
  if (name.includes("prompt")) {
    return <CommitTextarea label={label} value={String(value ?? "")} onCommit={(next) => onChange(next || null)} />;
  }
  return <CommitInput label={label} value={String(value ?? "")} placeholder={name.includes("url") ? "https://" : "Default"} onCommit={(next) => onChange(next || null)} />;
}

function CommitInput({ label, value, placeholder, onCommit, type = "text" }: { label: string; value: string; placeholder?: string; onCommit: (value: string) => void; type?: string }) {
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  return <Input type={type} aria-label={label} value={text} placeholder={placeholder} onChange={(e) => setText(e.target.value)} onBlur={() => text !== value && onCommit(text.trim())} />;
}

function CommitTextarea({ label, value, onCommit, placeholder }: { label: string; value: string; onCommit: (value: string) => void; placeholder?: string }) {
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  return <Textarea aria-label={label} value={text} placeholder={placeholder} onChange={(e) => setText(e.target.value)} onBlur={() => text !== value && onCommit(text)} />;
}

function SecretInput({ label, value, onChange }: { label: string; value: string; onChange: (value: string) => void }) {
  const [shown, setShown] = useState(false);
  return (
    <div className="flex gap-0.5">
      <CommitInput label={label} type={shown ? "text" : "password"} value={value} placeholder="Not set" onCommit={onChange} />
      <Button type="button" variant="ghost" size="icon-sm" className="shrink" aria-label={shown ? `Hide ${label}` : `Show ${label}`} onClick={() => setShown((s) => !s)}>
        {shown ? <EyeOff size={14} /> : <Eye size={14} />}
      </Button>
    </div>
  );
}

// ---- providers ---------------------------------------------------------------------------------

function Providers({ draft, update }: { draft: Config; update: (patch: Partial<Config>) => void }) {
  const ws = useWorkspace();
  const remote = (ws.capabilities?.providers ?? [])
    .filter((p) => p.stage === "translation" && p.id !== "local" && !p.id.startsWith(PRESET_PREFIX))
    .sort((a, b) => Number(b.id === CLOUD_PROVIDER) - Number(a.id === CLOUD_PROVIDER));
  const presets = Object.keys(draft.providersJson).filter((id) => id.startsWith(PRESET_PREFIX) && id.length > PRESET_PREFIX.length);
  const addPreset = () => {
    let n = presets.length + 1;
    while (draft.providersJson[`${PRESET_PREFIX}preset-${n}`] !== undefined) n += 1;
    update({ providersJson: { ...draft.providersJson, [`${PRESET_PREFIX}preset-${n}`]: JSON.stringify({ name: `Preset ${n}` }) } });
  };
  return (
    <PreferencePage title="Providers" description="Keys and endpoints for hosted translation services. Keys are stored in your local settings file.">
      {remote.map((provider) => {
        const settings = parseJson(draft.providersJson[provider.id]);
        const keys = apiKeyCount(settings.api_key);
        return (
          <Fragment key={provider.id}>
            <SchemaSection
              provider={provider}
              map="providersJson"
              draft={draft}
              update={update}
              title={provider.name}
              description={provider.description}
              action={
                <div className="flex items-center gap-2">
                  {provider.id === CLOUD_PROVIDER && (
                    <a className={buttonVariants({ variant: "ghost", size: "sm" })} href={CLOUD_KEYS_URL} target="_blank" rel="noreferrer">
                      Get a key
                    </a>
                  )}
                  {provider.id === OPENAI_COMPATIBLE && (
                    <Button variant="ghost" size="sm" onClick={addPreset}>
                      <Plus size={14} /> Add preset
                    </Button>
                  )}
                  <Badge tone={keys > 0 ? "success" : "neutral"}>{keys > 1 ? `${keys} keys` : keys === 1 ? "Configured" : "Not configured"}</Badge>
                </div>
              }
            />
            {provider.id === OPENAI_COMPATIBLE && presets.map((id) => <PresetSection key={id} id={id} draft={draft} update={update} />)}
          </Fragment>
        );
      })}
    </PreferencePage>
  );
}

const OPENAI_COMPATIBLE = "openai-compatible";
const PRESET_PREFIX = `${OPENAI_COMPATIBLE}:`;

function PresetSection({ id, draft, update }: { id: string; draft: Config; update: (patch: Partial<Config>) => void }) {
  const settings = parseJson(draft.providersJson[id]);
  const name = typeof settings.name === "string" && settings.name ? settings.name : id.slice(PRESET_PREFIX.length);
  const keys = apiKeyCount(settings.api_key);
  const set = (key: string, value: string | null) => {
    const next = { ...settings, [key]: value };
    if (!value) delete next[key];
    update({ providersJson: { ...draft.providersJson, [id]: JSON.stringify(next) } });
  };
  const remove = async () => {
    if (!(await confirm({ title: `Remove the ${name} preset?`, description: "Its base URL and keys are deleted from your settings.", action: "Remove", danger: true }))) return;
    const providersJson = { ...draft.providersJson };
    delete providersJson[id];
    const translation = draft.translation;
    update({ providersJson, ...(translation?.provider === id ? { translation: { ...translation, provider: OPENAI_COMPATIBLE } } : {}) });
  };
  return (
    <PreferenceSection
      title={name}
      description="OpenAI-compatible preset"
      action={
        <div className="flex items-center gap-2">
          <Button variant="ghost" size="sm" onClick={() => void remove()}>
            <Trash2 size={14} /> Remove
          </Button>
          <Badge tone={settings.base_url ? "success" : "neutral"}>{settings.base_url ? (keys > 1 ? `${keys} keys` : "Configured") : "No base URL"}</Badge>
        </div>
      }
    >
      <PreferenceRow title="Name" description="How the preset appears in the provider list.">
        <CommitInput label="Preset name" value={typeof settings.name === "string" ? settings.name : ""} placeholder={name} onCommit={(next) => set("name", next || null)} />
      </PreferenceRow>
      <PreferenceRow title="Base URL" description="The server's OpenAI API root, usually ending in /v1.">
        <CommitInput label="Base URL" value={typeof settings.base_url === "string" ? settings.base_url : ""} placeholder="http://localhost:11434/v1" onCommit={(next) => set("base_url", next || null)} />
      </PreferenceRow>
      <PreferenceRow title="API key" description="Optional. Separate several keys with commas to rotate between them.">
        <SecretInput label="API key" value={typeof settings.api_key === "string" ? settings.api_key : ""} onChange={(next) => set("api_key", next || null)} />
      </PreferenceRow>
    </PreferenceSection>
  );
}

// ---- translation -------------------------------------------------------------------------------

const GENERATION: { key: string; title: string; integer?: boolean; min?: number; max?: number; step?: number }[] = [
  { key: "temperature", title: "Temperature", min: 0, max: 2, step: 0.05 },
  { key: "top_p", title: "Top P", min: 0, max: 1, step: 0.01 },
  { key: "top_k", title: "Top K", integer: true, min: 0 },
  { key: "min_p", title: "Min P", min: 0, max: 1, step: 0.01 },
  { key: "max_tokens", title: "Max tokens", integer: true, min: 1 },
  { key: "repeat_penalty", title: "Repeat penalty", min: 0, step: 0.05 },
  { key: "frequency_penalty", title: "Frequency penalty", min: -2, max: 2, step: 0.05 },
  { key: "presence_penalty", title: "Presence penalty", min: -2, max: 2, step: 0.05 },
];

// TranslationConfig.prompt_size (urakatsu/core/config.py PROMPT_SIZES).
const PROMPT_SIZES: Option[] = [
  { value: "lean", label: "Lean", detail: "~1k tokens · 1024 px" },
  { value: "balanced", label: "Balanced", detail: "~2.5k tokens · 1536 px" },
  { value: "full", label: "Full", detail: "~6k tokens · 2048 px" },
];

function Translation({ draft, update }: { draft: Config; update: (patch: Partial<Config>) => void }) {
  const ws = useWorkspace();
  const translation = draft.translation!;
  const providers = (ws.capabilities?.providers ?? []).filter((p) => p.stage === "translation");
  const provider = providers.find((p) => p.id === translation.provider);
  const models = ws.translationModels.filter((m) => m.provider === translation.provider);
  const model = models.find((m) => m.model === translation.model);
  const generation = parseJson(draft.generationJson);
  const setGeneration = (key: string, value: unknown) => {
    const next = { ...generation, [key]: value };
    if (value === null) delete next[key];
    update({ generationJson: JSON.stringify(next) });
  };
  const chooseModel = (choice?: TranslationModel, providerId = translation.provider) =>
    update({
      translation: {
        ...translation,
        provider: providerId,
        model: choice?.model ?? "",
        quantization: choice?.quantizations[0]?.id ?? "",
        vision: !!choice?.vision,
        reasoning: !!choice?.reasoning,
      },
    });
  const languages: Option[] = useMemo(
    () => (ws.capabilities?.languages.length ? ws.capabilities.languages.map((l) => ({ value: l.tag, label: l.name, detail: l.tag })) : [{ value: draft.targetLanguage, label: draft.targetLanguage }]),
    [ws.capabilities, draft.targetLanguage],
  );

  return (
    <PreferencePage title="Translation" description="The model that translates, the language it writes, and how it samples.">
      <PreferenceSection title="Model">
        <PreferenceRow title="Provider" description="A local model, or a hosted service set up under Providers.">
          <div className={CONTROL_PAIR}>
            <Select
              label="Translation provider"
              value={translation.provider}
              options={providerOptions(providers)}
              onChange={(id) => chooseModel(ws.translationModels.find((m) => m.provider === id), id)}
            />
            <RuntimeSelect provider={provider} draft={draft} update={update} />
          </div>
        </PreferenceRow>
        <PreferenceRow title="Translation model" description={translation.provider === "local" ? "Install more GGUF chat models on the Models page." : undefined}>
          {models.length > 0 ? (
            <Select
              label="Translation model"
              value={translation.model}
              options={models.map((m) => ({ value: m.model, label: m.name || m.model, detail: [m.vision && "Vision", m.reasoning && "Reasoning"].filter(Boolean).join(" · ") || undefined }))}
              onChange={(id) => chooseModel(models.find((m) => m.model === id))}
            />
          ) : (
            <CommitInput label="Model ID" value={translation.model} placeholder="Model ID" onCommit={(id) => update({ translation: { ...translation, model: id } })} />
          )}
        </PreferenceRow>
        {model && model.quantizations.length > 0 && (
          <PreferenceRow title="Quantization" description="Smaller files load faster; larger ones translate better.">
            <Select
              label="Quantization"
              value={translation.quantization}
              options={model.quantizations.map((q) => ({ value: q.id, label: q.name, detail: q.downloaded ? "Downloaded" : undefined }))}
              onChange={(quantization) => update({ translation: { ...translation, quantization } })}
            />
          </PreferenceRow>
        )}
      </PreferenceSection>
      {provider?.id === "local" && selectedRuntime(provider, draft) === REMOTE && (
        <SchemaSection provider={provider} map="providersJson" draft={draft} update={update} title="Worker" description="Where the model runs when no worker from Settings, Workers is picked." omit={["model"]} />
      )}
      <PreferenceSection title="Output">
        <PreferenceRow title="Target language">
          <Select label="Target language" value={draft.targetLanguage} options={languages} onChange={(targetLanguage) => update({ targetLanguage })} />
        </PreferenceRow>
        <PreferenceRow title="Instructions" description="Added to every translation prompt." align="start">
          <CommitTextarea label="Instructions" value={draft.instructions} placeholder="Keep honorifics. Translate sound effects." onCommit={(instructions) => update({ instructions })} />
        </PreferenceRow>
        <PreferenceRow title="Prompt size" description="How much each page sends besides its text: project knowledge and the page image. Smaller costs less with a paid service; local models are capped to fit either way.">
          <Select label="Prompt size" value={draft.promptSize || "balanced"} options={PROMPT_SIZES} onChange={(promptSize) => update({ promptSize })} />
        </PreferenceRow>
      </PreferenceSection>
      <PreferenceSection title="Sampling" description="Empty fields use the model's defaults.">
        {GENERATION.map(({ key, title, integer, min, max, step }) => (
          <PreferenceRow key={key} title={title}>
            <NumberField
              label={title}
              stepper={false}
              value={typeof generation[key] === "number" ? (generation[key] as number) : null}
              placeholder="Default"
              min={min}
              max={max}
              step={integer ? 1 : step}
              onCommit={(value) => setGeneration(key, value)}
            />
          </PreferenceRow>
        ))}
      </PreferenceSection>
      <PreferenceSection title="Capabilities">
        <PreferenceRow title="Reasoning" description="Let models that support it think before answering. Slower.">
          <Switch label="Reasoning" checked={!!generation.reasoning} onChange={(on) => setGeneration("reasoning", on)} />
        </PreferenceRow>
        <PreferenceRow title="Vision" description="Send the page image with the text, for models that accept images.">
          <Switch label="Vision" checked={generation.vision !== false} onChange={(on) => setGeneration("vision", on)} />
        </PreferenceRow>
      </PreferenceSection>
    </PreferencePage>
  );
}

// ---- typesetting -------------------------------------------------------------------------------

const STYLE_WEIGHTS: Option[] = [{ value: "", label: "Auto" }, ...[100, 200, 300, 400, 500, 600, 700, 800, 900].map((w) => ({ value: String(w), label: String(w) }))];
const STYLE_SLANTS: Option[] = [
  { value: "", label: "Auto" },
  { value: "italic", label: "Italic" },
  { value: "upright", label: "Upright" },
];

/** Each lettering style's font, weight and slant for one script. What a style leaves on Auto is
 *  Dialogue's; what Dialogue leaves is the default fonts'. */
function LetteringStyles({ draft, update }: { draft: Config; update: (patch: Partial<Config>) => void }) {
  const [script, setScript] = useState("Latn");
  const [all, setAll] = useState(false);
  const styles = useMemo(() => parseStyles(draft.stylesJson), [draft.stylesJson]);
  const shown = all ? [...COMMON_STYLES, ...LETTERING_STYLES.filter((style) => !COMMON_STYLES.includes(style))] : COMMON_STYLES;
  useFontFaces(shown.map((style) => styleFace(styles, style, script).family));
  const set = (style: string, patch: StyleFace) => {
    const face: StyleFace = { ...styles[style]?.[script], ...patch };
    if (!face.family) delete face.family;
    if (face.weight === undefined) delete face.weight;
    if (face.italic === undefined) delete face.italic;
    update({ stylesJson: JSON.stringify({ ...styles, [style]: { ...styles[style], [script]: face } }) });
  };
  return (
    <PreferenceSection title="Lettering styles" description="The font each kind of line is set in. A style left on Auto takes Dialogue's font, weight and slant.">
      <div className={cn(PREF_ROW, "items-center")}>
        <p className="font-medium">Script</p>
        <div className={CONTROL_PAIR}>
          <Select label="Script" value={script} options={SCRIPTS} onChange={setScript} />
          <Button variant="outline" disabled={!draft.defaultStylesJson || draft.stylesJson === draft.defaultStylesJson} onClick={() => update({ stylesJson: draft.defaultStylesJson })}>
            Restore defaults
          </Button>
        </div>
      </div>
      {shown.map((style) => {
        const own = styles[style]?.[script] ?? {};
        const inherited = styleFace(styles, style === DEFAULT_STYLE ? undefined : DEFAULT_STYLE, script);
        return (
          <div key={style} className={cn(PREF_ROW, "items-center")}>
            <p className="font-medium">{styleLabel(style)}</p>
            <div className="flex min-w-0 items-center gap-1">
              <div className="min-w-0 flex-1">
                <FontPicker
                  value={own.family ?? ""}
                  placeholder="Default fonts"
                  defaultFont={style === DEFAULT_STYLE ? undefined : inherited.family}
                  onChange={(family) => set(style, { family: family || undefined })}
                />
              </div>
              <Select
                size="sm"
                className="w-[76px] flex-none"
                label={`${styleLabel(style)} weight`}
                value={own.weight === undefined ? "" : String(own.weight)}
                options={STYLE_WEIGHTS}
                onChange={(weight) => set(style, { weight: weight ? Number(weight) : undefined })}
              />
              <Select
                size="sm"
                className="w-[88px] flex-none"
                label={`${styleLabel(style)} slant`}
                value={own.italic === undefined ? "" : own.italic ? "italic" : "upright"}
                options={STYLE_SLANTS}
                onChange={(slant) => set(style, { italic: slant ? slant === "italic" : undefined })}
              />
            </div>
          </div>
        );
      })}
      <div className="py-2">
        <Button variant="ghost" onClick={() => setAll(!all)}>
          {all ? "Show the common styles" : "Show all styles"}
        </Button>
      </div>
    </PreferenceSection>
  );
}

function Typesetting({ draft, update }: { draft: Config; update: (patch: Partial<Config>) => void }) {
  const ws = useWorkspace();
  const [adding, setAdding] = useState("");
  const families = draft.fontFamilies;
  useFontFaces(families);
  const set = (next: string[]) => update({ fontFamilies: next });
  const move = (index: number, delta: number) => {
    const next = [...families];
    const [item] = next.splice(index, 1);
    next.splice(index + delta, 0, item);
    set(next);
  };
  const matching = (draft.lettering || "match") !== "off";
  const letteringProviders = (ws.capabilities?.providers ?? []).filter((p) => p.stage === "lettering");
  const letteringModel = draft.letteringModel || "urakatsu-styler";
  const currentLettering = letteringProviders.find((p) => p.id === letteringModel);
  return (
    <PreferencePage title="Typesetting" description="Fonts used for translated text when a block does not choose one.">
      <PreferenceSection title="Lettering">
        <PreferenceRow
          title="Match the original's lettering"
          description="Reads what kind of typeface each line is lettered in, and how heavy, and sets its translation in the matching style. Runs after text recognition; Run Lettering in the stage menu does it for pages that are already read."
        >
          <Switch label="Match the original's lettering" checked={matching} onChange={(on) => update({ lettering: on ? "match" : "off" })} />
        </PreferenceRow>
        {matching && letteringProviders.length > 0 && (
          <PreferenceRow
            title="Model"
            description={currentLettering?.description || "Reads typeface styles and optional layer effects from each text block."}
          >
            <div className={CONTROL_PAIR}>
              <Select
                label="Lettering model"
                value={letteringModel}
                options={providerOptions(letteringProviders)}
                onChange={(letteringModel) => update({ letteringModel })}
              />
              <RuntimeSelect provider={currentLettering} draft={draft} update={update} />
            </div>
          </PreferenceRow>
        )}
      </PreferenceSection>
      <LetteringStyles draft={draft} update={update} />
      <PreferenceSection title="Default fonts" description="For text without a lettering style, and for characters a style's font lacks. Tried in order; the first font with the needed characters is used.">
        {families.length === 0 && <p className="py-3 text-fg-2 shadow-[inset_0_-1px_0_var(--border-soft)]">No default fonts. The renderer falls back to system fonts.</p>}
        {families.map((family, index) => (
          <div key={family} className={cn(PREF_ROW, "items-center")}>
            <p className="font-medium" style={{ fontFamily: `"${family}"` }}>
              <span className="mr-2 font-sans text-fg-3 tabular-nums">{index + 1}</span>
              {family}
            </p>
            <div className="flex min-w-0 items-center justify-end gap-0.5">
              <Button variant="ghost" size="icon-sm" aria-label={`Move ${family} up`} disabled={index === 0} onClick={() => move(index, -1)}>
                <ArrowUp size={14} />
              </Button>
              <Button variant="ghost" size="icon-sm" aria-label={`Move ${family} down`} disabled={index === families.length - 1} onClick={() => move(index, 1)}>
                <ArrowDown size={14} />
              </Button>
              <Button variant="ghost" size="icon-sm" aria-label={`Remove ${family}`} onClick={() => set(families.filter((f) => f !== family))}>
                <X size={14} />
              </Button>
            </div>
          </div>
        ))}
        <div className={cn(PREF_ROW, "items-center")}>
          <p className="font-medium">Add font</p>
          <div className={CONTROL_PAIR}>
            <FontPicker value={adding} placeholder="Choose a font" onChange={setAdding} />
            <Button
              variant="outline"
              disabled={!adding || families.includes(adding)}
              onClick={() => {
                set([...families, adding]);
                setAdding("");
              }}
            >
              <Plus size={14} /> Add
            </Button>
          </div>
        </div>
      </PreferenceSection>
    </PreferencePage>
  );
}

// ---- shortcuts ---------------------------------------------------------------------------------

const ACTION_LABELS: Partial<Record<ShortcutAction, string>> = {
  fit: "Fit page to view",
  undo: "Undo",
  redo: "Redo",
  free_transform: "Free transform (perspective)",
  nudge_left: "Move left",
  nudge_right: "Move right",
  nudge_up: "Move up",
  nudge_down: "Move down",
  brush_smaller: "Smaller brush",
  brush_larger: "Larger brush",
  bigger_type: "Larger text",
  smaller_type: "Smaller text",
  align_start: "Align left (top in a column)",
  align_center: "Align center (middle in a column)",
  align_end: "Align right (bottom in a column)",
  tighter_leading: "Tighter leading",
  looser_leading: "Looser leading",
  tighter_tracking: "Tighter tracking",
  looser_tracking: "Looser tracking",
};

const shortcutLabel = (action: ShortcutAction) => ACTION_LABELS[action] ?? TOOL_INFO[action as keyof typeof TOOL_INFO].label;

// Keys the canvas uses that are not configurable; a custom shortcut on one of them is flagged.
const FIXED_KEYS: Record<string, string> = {
  space: "panning (hold Space)",
  delete: "deleting the selected block",
  backspace: "deleting the selected block",
  escape: "clearing the selection",
  "1": "the Source view",
  "2": "the Layers view",
  "3": "the Rendered view",
};

const SHORTCUT_GROUPS: { title: string; description?: string; actions: readonly ShortcutAction[] }[] = [
  { title: "Editing", actions: ["undo", "redo", "free_transform"] },
  { title: "Tools", actions: [...TOOLS, "fit"] },
  { title: "Brush", description: "Size steps by about a tenth, with the brush, eraser or remove tool.", actions: BRUSH_SIZES },
  { title: "Text", description: "For the selected text block, also while you type into it on the canvas. Size steps by 1, leading by 2 pixels, tracking by 20.", actions: TYPE_KEYS },
  { title: "Move selected block", description: "Hold Shift to move 10 pixels. With no block selected, these keys scroll the canvas.", actions: NUDGES },
];

const REFERENCE: [string, string][] = [
  ["Scroll wheel", "Scroll the canvas"],
  ["Shift + scroll wheel", "Scroll the canvas sideways"],
  [`${MOD_NAME} + scroll wheel, or pinch`, "Zoom at the pointer"],
  ["Alt + scroll wheel", "Brush size, with a brush tool"],
  ["Space + drag", "Pan the canvas"],
  ["R, then drag around the page", "Rotate the view (Shift snaps to 15°; Esc or a double click resets it)"],
  ["Shift + drag a block", "Keep the move along an axis or a diagonal"],
  ["Alt + drag a block", "Copy the block where it is dropped"],
  [`${MOD_NAME} + drag text being typed, or drag just outside it`, "Move the text"],
  ["Triple-click, four clicks, in text being typed", "Select a line, a paragraph"],
  ["Tab, in text being typed", "A tab, going on to the next tab stop every 4 ems"],
  ["Delete or Backspace", "Delete the selected block"],
  ["Esc", "Clear the selection"],
  ["1, 2, 3", "Source, Layers and Rendered views"],
];

function Shortcuts() {
  const ws = useWorkspace();
  const actions = Object.keys(DEFAULT_SHORTCUTS) as ShortcutAction[];
  const changed = actions.some((action) => ws.shortcuts[action] !== DEFAULT_SHORTCUTS[action]);
  const clashWith = (action: ShortcutAction): string | undefined => {
    const binding = ws.shortcuts[action];
    const other = actions.find((a) => a !== action && ws.shortcuts[a] === binding);
    if (other) return `Also used for ${shortcutLabel(other).toLowerCase()}.`;
    if (FIXED_KEYS[binding]) return `Also used for ${FIXED_KEYS[binding]}.`;
    return undefined;
  };
  return (
    <PreferencePage title="Shortcuts" description="Keys for the canvas. Click a shortcut, then press the keys you want; Esc cancels. They are stored in this browser.">
      {SHORTCUT_GROUPS.map((group, index) => (
        <PreferenceSection
          key={group.title}
          title={group.title}
          description={group.description}
          action={
            index === 0 ? (
              <Button variant="outline" size="sm" disabled={!changed} onClick={() => actions.forEach((action) => ws.setShortcut(action, DEFAULT_SHORTCUTS[action]))}>
                <Trash2 size={14} /> Reset to defaults
              </Button>
            ) : undefined
          }
        >
          {group.actions.map((action) => {
            const clash = clashWith(action);
            const note = action === "redo" && ws.shortcuts.redo === DEFAULT_SHORTCUTS.redo ? `${MOD_NAME}+Y also redoes.` : undefined;
            return (
              <PreferenceRow key={action} title={shortcutLabel(action)} description={clash ?? note}>
                <ShortcutRecorder label={shortcutLabel(action)} value={ws.shortcuts[action]} invalid={!!clash} onChange={(binding) => ws.setShortcut(action, binding)} />
              </PreferenceRow>
            );
          })}
        </PreferenceSection>
      ))}
      <PreferenceSection title="Mouse and fixed keys" description="These work everywhere on the canvas and cannot be changed.">
        {REFERENCE.map(([keys, what]) => (
          <PreferenceRow key={keys} title={what}>
            <span className="block text-right font-mono text-xs leading-4 text-fg-2">{keys}</span>
          </PreferenceRow>
        ))}
      </PreferenceSection>
    </PreferencePage>
  );
}

/** A shortcut that records the next key press when clicked. */
function ShortcutRecorder({ label, value, invalid, onChange }: { label: string; value: string; invalid: boolean; onChange: (binding: string) => void }) {
  const [recording, setRecording] = useState(false);
  return (
    <button
      type="button"
      className={cn(
        "ml-auto flex h-7 min-w-[96px] cursor-pointer items-center justify-center rounded-control bg-surface px-2 text-xs leading-4 font-medium text-fg transition-colors duration-[20ms] ease-in hover:bg-hover focus-visible:shadow-focus focus-visible:outline-none aria-[invalid=true]:shadow-[inset_0_0_0_1px_var(--danger)] aria-[invalid=true]:focus-visible:shadow-[inset_0_0_0_1px_var(--danger)] [&_kbd]:[color:inherit] [&_kbd]:[font:inherit]",
        recording ? "font-sans text-fg-2 shadow-focus" : "font-mono shadow-[inset_0_0_0_1px_var(--border)]",
      )}
      aria-label={recording ? `Press the new shortcut for ${label}` : `${label} shortcut: ${formatShortcut(value)}. Click to change.`}
      aria-invalid={invalid || undefined}
      onClick={() => setRecording(true)}
      onBlur={() => setRecording(false)}
      onKeyDown={(event) => {
        if (!recording) return;
        event.preventDefault();
        event.stopPropagation();
        if (event.key === "Escape") return setRecording(false);
        const binding = shortcutFromEvent(event);
        if (!binding) return; // a modifier on its own: wait for the key
        onChange(binding);
        setRecording(false);
      }}
    >
      {recording ? "Press keys" : <kbd>{formatShortcut(value)}</kbd>}
    </button>
  );
}

// ---- runtimes ----------------------------------------------------------------------------------

const LATEST = "latest";

function Runtimes() {
  const ws = useWorkspace();
  const [data, setData] = useState<RuntimeList>();
  const [releases, setReleases] = useState<Record<string, Release[]>>({});
  const [busy, setBusy] = useState<string>();

  useEffect(() => {
    catalog.runtimes().then(
      (list) => {
        setData(list);
        list.native.forEach((runtime) =>
          catalog.releases(runtime.id).then(
            (found) => setReleases((current) => ({ ...current, [runtime.id]: found })),
            () => undefined,
          ),
        );
      },
      (error) => ws.reportError(describeError(error)),
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const act = async (id: string, task: () => Promise<RuntimeList>) => {
    setBusy(id);
    try {
      setData(await task());
      await ws.refreshModels();
    } catch (error) {
      ws.reportError(describeError(error));
    } finally {
      setBusy(undefined);
    }
  };

  return (
    <PreferencePage
      title="Runtimes"
      description="Urakatsu keeps every runtime on its newest release. Pin a version to stay on it; models that need a newer release show a warning instead of failing."
    >
      {!data && <p className="text-fg-2">Loading runtimes.</p>}
      {data?.native.map((runtime) => {
        const kept = new Set(runtime.kept.map((k) => k.tag));
        const available = (releases[runtime.id] ?? []).filter((r) => r.variant);
        const options: Option[] = [
          { value: LATEST, label: "Latest", detail: runtime.latest ? `Updates automatically, now ${runtime.latest}` : "Updates automatically" },
          ...available.map((r) => ({ value: r.tag, label: r.tag, detail: [formatDate(r.published), kept.has(r.tag) && "On disk"].filter(Boolean).join(" · ") })),
        ];
        if (runtime.pinned && !available.some((r) => r.tag === runtime.pinned)) options.push({ value: runtime.pinned, label: runtime.pinned, detail: "Pinned" });
        const outdated = !runtime.pinned && runtime.latest && runtime.installed && runtime.latest !== runtime.installed;
        const working = busy === runtime.id;
        return (
          <PreferenceSection
            key={runtime.id}
            title={runtime.name}
            description={runtime.repository}
            action={
              <Badge tone={runtime.pinned ? "warning" : outdated ? "info" : runtime.installed ? "success" : "neutral"}>
                {runtime.pinned ? "Pinned" : outdated ? "Update available" : runtime.installed ? "Up to date" : "Not installed"}
              </Badge>
            }
          >
            <PreferenceRow title="Installed" description={runtime.checked_at ? `Checked ${formatTimestamp(runtime.checked_at)}` : "Installs the first time a model needs it."}>
              <span className="tabular-nums">{runtime.installed ? `${runtime.installed} (${runtime.variant})` : "None"}</span>
            </PreferenceRow>
            <PreferenceRow title="Version" description="Older versions stay usable; models that need newer support are flagged on the Models page.">
              <Select
                label={`${runtime.name} version`}
                value={runtime.pinned ?? LATEST}
                options={options}
                disabled={working || data.offline}
                onChange={(tag) => act(runtime.id, () => catalog.pin(runtime.id, tag === LATEST ? null : tag))}
              />
            </PreferenceRow>
            <PreferenceRow title="Update" description={working ? "Installing. This can take a minute." : undefined}>
              <Button variant="outline" disabled={!outdated || working || data.offline} onClick={() => act(runtime.id, () => catalog.update(runtime.id))}>
                {outdated ? `Update to ${runtime.latest}` : runtime.pinned ? "Unpin to update" : "Up to date"}
              </Button>
            </PreferenceRow>
          </PreferenceSection>
        );
      })}
      {data && data.python.length > 0 && (
        <PreferenceSection title="Python packages" description="Installed with the app. Update them with uv sync --upgrade.">
          {data.python.map((p) => (
            <PreferenceRow key={p.id} title={p.name}>
              <span className="tabular-nums">{p.installed}</span>
            </PreferenceRow>
          ))}
        </PreferenceSection>
      )}
    </PreferencePage>
  );
}
