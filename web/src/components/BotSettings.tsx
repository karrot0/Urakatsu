// Bot creator and settings view: stylized avatar picker, frequency & schedule,
// translation stages, AI review/glossary/vision QA controls, and run history.

import { ArrowLeft, Check, CircleAlert, LoaderCircle, Play, RotateCcw, Square, Trash2 } from "lucide-react";
import { useState } from "react";

import { cn } from "cn";

import type { AgentAccess, AgentModel, BotBody, BotFrequency, BotMode, BotReviewGate, TranslationBot } from "../api/agent";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Textarea } from "@/components/ui/textarea";
import { BotAvatarPicker, DEFAULT_COLORS, DEFAULT_PRESETS } from "./BotAvatar";
import { Select, Switch, type Option } from "./primitives";

const FREQUENCIES: { value: BotFrequency; label: string }[] = [
  { value: "manual", label: "Manual" },
  { value: "interval", label: "Interval" },
  { value: "daily", label: "Daily" },
  { value: "weekly", label: "Weekly" },
];

const INTERVAL_PRESETS = [
  { minutes: 15, label: "15m" },
  { minutes: 30, label: "30m" },
  { minutes: 60, label: "1h" },
  { minutes: 120, label: "2h" },
  { minutes: 360, label: "6h" },
  { minutes: 720, label: "12h" },
];

const WEEKDAYS = ["M", "T", "W", "T", "F", "S", "S"];

const MODES: { value: BotMode; label: string; detail: string }[] = [
  { value: "pipeline_and_review", label: "Pipeline + AI review", detail: "Runs pipeline stages, then AI polishes translations & glossary" },
  { value: "pipeline", label: "Pipeline only", detail: "Fast unattended batch translation without AI review turns" },
  { value: "agent", label: "AI agent", detail: "AI translates, inspects pages with vision, and runs tools directly" },
];

const STAGES: { id: string; label: string }[] = [
  { id: "detection", label: "Detection" },
  { id: "ocr", label: "OCR" },
  { id: "translation", label: "Translation" },
  { id: "inpainting", label: "Inpainting" },
  { id: "lettering", label: "Lettering" },
  { id: "watermarks", label: "Watermarks" },
  { id: "sound_effects", label: "SFX" },
  { id: "colorization", label: "Colorize" },
];

const REVIEW_GATES: { value: BotReviewGate; label: string }[] = [
  { value: "none", label: "Never" },
  { value: "on_errors", label: "On issues" },
  { value: "always", label: "Every run" },
];

const MAX_CHAPTER_OPTIONS: { value: number | null; label: string }[] = [
  { value: 1, label: "1" },
  { value: 3, label: "3" },
  { value: 5, label: "5" },
  { value: 10, label: "10" },
  { value: null, label: "All" },
];

const ACCESS_OPTIONS: Option[] = [
  { value: "read", label: "Read only" },
  { value: "edit", label: "Edit project" },
  { value: "full", label: "Full access" },
];

export function defaultBotBody(projectId: string | undefined, defaultModel: string): BotBody {
  return {
    name: "Chapter Translator",
    enabled: true,
    project_id: projectId ?? null,
    avatar: { kind: "preset", preset: "octopus", bg: "#bae6fd", image_id: null },
    schedule: { frequency: "interval", interval_minutes: 120, time: "01:00", days: [0, 1, 2, 3, 4, 5, 6] },
    settings: {
      mode: "pipeline_and_review",
      model: defaultModel,
      access: "edit",
      stages: ["detection", "ocr", "translation", "inpainting"],
      target_language: null,
      max_chapters_per_run: 3,
      download_new: false,
      auto_glossary: true,
      vision_qa: true,
      review_gate: "on_errors",
      export_komga: false,
      instructions: "",
    },
  };
}

function relativeTime(epoch: number): string {
  const diff = Math.max(0, Math.floor(Date.now() / 1000 - epoch));
  if (diff < 60) return "now";
  if (diff < 3600) return `${Math.floor(diff / 60)}m`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h`;
  return `${Math.floor(diff / 86400)}d`;
}

export function BotSettings({
  bot,
  projectId,
  projectName,
  models,
  defaultModel,
  presets = DEFAULT_PRESETS,
  colors = DEFAULT_COLORS,
  canGenerateAvatar,
  onSave,
  onBack,
  onRun,
  onStop,
  onReset,
  onDelete,
}: {
  bot: TranslationBot | null;
  projectId?: string;
  projectName?: string;
  models: AgentModel[] | null;
  defaultModel: string;
  presets?: string[];
  colors?: string[];
  canGenerateAvatar: boolean;
  onSave: (body: BotBody) => Promise<void>;
  onBack: () => void;
  onRun?: () => Promise<void>;
  onStop?: () => Promise<void>;
  onReset?: () => Promise<void>;
  onDelete?: () => Promise<void>;
}) {
  const [form, setForm] = useState<BotBody>(() =>
    bot
      ? {
          name: bot.name,
          enabled: bot.enabled,
          project_id: bot.project_id,
          avatar: { ...bot.avatar },
          schedule: { ...bot.schedule, days: [...bot.schedule.days] },
          settings: { ...bot.settings, stages: [...bot.settings.stages] },
        }
      : defaultBotBody(projectId, defaultModel),
  );
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string>();

  const updateSchedule = (patch: Partial<BotBody["schedule"]>) => setForm((f) => ({ ...f, schedule: { ...f.schedule, ...patch } }));
  const updateSettings = (patch: Partial<BotBody["settings"]>) => setForm((f) => ({ ...f, settings: { ...f.settings, ...patch } }));

  const toggleDay = (day: number) => {
    const next = form.schedule.days.includes(day) ? form.schedule.days.filter((d) => d !== day) : [...form.schedule.days, day].sort((a, b) => a - b);
    if (next.length) updateSchedule({ days: next });
  };

  const toggleStage = (stage: string) => {
    const has = form.settings.stages.includes(stage);
    const next = has ? form.settings.stages.filter((s) => s !== stage) : [...form.settings.stages, stage];
    if (next.length) updateSettings({ stages: next });
  };

  const submit = async () => {
    setError(undefined);
    setSaving(true);
    try {
      await onSave(form);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  const modelOptions: Option[] = (models ?? []).map((m) => ({
    value: m.id,
    label: m.vision ? `${m.name} (Vision)` : m.name,
  }));

  const isRunning = bot?.status === "running";

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <header className="flex h-[38px] flex-none items-center gap-1.5 px-2 shadow-[inset_0_-1px_0_var(--border-soft)]">
        <Button variant="ghost" size="icon-sm" aria-label="Back" onClick={onBack}>
          <ArrowLeft size={14} />
        </Button>
        <span className="min-w-0 flex-1 truncate text-xs font-semibold">{bot ? `${bot.name} settings` : "New translation bot"}</span>
        {bot && onRun && onStop && (
          <Button
            variant="ghost"
            size="sm"
            className="h-7 px-2 text-xs"
            onClick={() => void (isRunning ? onStop() : onRun())}
          >
            {isRunning ? (
              <>
                <Square size={11} fill="currentColor" /> Stop
              </>
            ) : (
              <>
                <Play size={11} fill="currentColor" /> Run now
              </>
            )}
          </Button>
        )}
        <Button size="sm" className="h-7 px-2.5 text-xs" disabled={saving || !form.name.trim()} onClick={() => void submit()}>
          {saving ? <LoaderCircle size={12} className="animate-spin" /> : <Check size={12} />}
          {bot ? "Save" : "Create"}
        </Button>
      </header>

      <ScrollArea className="flex-1" contentClassName="flex flex-col gap-4 p-3">
        {error && (
          <div className="flex items-center gap-1.5 rounded-control bg-danger-weak px-2.5 py-2 text-xs text-danger shadow-[inset_0_0_0_1px_var(--danger-line)]">
            <CircleAlert size={13} className="flex-none" />
            <span>{error}</span>
          </div>
        )}

        {/* Stylized Avatar Picker */}
        <BotAvatarPicker
          value={form.avatar}
          onChange={(avatar) => setForm((f) => ({ ...f, avatar }))}
          presets={presets}
          colors={colors}
          canGenerate={canGenerateAvatar}
        />

        {/* Identity */}
        <section className="flex flex-col gap-2">
          <SectionLabel>Identity</SectionLabel>
          <label className="flex flex-col gap-1">
            <span className="text-xs text-fg-2">Bot name</span>
            <input
              type="text"
              value={form.name}
              onChange={(e) => setForm((f) => ({ ...f, name: e.target.value }))}
              placeholder="e.g. Chapter Translator"
              className="h-8 rounded-control bg-surface px-2.5 text-sm text-fg shadow-[inset_0_0_0_1px_var(--border)] outline-none placeholder:text-fg-3 focus:shadow-[inset_0_0_0_1px_var(--brand-line),var(--focus-ring)]"
            />
          </label>
          <ToggleRow label="Schedule enabled" checked={form.enabled} onChange={(enabled) => setForm((f) => ({ ...f, enabled }))} />
          {projectId && (
            <div className="flex items-center gap-1 pt-0.5">
              <button
                type="button"
                onClick={() => setForm((f) => ({ ...f, project_id: projectId }))}
                className={cn(
                  "h-7 flex-1 cursor-pointer rounded-control px-2 text-xs transition-colors",
                  form.project_id === projectId
                    ? "bg-surface font-medium text-fg shadow-[inset_0_0_0_1px_var(--brand-line)]"
                    : "bg-surface-fill text-fg-2 hover:text-fg",
                )}
              >
                {projectName ? `Only ${projectName}` : "Current project"}
              </button>
              <button
                type="button"
                onClick={() => setForm((f) => ({ ...f, project_id: null }))}
                className={cn(
                  "h-7 flex-1 cursor-pointer rounded-control px-2 text-xs transition-colors",
                  form.project_id === null
                    ? "bg-surface font-medium text-fg shadow-[inset_0_0_0_1px_var(--brand-line)]"
                    : "bg-surface-fill text-fg-2 hover:text-fg",
                )}
              >
                All projects
              </button>
            </div>
          )}
        </section>

        {/* Frequency & Schedule */}
        <section className="flex flex-col gap-2">
          <SectionLabel>Frequency</SectionLabel>
          <div className="grid grid-cols-4 gap-1 rounded-control bg-surface-fill p-0.5">
            {FREQUENCIES.map((freq) => (
              <button
                key={freq.value}
                type="button"
                onClick={() => updateSchedule({ frequency: freq.value })}
                className={cn(
                  "h-7 cursor-pointer rounded-[5px] text-xs transition-colors",
                  form.schedule.frequency === freq.value ? "bg-surface font-medium text-fg shadow-raised" : "text-fg-2 hover:text-fg",
                )}
              >
                {freq.label}
              </button>
            ))}
          </div>

          {form.schedule.frequency === "interval" && (
            <div className="flex flex-col gap-1.5">
              <div className="flex flex-wrap gap-1">
                {INTERVAL_PRESETS.map((preset) => (
                  <button
                    key={preset.minutes}
                    type="button"
                    onClick={() => updateSchedule({ interval_minutes: preset.minutes })}
                    className={cn(
                      "h-6 cursor-pointer rounded-pill px-2.5 text-xs transition-colors",
                      form.schedule.interval_minutes === preset.minutes
                        ? "bg-brand text-on-brand"
                        : "bg-surface-fill text-fg-2 hover:bg-hover hover:text-fg",
                    )}
                  >
                    Every {preset.label}
                  </button>
                ))}
              </div>
              <label className="flex items-center gap-2 text-xs text-fg-2">
                <span>Custom (minutes)</span>
                <input
                  type="number"
                  min={5}
                  max={10080}
                  value={form.schedule.interval_minutes}
                  onChange={(e) => updateSchedule({ interval_minutes: Math.max(5, Number(e.target.value) || 60) })}
                  className="h-7 w-20 rounded-control bg-surface px-2 text-xs text-fg shadow-[inset_0_0_0_1px_var(--border)] outline-none focus:shadow-[inset_0_0_0_1px_var(--brand-line),var(--focus-ring)]"
                />
              </label>
            </div>
          )}

          {(form.schedule.frequency === "daily" || form.schedule.frequency === "weekly") && (
            <div className="flex flex-col gap-2">
              <label className="flex items-center justify-between gap-2 text-xs text-fg-2">
                <span>Run time (local)</span>
                <input
                  type="time"
                  value={form.schedule.time}
                  onChange={(e) => e.target.value && updateSchedule({ time: e.target.value })}
                  className="h-7 rounded-control bg-surface px-2 text-xs text-fg shadow-[inset_0_0_0_1px_var(--border)] outline-none focus:shadow-[inset_0_0_0_1px_var(--brand-line),var(--focus-ring)]"
                />
              </label>
              {form.schedule.frequency === "weekly" && (
                <div className="flex items-center justify-between gap-1">
                  {WEEKDAYS.map((dayLabel, index) => {
                    const active = form.schedule.days.includes(index);
                    return (
                      <button
                        key={index}
                        type="button"
                        onClick={() => toggleDay(index)}
                        className={cn(
                          "grid size-7 cursor-pointer place-items-center rounded-full text-xs font-medium transition-colors",
                          active ? "bg-brand text-on-brand" : "bg-surface-fill text-fg-2 hover:bg-hover hover:text-fg",
                        )}
                      >
                        {dayLabel}
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </section>

        {/* Execution Mode & Model */}
        <section className="flex flex-col gap-2">
          <SectionLabel>Translation mode</SectionLabel>
          <div className="flex flex-col gap-1">
            {MODES.map((m) => {
              const active = form.settings.mode === m.value;
              return (
                <button
                  key={m.value}
                  type="button"
                  onClick={() => updateSettings({ mode: m.value })}
                  className={cn(
                    "flex cursor-pointer flex-col items-start rounded-control px-2.5 py-2 text-left transition-colors",
                    active
                      ? "bg-surface shadow-[inset_0_0_0_1px_var(--brand-line)]"
                      : "bg-surface-fill/60 hover:bg-hover-faint",
                  )}
                >
                  <span className="text-xs font-medium text-fg">{m.label}</span>
                  <span className="text-[11px] leading-4 text-fg-3">{m.detail}</span>
                </button>
              );
            })}
          </div>

          {modelOptions.length > 0 && (
            <label className="flex flex-col gap-1 pt-0.5">
              <span className="text-xs text-fg-2">Bot AI model</span>
              <Select
                size="sm"
                label="Bot AI model"
                value={form.settings.model || null}
                placeholder="Choose model"
                options={modelOptions}
                onChange={(m) => updateSettings({ model: m })}
                className="w-full"
              />
            </label>
          )}

          <label className="flex flex-col gap-1">
            <span className="text-xs text-fg-2">Tool access</span>
            <Select
              size="sm"
              label="Tool access"
              value={form.settings.access}
              options={ACCESS_OPTIONS}
              onChange={(access) => updateSettings({ access: access as AgentAccess })}
              className="w-full"
            />
          </label>
        </section>

        {/* Pipeline Stages */}
        {form.settings.mode !== "agent" && (
          <section className="flex flex-col gap-2">
            <SectionLabel>Pipeline stages</SectionLabel>
            <div className="flex flex-wrap gap-1">
              {STAGES.map((stage) => {
                const active = form.settings.stages.includes(stage.id);
                return (
                  <button
                    key={stage.id}
                    type="button"
                    onClick={() => toggleStage(stage.id)}
                    className={cn(
                      "h-6 cursor-pointer rounded-pill px-2.5 text-xs transition-colors",
                      active ? "bg-brand text-on-brand" : "bg-surface-fill text-fg-2 hover:bg-hover hover:text-fg",
                    )}
                  >
                    {stage.label}
                  </button>
                );
              })}
            </div>
          </section>
        )}

        {/* Chapter Limit, Quality & Review Gate */}
        <section className="flex flex-col gap-2.5">
          <SectionLabel>Behavior & review</SectionLabel>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-fg-2">Max chapters per run</span>
            <div className="grid grid-cols-5 gap-1 rounded-control bg-surface-fill p-0.5">
              {MAX_CHAPTER_OPTIONS.map((opt) => (
                <button
                  key={String(opt.value)}
                  type="button"
                  onClick={() => updateSettings({ max_chapters_per_run: opt.value })}
                  className={cn(
                    "h-6 cursor-pointer rounded-[5px] text-xs transition-colors",
                    form.settings.max_chapters_per_run === opt.value ? "bg-surface font-medium text-fg shadow-raised" : "text-fg-2 hover:text-fg",
                  )}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-col gap-1">
            <span className="text-xs text-fg-2">Notify in "Needs you"</span>
            <div className="grid grid-cols-3 gap-1 rounded-control bg-surface-fill p-0.5">
              {REVIEW_GATES.map((gate) => (
                <button
                  key={gate.value}
                  type="button"
                  onClick={() => updateSettings({ review_gate: gate.value })}
                  className={cn(
                    "h-6 cursor-pointer rounded-[5px] text-xs transition-colors",
                    form.settings.review_gate === gate.value ? "bg-surface font-medium text-fg shadow-raised" : "text-fg-2 hover:text-fg",
                  )}
                >
                  {gate.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-col gap-2 pt-0.5">
            <ToggleRow
              label="Auto-update glossary & knowledge"
              checked={form.settings.auto_glossary}
              onChange={(auto_glossary) => updateSettings({ auto_glossary })}
            />
            <ToggleRow
              label="Vision QA (inspect pages with view_page)"
              checked={form.settings.vision_qa}
              onChange={(vision_qa) => updateSettings({ vision_qa })}
            />
            <ToggleRow
              label="Check source for new chapters first"
              checked={form.settings.download_new}
              onChange={(download_new) => updateSettings({ download_new })}
            />
            <ToggleRow
              label="Export finished chapters to Komga"
              checked={form.settings.export_komga}
              onChange={(export_komga) => updateSettings({ export_komga })}
            />
          </div>
        </section>

        {/* Custom Instructions */}
        <section className="flex flex-col gap-1.5">
          <SectionLabel>Bot instructions</SectionLabel>
          <Textarea
            value={form.settings.instructions}
            onChange={(e) => updateSettings({ instructions: e.target.value })}
            placeholder="Optional tone, honorifics, glossary or QA rules for this bot (e.g. Keep Japanese honorifics, flag untranslated SFX in Needs you)…"
            className="min-h-20 text-xs leading-5"
          />
        </section>

        {/* Progress & Run History */}
        {bot && (
          <section className="flex flex-col gap-2 pt-1">
            <SectionLabel>History & actions</SectionLabel>
            <div className="flex items-center justify-between gap-2 rounded-control bg-surface-sunk px-2.5 py-2 text-xs shadow-[inset_0_0_0_1px_var(--border-soft)]">
              <span className="text-fg-2">Completed chapters: {bot.completed_chapters.length}</span>
              {onReset && (
                <Button variant="ghost" size="sm" className="h-6 px-2 text-xs" disabled={bot.completed_chapters.length === 0} onClick={() => void onReset()}>
                  <RotateCcw size={11} /> Reset
                </Button>
              )}
            </div>

            {bot.runs.length > 0 && (
              <div className="flex flex-col gap-1">
                {bot.runs.slice(0, 5).map((run) => (
                  <div key={run.id} className="flex flex-col gap-0.5 rounded-control bg-surface-sunk px-2.5 py-1.5 text-[11px] shadow-[inset_0_0_0_1px_var(--border-soft)]">
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={cn(
                          "font-medium",
                          run.status === "completed" ? "text-success" : run.status === "failed" ? "text-danger" : "text-fg-2",
                        )}
                      >
                        {run.status === "running" ? "Running" : run.status === "completed" ? "Completed" : run.status === "failed" ? "Failed" : "Stopped"}
                      </span>
                      <span className="text-fg-3">{relativeTime(run.finished_at ?? run.started_at)}</span>
                    </div>
                    {run.summary && <span className="text-fg-2">{run.summary}</span>}
                  </div>
                ))}
              </div>
            )}

            {onDelete && (
              <Button variant="ghost" size="sm" className="mt-1 justify-start text-xs text-danger hover:bg-danger-weak hover:text-danger" onClick={() => void onDelete()}>
                <Trash2 size={13} /> Delete bot
              </Button>
            )}
          </section>
        )}
      </ScrollArea>
    </div>
  );
}

function SectionLabel({ children }: { children: string }) {
  return <h3 className="text-[10px] leading-3.5 font-medium tracking-[0.06em] text-fg-3 uppercase">{children}</h3>;
}

function ToggleRow({ label, checked, onChange }: { label: string; checked: boolean; onChange: (checked: boolean) => void }) {
  return (
    <label className="flex cursor-pointer items-center justify-between gap-2 text-xs text-fg-2 hover:text-fg">
      <span>{label}</span>
      <Switch label={label} checked={checked} onChange={onChange} />
    </label>
  );
}
