// Stylized bot mascot avatar tile and carousel picker with background color swatches,
// upload, and AI avatar generation.

import { ChevronLeft, ChevronRight, Image as ImageIcon, LoaderCircle, Plus, Shirt, Sparkles } from "lucide-react";
import { useRef, useState, type ChangeEvent } from "react";

import { cn } from "cn";

import { agentApi, botAvatarSrc, type BotAvatar } from "../api/agent";
import { describeError } from "../api/client";
import { Button } from "@/components/ui/button";
import { Tooltip } from "./primitives";

export const DEFAULT_PRESETS = ["octopus", "manta", "penguin", "shiba", "cat", "red_panda"];

export const DEFAULT_COLORS = [
  "#bae6fd",
  "#ffffff",
  "#ddd6fe",
  "#fbcfe8",
  "#fed7aa",
  "#fef08a",
  "#bbf7d0",
  "#a7f3d0",
  "#94a3b8",
  "#475569",
  "#1e293b",
];

const PRESET_NAMES: Record<string, string> = {
  octopus: "Octopus",
  manta: "Manta Ray",
  penguin: "Penguin",
  shiba: "Shiba",
  cat: "Calico Cat",
  red_panda: "Red Panda",
};

export function BotAvatarTile({
  avatar,
  name,
  size = "md",
  className,
}: {
  avatar: BotAvatar;
  name?: string;
  size?: "xs" | "sm" | "md" | "lg";
  className?: string;
}) {
  const dims =
    size === "xs"
      ? "size-5 rounded-[6px]"
      : size === "sm"
        ? "size-7 rounded-[8px]"
        : size === "lg"
          ? "size-28 rounded-[18px]"
          : "size-9 rounded-[10px]";
  const isCustom = avatar.kind === "custom" && !!avatar.image_id;
  return (
    <div
      className={cn("relative flex-none overflow-hidden shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)] select-none", dims, className)}
      style={{ backgroundColor: avatar.bg || "#bae6fd" }}
    >
      <img
        src={botAvatarSrc(avatar)}
        alt={name || PRESET_NAMES[avatar.preset] || "Bot avatar"}
        draggable={false}
        className={cn("size-full", isCustom ? "object-cover" : "object-contain p-[3%]")}
      />
    </div>
  );
}

export function BotAvatarPicker({
  value,
  onChange,
  presets = DEFAULT_PRESETS,
  colors = DEFAULT_COLORS,
  canGenerate = false,
}: {
  value: BotAvatar;
  onChange: (next: BotAvatar) => void;
  presets?: string[];
  colors?: string[];
  canGenerate?: boolean;
}) {
  const list = presets.length ? presets : DEFAULT_PRESETS;
  const palette = colors.length ? colors : DEFAULT_COLORS;
  const currentIndex = Math.max(0, list.indexOf(value.preset));
  const prevPreset = list[(currentIndex - 1 + list.length) % list.length];
  const nextPreset = list[(currentIndex + 1) % list.length];

  const fileInput = useRef<HTMLInputElement>(null);
  const colorInput = useRef<HTMLInputElement>(null);
  const [showGenerate, setShowGenerate] = useState(false);
  const [prompt, setPrompt] = useState("");
  const [busy, setBusy] = useState<"upload" | "generate" | null>(null);
  const [error, setError] = useState<string>();

  const pickPreset = (preset: string) => {
    setError(undefined);
    onChange({ ...value, kind: "preset", preset });
  };

  const step = (delta: number) => {
    const next = list[(currentIndex + delta + list.length) % list.length];
    pickPreset(next);
  };

  const handleUpload = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    setError(undefined);
    setBusy("upload");
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const dataUrl = typeof reader.result === "string" ? reader.result : "";
        const uploaded = await agentApi.uploadBotAvatar(dataUrl);
        onChange({ ...value, kind: "custom", image_id: uploaded.image_id });
      } catch (e) {
        setError(describeError(e));
      } finally {
        setBusy(null);
      }
    };
    reader.onerror = () => {
      setBusy(null);
      setError("Could not read image file");
    };
    reader.readAsDataURL(file);
  };

  const handleGenerate = async () => {
    const text = prompt.trim();
    if (!text || busy) return;
    setError(undefined);
    setBusy("generate");
    try {
      const result = await agentApi.generateBotAvatar(text, value.bg);
      onChange({ ...value, kind: "custom", image_id: result.image_id });
      setShowGenerate(false);
      setPrompt("");
    } catch (e) {
      setError(describeError(e));
    } finally {
      setBusy(null);
    }
  };

  const isCustomColor = !palette.some((c) => c.toLowerCase() === value.bg.toLowerCase());

  return (
    <div className="flex flex-col items-center gap-3 rounded-card bg-surface-sunk px-3 py-4 shadow-[inset_0_0_0_1px_var(--border-soft)]">
      {/* Carousel */}
      <div className="flex w-full items-center justify-center gap-2">
        <button
          type="button"
          aria-label="Previous mascot"
          onClick={() => step(-1)}
          className="grid size-7 flex-none cursor-pointer place-items-center rounded-control bg-surface text-fg-2 shadow-[inset_0_0_0_1px_var(--border)] transition-colors hover:bg-hover hover:text-fg focus-visible:shadow-focus focus-visible:outline-none"
        >
          <ChevronLeft size={14} />
        </button>

        <button
          type="button"
          aria-label={`Select ${PRESET_NAMES[prevPreset] ?? prevPreset}`}
          onClick={() => pickPreset(prevPreset)}
          className="cursor-pointer rounded-[12px] opacity-55 transition-all hover:scale-105 hover:opacity-85 focus-visible:shadow-focus focus-visible:outline-none"
        >
          <BotAvatarTile avatar={{ kind: "preset", preset: prevPreset, bg: "#475569", image_id: null }} size="md" className="size-11 rounded-[12px]" />
        </button>

        <div className="relative">
          <BotAvatarTile avatar={value} size="lg" className="shadow-raised" />
          <Tooltip content={value.kind === "custom" ? "Switch back to preset mascot" : `Mascot: ${PRESET_NAMES[value.preset] ?? value.preset}`} side="top">
            <button
              type="button"
              aria-label="Cycle mascot style"
              onClick={() => (value.kind === "custom" ? pickPreset(value.preset) : step(1))}
              className="absolute -right-1 -bottom-1 grid size-7 cursor-pointer place-items-center rounded-full bg-surface text-fg-2 shadow-[inset_0_0_0_1px_var(--border),0_2px_6px_rgba(0,0,0,0.35)] transition-colors hover:bg-hover hover:text-fg focus-visible:shadow-focus focus-visible:outline-none"
            >
              <Shirt size={13} />
            </button>
          </Tooltip>
        </div>

        <button
          type="button"
          aria-label={`Select ${PRESET_NAMES[nextPreset] ?? nextPreset}`}
          onClick={() => pickPreset(nextPreset)}
          className="cursor-pointer rounded-[12px] opacity-55 transition-all hover:scale-105 hover:opacity-85 focus-visible:shadow-focus focus-visible:outline-none"
        >
          <BotAvatarTile avatar={{ kind: "preset", preset: nextPreset, bg: "#475569", image_id: null }} size="md" className="size-11 rounded-[12px]" />
        </button>

        <button
          type="button"
          aria-label="Next mascot"
          onClick={() => step(1)}
          className="grid size-7 flex-none cursor-pointer place-items-center rounded-control bg-surface text-fg-2 shadow-[inset_0_0_0_1px_var(--border)] transition-colors hover:bg-hover hover:text-fg focus-visible:shadow-focus focus-visible:outline-none"
        >
          <ChevronRight size={14} />
        </button>
      </div>

      {/* Swatches */}
      <div className="flex flex-wrap items-center justify-center gap-1.5" role="radiogroup" aria-label="Avatar background color">
        {palette.map((color) => {
          const active = value.bg.toLowerCase() === color.toLowerCase();
          return (
            <button
              key={color}
              type="button"
              role="radio"
              aria-checked={active}
              aria-label={`Background ${color}`}
              onClick={() => onChange({ ...value, bg: color })}
              className={cn(
                "size-[18px] cursor-pointer rounded-full transition-transform hover:scale-110 focus-visible:outline-none",
                active ? "ring-2 ring-fg ring-offset-2 ring-offset-surface-sunk" : "shadow-[inset_0_0_0_1px_rgba(0,0,0,0.2)]",
              )}
              style={{ backgroundColor: color }}
            />
          );
        })}
        <Tooltip content="Custom background color" side="top">
          <button
            type="button"
            aria-label="Custom color"
            onClick={() => colorInput.current?.click()}
            className={cn(
              "grid size-[18px] cursor-pointer place-items-center rounded-full bg-surface text-fg-2 shadow-[inset_0_0_0_1px_var(--border)] transition-transform hover:scale-110 hover:text-fg focus-visible:outline-none",
              isCustomColor && "ring-2 ring-fg ring-offset-2 ring-offset-surface-sunk",
            )}
            style={isCustomColor ? { backgroundColor: value.bg } : undefined}
          >
            <Plus size={10} />
          </button>
        </Tooltip>
        <input
          ref={colorInput}
          type="color"
          value={value.bg}
          onChange={(e) => onChange({ ...value, bg: e.target.value })}
          className="sr-only"
          tabIndex={-1}
        />
      </div>

      {/* Upload / Generate */}
      <div className="flex items-center justify-center gap-3 pt-0.5">
        <input ref={fileInput} type="file" accept="image/*" className="hidden" onChange={handleUpload} />
        <button
          type="button"
          disabled={busy !== null}
          onClick={() => fileInput.current?.click()}
          className="inline-flex cursor-pointer items-center gap-1.5 rounded-control px-2 py-1 text-xs font-medium text-fg-2 transition-colors hover:bg-hover hover:text-fg disabled:opacity-50"
        >
          {busy === "upload" ? <LoaderCircle size={13} className="animate-spin" /> : <ImageIcon size={13} />}
          Upload
        </button>
        <Tooltip content={canGenerate ? "Generate a stylized mascot with AI" : "Sign in with ChatGPT, Antigravity, or enable Urakatsu Cloud images to generate avatars"} side="top">
          <button
            type="button"
            disabled={busy !== null}
            onClick={() => {
              setError(undefined);
              setShowGenerate((open) => !open);
            }}
            className={cn(
              "inline-flex cursor-pointer items-center gap-1.5 rounded-control px-2 py-1 text-xs font-medium transition-colors hover:bg-hover disabled:opacity-50",
              showGenerate ? "bg-hover text-fg" : "text-fg-2 hover:text-fg",
            )}
          >
            {busy === "generate" ? <LoaderCircle size={13} className="animate-spin text-brand" /> : <Sparkles size={13} className="text-brand" />}
            Generate
          </button>
        </Tooltip>
      </div>

      {showGenerate && (
        <div className="flex w-full flex-col gap-1.5 pt-1">
          <div className="flex gap-1">
            <input
              type="text"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  void handleGenerate();
                }
              }}
              placeholder="e.g. sleepy fox holding a manga brush"
              className="h-7 min-w-0 flex-1 rounded-control bg-surface px-2 text-xs text-fg shadow-[inset_0_0_0_1px_var(--border)] outline-none placeholder:text-fg-3 focus:shadow-[inset_0_0_0_1px_var(--brand-line),var(--focus-ring)]"
            />
            <Button size="sm" className="h-7 px-2.5 text-xs" disabled={!prompt.trim() || busy !== null} onClick={() => void handleGenerate()}>
              {busy === "generate" ? <LoaderCircle size={12} className="animate-spin" /> : "Go"}
            </Button>
          </div>
          {!canGenerate && (
            <p className="text-[11px] text-fg-3">Requires ChatGPT, Antigravity, or Urakatsu Cloud image access.</p>
          )}
        </div>
      )}

      {error && <p className="w-full text-center text-[11px] text-danger">{error}</p>}
    </div>
  );
}
