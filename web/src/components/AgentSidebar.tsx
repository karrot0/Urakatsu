// The Agents tab sidebar: autonomous translation Bots (with stylized avatars, "needs you"
// indicators, and nested Home Chat) above regular project Chats.

import {
  ChevronDown,
  ChevronRight,
  Home,
  Lightbulb,
  MessageSquare,
  Play,
  Plus,
  Search,
  Settings2,
  SlidersHorizontal,
  Square,
  X,
} from "lucide-react";
import { useMemo, useState } from "react";

import { cn } from "cn";

import type { ConversationSummary, TranslationBot } from "../api/agent";
import { ScrollArea } from "@/components/ui/scroll-area";
import { BotAvatarTile } from "./BotAvatar";
import { Tooltip } from "./primitives";

function relativeAge(epoch: number): string {
  if (!epoch) return "";
  const diff = Math.max(0, Math.floor(Date.now() / 1000 - epoch));
  if (diff < 60) return "now";
  if (diff < 3600) return `${Math.floor(diff / 60)}m`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h`;
  return `${Math.floor(diff / 86400)}d`;
}

function scheduleSummary(bot: TranslationBot): string {
  if (bot.status === "running") return bot.status_text || "Running…";
  if (!bot.enabled) return "Paused";
  const { frequency, interval_minutes, time } = bot.schedule;
  if (frequency === "manual") return "Manual";
  if (frequency === "interval") {
    return interval_minutes % 60 === 0 ? `Every ${interval_minutes / 60}h` : `Every ${interval_minutes}m`;
  }
  if (frequency === "daily") return `Daily · ${time}`;
  return `Weekly · ${time}`;
}

export function AgentSidebar({
  bots,
  chats,
  activeBotId,
  activeChatId,
  editingBotId,
  onSelectBotHome,
  onEditBot,
  onCreateBot,
  onRunBot,
  onStopBot,
  onSelectChat,
  onNewChat,
  className,
}: {
  bots: TranslationBot[];
  chats: ConversationSummary[];
  activeBotId?: string;
  activeChatId?: string;
  editingBotId?: string | "new";
  onSelectBotHome: (bot: TranslationBot) => void;
  onEditBot: (bot: TranslationBot) => void;
  onCreateBot: () => void;
  onRunBot: (bot: TranslationBot) => void;
  onStopBot: (bot: TranslationBot) => void;
  onSelectChat: (chatId: string) => void;
  onNewChat: () => void;
  className?: string;
}) {
  const [botsOpen, setBotsOpen] = useState(true);
  const [chatsOpen, setChatsOpen] = useState(true);
  const [onlyNeedsYou, setOnlyNeedsYou] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [collapsedBots, setCollapsedBots] = useState<Record<string, boolean>>({});

  const botHomeIds = useMemo(() => new Set(bots.map((b) => b.home_conversation_id).filter(Boolean)), [bots]);
  const needle = query.trim().toLowerCase();

  const visibleBots = useMemo(
    () =>
      bots.filter((bot) => {
        if (onlyNeedsYou && bot.needs_you_count === 0) return false;
        if (!needle) return true;
        return bot.name.toLowerCase().includes(needle) || bot.settings.instructions.toLowerCase().includes(needle);
      }),
    [bots, onlyNeedsYou, needle],
  );

  const regularChats = useMemo(
    () =>
      chats.filter((chat) => {
        if (botHomeIds.has(chat.id)) return false;
        if (!needle) return true;
        return chat.title.toLowerCase().includes(needle);
      }),
    [chats, botHomeIds, needle],
  );

  const toggleBotExpanded = (botId: string) => setCollapsedBots((prev) => ({ ...prev, [botId]: !prev[botId] }));

  return (
    <aside className={cn("flex min-h-0 flex-col bg-surface-sunk shadow-[inset_-1px_0_0_var(--border-soft)]", className)}>
      <ScrollArea className="flex-1" contentClassName="flex flex-col gap-2 px-2 py-2">
        {/* Bots Section */}
        <section className="flex flex-col gap-1">
          <div className="flex h-7 items-center gap-0.5 px-1">
            <button
              type="button"
              onClick={() => setBotsOpen((open) => !open)}
              className="inline-flex min-w-0 cursor-pointer items-center gap-1 rounded-control px-1 py-0.5 text-xs font-medium text-fg-2 transition-colors hover:text-fg"
            >
              <span>Bots</span>
              {botsOpen ? <ChevronDown size={12} className="text-fg-3" /> : <ChevronRight size={12} className="text-fg-3" />}
            </button>
            <span className="flex-1" />
            <Tooltip content={onlyNeedsYou ? "Show all bots" : "Filter: needs you"} side="bottom">
              <button
                type="button"
                aria-label="Filter bots"
                aria-pressed={onlyNeedsYou}
                onClick={() => setOnlyNeedsYou((v) => !v)}
                className={cn(
                  "grid size-6 cursor-pointer place-items-center rounded-control transition-colors",
                  onlyNeedsYou ? "bg-hover text-brand" : "text-fg-3 hover:bg-hover hover:text-fg",
                )}
              >
                <SlidersHorizontal size={12} />
              </button>
            </Tooltip>
            <Tooltip content="Search bots & chats" side="bottom">
              <button
                type="button"
                aria-label="Search"
                aria-pressed={searchOpen}
                onClick={() => {
                  setSearchOpen((open) => !open);
                  if (searchOpen) setQuery("");
                }}
                className={cn(
                  "grid size-6 cursor-pointer place-items-center rounded-control transition-colors",
                  searchOpen ? "bg-hover text-fg" : "text-fg-3 hover:bg-hover hover:text-fg",
                )}
              >
                <Search size={12} />
              </button>
            </Tooltip>
            <Tooltip content="New translation bot" side="bottom">
              <button
                type="button"
                aria-label="New translation bot"
                onClick={onCreateBot}
                className={cn(
                  "grid size-6 cursor-pointer place-items-center rounded-control transition-colors",
                  editingBotId === "new" ? "bg-hover text-brand" : "text-fg-2 hover:bg-hover hover:text-fg",
                )}
              >
                <Plus size={14} />
              </button>
            </Tooltip>
          </div>

          {searchOpen && (
            <div className="relative flex items-center px-1 pb-1">
              <Search size={12} className="pointer-events-none absolute left-3 text-fg-3" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter bots or chats…"
                autoFocus
                className="h-7 w-full rounded-control bg-surface pr-6 pl-7 text-xs text-fg shadow-[inset_0_0_0_1px_var(--border)] outline-none placeholder:text-fg-3 focus:shadow-[inset_0_0_0_1px_var(--brand-line)]"
              />
              {query && (
                <button
                  type="button"
                  aria-label="Clear search"
                  onClick={() => setQuery("")}
                  className="absolute right-2.5 grid size-4 cursor-pointer place-items-center text-fg-3 hover:text-fg"
                >
                  <X size={11} />
                </button>
              )}
            </div>
          )}

          {botsOpen && (
            <div className="flex flex-col gap-1">
              {visibleBots.length === 0 ? (
                <button
                  type="button"
                  onClick={onCreateBot}
                  className="flex cursor-pointer flex-col items-start gap-0.5 rounded-card px-2.5 py-2 text-left text-xs text-fg-2 shadow-[inset_0_0_0_1px_var(--border-soft)] transition-colors hover:bg-hover-faint hover:text-fg"
                >
                  <span className="font-medium text-fg">{onlyNeedsYou ? "Nothing needs you" : "Add a translation bot"}</span>
                  <span className="text-[11px] text-fg-3">
                    {onlyNeedsYou ? "Switch off filter to see all bots." : "Auto-translate chapters on a schedule."}
                  </span>
                </button>
              ) : (
                visibleBots.map((bot) => {
                  const isHomeActive = activeBotId === bot.id && editingBotId !== bot.id;
                  const isEditing = editingBotId === bot.id;
                  const expanded = !collapsedBots[bot.id];
                  const running = bot.status === "running";
                  const needs = bot.needs_you_count;
                  return (
                    <div key={bot.id} className="flex flex-col gap-0.5">
                      <div
                        className={cn(
                          "group relative flex items-center gap-2 rounded-card px-1.5 py-1.5 transition-colors",
                          isEditing ? "bg-selected" : "hover:bg-hover-faint",
                        )}
                      >
                        <button
                          type="button"
                          onClick={() => toggleBotExpanded(bot.id)}
                          className="flex min-w-0 flex-1 cursor-pointer items-center gap-2 text-left focus-visible:outline-none"
                        >
                          <div className="relative flex-none">
                            <BotAvatarTile avatar={bot.avatar} name={bot.name} size="md" />
                            {running && (
                              <span
                                className="absolute -right-0.5 -bottom-0.5 size-2.5 animate-pulse rounded-full bg-brand ring-2 ring-surface-sunk"
                                aria-label="Running"
                              />
                            )}
                          </div>
                          <span className="flex min-w-0 flex-1 flex-col">
                            <span className="truncate text-xs leading-4 font-semibold text-fg">{bot.name}</span>
                            <span className={cn("truncate text-[11px] leading-4", needs > 0 ? "text-fg-2" : "text-fg-3")}>
                              {running ? bot.status_text || "Running…" : needs > 0 ? `${needs} needs you` : scheduleSummary(bot)}
                            </span>
                          </span>
                        </button>

                        {/* Needs-you badge (hidden when hovering to show quick actions) */}
                        {needs > 0 && (
                          <span className="inline-flex flex-none items-center gap-0.5 pr-1 text-[11px] font-medium text-fg-2 tabular-nums group-hover:hidden">
                            <Lightbulb size={12} className="text-fg-3" />
                            {needs}
                          </span>
                        )}

                        {/* Quick hover actions: Run/Stop + Settings */}
                        <div className="hidden flex-none items-center gap-0.5 group-hover:flex group-focus-within:flex">
                          <Tooltip content={running ? "Stop bot" : "Run now"} side="top">
                            <button
                              type="button"
                              aria-label={running ? `Stop ${bot.name}` : `Run ${bot.name}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                if (running) onStopBot(bot);
                                else onRunBot(bot);
                              }}
                              className="grid size-6 cursor-pointer place-items-center rounded-control text-fg-2 transition-colors hover:bg-hover hover:text-fg"
                            >
                              {running ? <Square size={10} fill="currentColor" /> : <Play size={11} fill="currentColor" />}
                            </button>
                          </Tooltip>
                          <Tooltip content="Bot settings" side="top">
                            <button
                              type="button"
                              aria-label={`${bot.name} settings`}
                              onClick={(e) => {
                                e.stopPropagation();
                                onEditBot(bot);
                              }}
                              className="grid size-6 cursor-pointer place-items-center rounded-control text-fg-2 transition-colors hover:bg-hover hover:text-fg"
                            >
                              <Settings2 size={12} />
                            </button>
                          </Tooltip>
                        </div>
                      </div>

                      {expanded && (
                        <button
                          type="button"
                          onClick={() => onSelectBotHome(bot)}
                          className={cn(
                            "ml-4 flex h-7 cursor-pointer items-center gap-1.5 rounded-control px-2 text-left text-xs transition-colors",
                            isHomeActive ? "bg-selected font-medium text-fg" : "text-fg-2 hover:bg-hover-faint hover:text-fg",
                          )}
                        >
                          <Home size={12} className="flex-none text-fg-3" />
                          <span className="min-w-0 flex-1 truncate">Home Chat</span>
                          <span className="flex-none text-[11px] text-fg-3 tabular-nums">{relativeAge(bot.last_activity)}</span>
                        </button>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          )}
        </section>

        {/* Regular Chats Section */}
        <section className="flex flex-col gap-1 pt-1 shadow-[inset_0_1px_0_var(--border-soft)]">
          <div className="flex h-7 items-center gap-0.5 px-1 pt-1">
            <button
              type="button"
              onClick={() => setChatsOpen((open) => !open)}
              className="inline-flex min-w-0 cursor-pointer items-center gap-1 rounded-control px-1 py-0.5 text-xs font-medium text-fg-2 transition-colors hover:text-fg"
            >
              <span>Chats</span>
              {chatsOpen ? <ChevronDown size={12} className="text-fg-3" /> : <ChevronRight size={12} className="text-fg-3" />}
            </button>
            <span className="flex-1" />
            <Tooltip content="New chat" side="bottom">
              <button
                type="button"
                aria-label="New chat"
                onClick={onNewChat}
                className="grid size-6 cursor-pointer place-items-center rounded-control text-fg-2 transition-colors hover:bg-hover hover:text-fg"
              >
                <Plus size={14} />
              </button>
            </Tooltip>
          </div>

          {chatsOpen && (
            <div className="flex flex-col gap-0.5">
              {regularChats.length === 0 ? (
                <p className="px-2 py-1 text-[11px] text-fg-3">No chats yet.</p>
              ) : (
                regularChats.map((chat) => {
                  const active = !activeBotId && !editingBotId && activeChatId === chat.id;
                  return (
                    <button
                      key={chat.id}
                      type="button"
                      onClick={() => onSelectChat(chat.id)}
                      className={cn(
                        "flex h-7 cursor-pointer items-center gap-1.5 rounded-control px-2 text-left text-xs transition-colors",
                        active ? "bg-selected font-medium text-fg" : "text-fg-2 hover:bg-hover-faint hover:text-fg",
                      )}
                    >
                      <MessageSquare size={12} className="flex-none text-fg-3" />
                      <span className="min-w-0 flex-1 truncate">{chat.title}</span>
                      <span className="flex-none text-[11px] text-fg-3 tabular-nums">{relativeAge(chat.updated_at)}</span>
                    </button>
                  );
                })
              )}
            </div>
          )}
        </section>
      </ScrollArea>
    </aside>
  );
}
