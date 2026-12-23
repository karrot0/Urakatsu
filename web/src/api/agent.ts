// JSON client for agents (/api/v1/agent): models, ChatGPT sign-in, conversations, and the
// server-sent events of a running turn.

import { call } from "./catalog";

export interface AgentModel {
  /** provider:model */
  id: string;
  provider: string;
  provider_name: string;
  model: string;
  name: string;
  /** subscription: a coding-agent CLI signed in with its own account (Claude, OpenCode, Copilot, Antigravity, Muse Code). */
  source: "chatgpt" | "subscription" | "provider" | "local";
  vision: boolean;
}

export interface MessageImage {
  id: string;
  media_type: string;
  width: number;
  height: number;
  label: string;
}

export function agentImageHref(id: string): string {
  return `/api/v1/agent/images/${encodeURIComponent(id)}`;
}

export interface SubscriptionAgent {
  id: string;
  name: string;
  installed: boolean;
  /** How to sign in to the CLI. */
  login: string;
  /** Why the last listing found no models (signed out, failed to start). */
  error: string | null;
}

export interface ChatGptStatus {
  signed_in: boolean;
  email: string | null;
  plan: string | null;
  pending: boolean;
  login_url: string | null;
  error: string | null;
}

/** A slash command the message box offers: ``/name argument`` runs one tool without the model. */
export interface AgentCommand {
  name: string;
  description: string;
  /** What follows the name, as a hint; empty when nothing does. */
  argument: string;
}

export interface ToolCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
}

export interface ChatMessage {
  role: "user" | "assistant" | "tool";
  content: string;
  tool_calls: ToolCall[];
  tool_call_id: string | null;
  name: string | null;
  model: string | null;
  created_at: number;
  images?: MessageImage[];
}

export interface ConversationSummary {
  id: string;
  agent: string;
  model: string;
  project_id: string | null;
  title: string;
  created_at: number;
  updated_at: number;
}

export interface Conversation extends ConversationSummary {
  messages: ChatMessage[];
  running: boolean;
}

export type TurnEvent =
  | { type: "user"; content: string; images?: MessageImage[] }
  | { type: "step"; model: string }
  | { type: "text"; delta: string }
  | { type: "reasoning"; delta: string }
  | { type: "tool_call"; id: string; name: string; arguments: Record<string, unknown> }
  | { type: "tool_result"; id: string; name: string; ok: boolean; result: string; changed: string[] }
  | { type: "progress"; kind: string; page_id: string | null; stage: string | null; model: string | null; completed: number; total: number; message: string }
  | { type: "ui"; action: "open_page"; page_id: string }
  | { type: "error"; message: string }
  /** A model step failed in a way that may pass and is being sent again; drop its streamed text. */
  | { type: "retry"; reason: "transient" | "overflow"; delay: number; message: string }
  | { type: "done"; status: "done" | "stopped" | "failed" };

export type AgentAccess = "read" | "edit" | "full";

export type BotFrequency = "manual" | "interval" | "daily" | "weekly";
export type BotMode = "pipeline" | "agent" | "pipeline_and_review";
export type BotReviewGate = "none" | "on_errors" | "always";

export interface BotAvatar {
  kind: "preset" | "custom";
  preset: string;
  bg: string;
  image_id: string | null;
}

export interface BotSchedule {
  frequency: BotFrequency;
  interval_minutes: number;
  time: string;
  days: number[];
}

export interface BotSettings {
  mode: BotMode;
  model: string;
  access: AgentAccess;
  stages: string[];
  target_language: string | null;
  max_chapters_per_run: number | null;
  download_new: boolean;
  auto_glossary: boolean;
  vision_qa: boolean;
  review_gate: BotReviewGate;
  export_komga: boolean;
  instructions: string;
}

export interface NeedsYouItem {
  id: string;
  title: string;
  detail: string;
  kind: "review" | "error" | "decision";
  project_id: string | null;
  chapter_id: string | null;
  page_id: string | null;
  created_at: number;
  resolved: boolean;
}

export interface BotRun {
  id: string;
  trigger: "schedule" | "manual";
  status: "running" | "completed" | "failed" | "stopped";
  started_at: number;
  finished_at: number | null;
  chapters: string[];
  pages: number;
  summary: string;
  error: string | null;
}

export interface TranslationBot {
  id: string;
  name: string;
  enabled: boolean;
  project_id: string | null;
  avatar: BotAvatar;
  schedule: BotSchedule;
  settings: BotSettings;
  home_conversation_id: string | null;
  completed_chapters: string[];
  needs_you: NeedsYouItem[];
  needs_you_count: number;
  runs: BotRun[];
  status: "idle" | "running" | "error";
  status_text: string;
  next_run: number | null;
  last_run: number | null;
  last_activity: number;
  created_at: number;
}

export interface BotBody {
  name: string;
  enabled: boolean;
  project_id: string | null;
  avatar: BotAvatar;
  schedule: BotSchedule;
  settings: BotSettings;
}

export interface BotsListing {
  bots: TranslationBot[];
  presets: string[];
  colors: string[];
  can_generate_avatar: boolean;
}

export function botAvatarSrc(avatar: BotAvatar): string {
  if (avatar.kind === "custom" && avatar.image_id) {
    return `/api/v1/agent/bots/avatars/${encodeURIComponent(avatar.image_id)}`;
  }
  return `/bot-avatars/${encodeURIComponent(avatar.preset || "octopus")}.png`;
}

export const agentApi = {
  /** The saved model list (instant); ``stale`` means a refresh (``refresh=true``) is worth doing. */
  models: (refresh = false) => call<{ models: AgentModel[]; stale: boolean }>(`/agent/models${refresh ? "?refresh=true" : ""}`),
  /** The coding-agent CLIs that can run the assistant on their own subscription. */
  subscriptions: () => call<SubscriptionAgent[]>("/agent/subscriptions"),
  chatgpt: () => call<ChatGptStatus>("/agent/auth/chatgpt"),
  signIn: () => call<{ url: string }>("/agent/auth/chatgpt/login", { method: "POST" }),
  cancelSignIn: () => call<void>("/agent/auth/chatgpt/cancel", { method: "POST" }),
  signOut: () => call<void>("/agent/auth/chatgpt/logout", { method: "POST" }),
  conversations: (projectId?: string) => call<ConversationSummary[]>(`/agent/conversations${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`),
  conversation: (id: string) => call<Conversation>(`/agent/conversations/${id}`),
  deleteConversation: (id: string) => call<void>(`/agent/conversations/${id}`, { method: "DELETE" }),
  stop: (id: string) => call<void>(`/agent/conversations/${id}/stop`, { method: "POST" }),
  commands: () => call<AgentCommand[]>("/agent/commands"),
  send: (body: { text: string; model: string; conversation_id?: string; project_id?: string; page_id?: string; selection?: string[]; access?: AgentAccess; images?: string[] }) =>
    call<{ conversation_id: string }>("/agent/messages", { method: "POST", body: JSON.stringify(body) }),
  bots: (projectId?: string) => call<BotsListing>(`/agent/bots${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`),
  createBot: (body: BotBody) => call<TranslationBot>("/agent/bots", { method: "POST", body: JSON.stringify(body) }),
  updateBot: (id: string, body: BotBody) => call<TranslationBot>(`/agent/bots/${encodeURIComponent(id)}`, { method: "PUT", body: JSON.stringify(body) }),
  deleteBot: (id: string) => call<void>(`/agent/bots/${encodeURIComponent(id)}`, { method: "DELETE" }),
  runBot: (id: string, projectId?: string) =>
    call<TranslationBot>(`/agent/bots/${encodeURIComponent(id)}/run${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`, { method: "POST" }),
  stopBot: (id: string) => call<TranslationBot>(`/agent/bots/${encodeURIComponent(id)}/stop`, { method: "POST" }),
  resetBot: (id: string) => call<TranslationBot>(`/agent/bots/${encodeURIComponent(id)}/reset`, { method: "POST" }),
  resolveNeedsYou: (botId: string, itemId: string, dismiss = false) =>
    call<TranslationBot>(`/agent/bots/${encodeURIComponent(botId)}/needs-you/${encodeURIComponent(itemId)}/resolve${dismiss ? "?dismiss=true" : ""}`, { method: "POST" }),
  uploadBotAvatar: (dataUrl: string) =>
    call<{ image_id: string; url: string }>("/agent/bots/avatar/upload", { method: "POST", body: JSON.stringify({ data_url: dataUrl }) }),
  generateBotAvatar: (prompt: string, bg: string) =>
    call<{ image_id: string; url: string }>("/agent/bots/avatar/generate", { method: "POST", body: JSON.stringify({ prompt, bg }) }),
};

/** Follows a turn's events, replaying it from the start. ``onLost`` runs when the stream ends
 * without a "done" event (no turn on the server, or the connection dropped). Returns a function
 * that stops listening. */
export function followTurn(conversationId: string, onEvent: (event: TurnEvent) => void, onLost: () => void): () => void {
  const source = new EventSource(`/api/v1/agent/conversations/${conversationId}/events`);
  let finished = false;
  source.onmessage = (message) => {
    const event = JSON.parse(message.data) as TurnEvent;
    onEvent(event);
    if (event.type === "done") {
      finished = true;
      source.close();
    }
  };
  // EventSource reconnects and would replay the turn, so a dropped stream is closed for good.
  source.onerror = () => {
    source.close();
    if (!finished) {
      finished = true;
      onLost();
    }
  };
  return () => {
    finished = true;
    source.close();
  };
}
