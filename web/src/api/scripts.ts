// Proofreader script round-trip API: export and import/write-back as .docx, LabelPlus .txt, or .json.

export type ScriptFormat = "docx" | "labelplus" | "json";

export const SCRIPT_FORMATS: Record<ScriptFormat, { label: string; shortLabel: string; extension: string; detail: string; supportsSource: boolean }> = {
  docx: {
    label: "Word document (.docx)",
    shortLabel: "Word (.docx)",
    extension: "docx",
    detail: "Microsoft Word & Google Docs table grouped by page",
    supportsSource: true,
  },
  labelplus: {
    label: "LabelPlus script (.txt)",
    shortLabel: "LabelPlus (.txt)",
    extension: "txt",
    detail: "Standard >>>>>>>>[page]<<<<<<<< scanlation format",
    supportsSource: false,
  },
  json: {
    label: "Structured JSON (.json)",
    shortLabel: "JSON (.json)",
    extension: "json",
    detail: "Exact round-trip preserving page and block IDs",
    supportsSource: true,
  },
};

export const SCRIPT_ACCEPT = ".docx,.txt,.json,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain,application/json";

export interface ScriptBlockChange {
  page_id: string;
  page_name: string;
  layer_id: string;
  block_index: number;
  source_text: string;
  before: string;
  after: string;
  changed: boolean;
}

export interface ScriptUnmatchedEntry {
  page_name: string;
  page_index?: number | null;
  block_index?: number | null;
  layer_id?: string | null;
  translation: string;
  reason: string;
}

export interface ScriptImportReport {
  format: ScriptFormat;
  applied: boolean;
  total_entries: number;
  matched_blocks: number;
  changed_blocks: number;
  unchanged_blocks: number;
  unmatched_entries: number;
  pages_matched: number;
  pages_changed: number;
  changes: ScriptBlockChange[];
  unmatched: ScriptUnmatchedEntry[];
  revision: number;
}

export interface ExportScriptOptions {
  format: ScriptFormat;
  chapterIds?: string[];
  pageIds?: string[];
  includeSource?: boolean;
}

export async function exportScript(projectId: string, options: ExportScriptOptions): Promise<{ blob: Blob; filename: string }> {
  const params = new URLSearchParams();
  params.set("format", options.format);
  if (options.includeSource !== undefined) params.set("include_source", options.includeSource ? "true" : "false");
  for (const id of options.chapterIds ?? []) params.append("chapter", id);
  for (const id of options.pageIds ?? []) params.append("page", id);

  const response = await fetch(`/api/v1/projects/${encodeURIComponent(projectId)}/script/export?${params}`);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `Script export failed: ${response.status} ${response.statusText}`);
  }
  const disposition = response.headers.get("content-disposition") ?? "";
  const encoded = /filename\*=UTF-8''([^;]+)/i.exec(disposition)?.[1];
  const plain = /filename="([^"]+)"/i.exec(disposition)?.[1];
  const fallback = `script.${SCRIPT_FORMATS[options.format].extension}`;
  return { blob: await response.blob(), filename: encoded ? decodeURIComponent(encoded) : (plain ?? fallback) };
}

export interface ImportScriptOptions {
  format?: ScriptFormat;
  chapterId?: string;
  pageIds?: string[];
  dryRun: boolean;
}

export async function importScript(projectId: string, file: File, options: ImportScriptOptions): Promise<ScriptImportReport> {
  const form = new FormData();
  form.append("file", file, file.name);
  if (options.format) form.append("format", options.format);
  if (options.chapterId) form.append("chapter_id", options.chapterId);
  for (const id of options.pageIds ?? []) form.append("page_ids", id);
  form.append("dry_run", options.dryRun ? "true" : "false");

  const response = await fetch(`/api/v1/projects/${encodeURIComponent(projectId)}/script/import`, {
    method: "POST",
    body: form,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `Script import failed: ${response.status} ${response.statusText}`);
  }
  return response.json();
}
