"""Urakatsu's own tools: read and edit the open project, run the pipeline, adjust translation.

Every edit goes through the workspace like a UI edit does, so it is committed with user
authorship (a later pipeline run never overwrites it) and is one undo step.
"""

from __future__ import annotations

import asyncio
import io
import math
from typing import Any, Optional

from urakatsu.core.progress import ProgressKind
from urakatsu.core.stage import Operation, Stage
from urakatsu.core.styles import STYLES
from urakatsu.pipeline import knowledge
from urakatsu.providers.translation.language import Language

from .image_edit import QUALITIES, Box, edit_region
from .messages import MessageImage, data_url_from_bytes, encode_vision_image
from .tools import Tool, ToolContext, ToolResult, tool

STAGES = [s.value for s in Stage.all()]
_PAGE_ID = {"type": "string", "description": "Page id; defaults to the page open in the editor."}
_LAYER_IDS = {"type": "array", "items": {"type": "string"}, "description": "Text layer ids (``layer_id`` from get_page)."}


def _box(bounds) -> Optional[dict[str, int]]:
    if bounds is None:
        return None
    return {"x": round(bounds.x), "y": round(bounds.y), "width": round(bounds.width), "height": round(bounds.height)}


def _block(block) -> dict[str, Any]:
    out: dict[str, Any] = {"layer_id": block.layer_id, "role": block.role, "source": block.source_text, "translation": block.translation}
    if block.source_origin == "user" or block.translation_origin == "user":
        out["edited_by_user"] = True
    if block.bounds is not None:
        out["bounds"] = _box(block.bounds)
    if not block.visible:
        out["hidden"] = True
    if block.typography is not None:
        typography = block.typography.model_dump(exclude_none=True)
        if typography != {"auto_fit": True}:
            out["typography"] = typography
    return out


def _stages(page) -> dict[str, bool]:
    return {status.stage: status.done for status in page.stages}


def _chapter_pages(context: ToolContext, chapter_id: Optional[str]) -> list[str]:
    view = context.workspace.project_view(context.project())
    if chapter_id:
        for chapter in view.chapters:
            if chapter.id == chapter_id:
                return chapter.page_ids
        raise KeyError(f"no chapter {chapter_id}")
    page = context.page(None)
    for chapter in view.chapters:
        if page in chapter.page_ids:
            return chapter.page_ids
    raise ValueError("the open page is in no chapter; pass chapter_id")


# -- reading --------------------------------------------------------------------------------------


@tool("list_projects", "List every project in the library with its page and chapter counts.")
def list_projects(context: ToolContext, args: dict[str, Any]) -> Any:
    return [
        {"id": p.id, "name": p.name, "pages": p.pages, "chapters": p.chapters, "open": p.id == context.project_id}
        for p in context.workspace.list_projects()
    ]


@tool(
    "get_project",
    "The open project: its chapters, and for each page its id, name, how many text blocks it has, how many are "
    "translated, and which pipeline stages (detection, ocr, translation, inpainting) have run.",
)
def get_project(context: ToolContext, args: dict[str, Any]) -> Any:
    view = context.workspace.project_view(context.project())
    pages = {p.id: p for p in view.pages}
    chapters = []
    for chapter in view.chapters:
        rows = []
        for page_id in chapter.page_ids:
            page = pages.get(page_id)
            if page is None:
                continue
            rows.append(
                {
                    "id": page.id,
                    "name": page.name,
                    "blocks": len(page.blocks),
                    "translated": sum(1 for b in page.blocks if (b.translation or "").strip()),
                    "stages": _stages(page),
                    "open": page.id == context.page_id,
                }
            )
        chapters.append({"id": chapter.id, "name": chapter.name, "pages": rows})
    return {"id": view.id, "name": view.name, "chapters": chapters, "can_undo": view.can_undo, "can_redo": view.can_redo}


@tool(
    "get_page",
    "One page's text blocks in reading order: layer_id, role, source text (OCR), translation, bounds in page "
    "pixels, typography when set, and whether the user edited it. Also the page size and stage status.",
    {"page_id": _PAGE_ID},
)
def get_page(context: ToolContext, args: dict[str, Any]) -> Any:
    page = context.workspace.page(context.project(), context.page(args.get("page_id")))
    return {
        "id": page.id,
        "name": page.name,
        "width": page.width,
        "height": page.height,
        "stages": _stages(page),
        "blocks": [_block(b) for b in page.blocks],
        "raster_layers": [{"id": r.id, "name": r.name, "kind": r.kind, "visible": r.visible} for r in page.raster_layers],
    }


@tool(
    "view_page",
    "Look at a page's image so you can inspect the artwork, panels, characters, balloons, lettering, "
    "typesetting fit, missed bubbles, sound effects, or inpainting quality by eye. "
    "view: 'rendered' (default: the page as rendered right now with cleaned art, edits, and typeset translations), "
    "'source' (the original scan with its original lettering), or 'cleaned' (the page art after cleanup/inpainting "
    "and edits, without typeset text). "
    "Pass region (in page pixels) or layer_ids to zoom in on part of the page at higher detail.",
    {
        "page_id": _PAGE_ID,
        "view": {"type": "string", "enum": ["rendered", "source", "cleaned"]},
        "region": {
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "width": {"type": "number"},
                "height": {"type": "number"},
            },
            "required": ["x", "y", "width", "height"],
            "additionalProperties": False,
        },
        "layer_ids": _LAYER_IDS,
    },
    available=lambda context: context.vision,
)
async def view_page(context: ToolContext, args: dict[str, Any]) -> Any:
    from PIL import Image

    if not context.vision:
        raise ValueError("the selected model does not support vision; switch to a vision-capable model to view pages")
    project, page_id = context.project(), context.page(args.get("page_id"))
    page = context.workspace.page(project, page_id)
    width, height = int(page.width), int(page.height)
    view = str(args.get("view") or "rendered")

    def load_image() -> Image.Image:
        if view == "rendered":
            return Image.open(io.BytesIO(context.workspace.render(project, page_id))).convert("RGB")
        if view == "source":
            return context.workspace.page_art(project, page_id, "source")
        if view == "cleaned":
            return context.workspace.page_art(project, page_id, "current")
        raise ValueError(f"unknown view {view!r}; use rendered, source, or cleaned")

    image = await asyncio.to_thread(load_image)
    cropped_region: Optional[dict[str, int]] = None
    if args.get("region") or args.get("layer_ids"):
        left, top, right, bottom = _region_box(args, {b.layer_id: b for b in page.blocks})
        if args.get("layer_ids") and not args.get("region"):
            pad = max(round(max(right - left, bottom - top) * 0.2), 24)
            left, top, right, bottom = left - pad, top - pad, right + pad, bottom + pad
        left, top, right, bottom = max(left, 0), max(top, 0), min(right, image.width), min(bottom, image.height)
        if right - left < 4 or bottom - top < 4:
            raise ValueError(f"the region is outside the page or too small (the page is {width}x{height})")
        image = image.crop((left, top, right, bottom))
        cropped_region = {"x": left, "y": top, "width": right - left, "height": bottom - top}

    label = f"Page {page.name} ({view})"
    if cropped_region is not None:
        label = f"Page {page.name} ({view}, {cropped_region['x']},{cropped_region['y']} {cropped_region['width']}x{cropped_region['height']})"

    if context.save_image is not None:
        attachment = await asyncio.to_thread(context.save_image, image, label)
    else:
        raw, sent_w, sent_h = await asyncio.to_thread(encode_vision_image, image)
        attachment = MessageImage(
            media_type="image/jpeg",
            width=sent_w,
            height=sent_h,
            label=label,
            data_url=data_url_from_bytes(raw),
        )

    payload: dict[str, Any] = {
        "page_id": page_id,
        "name": page.name,
        "view": view,
        "page": {"width": width, "height": height},
        "sent": {"width": attachment.width, "height": attachment.height},
    }
    if cropped_region is not None:
        payload["region"] = cropped_region
    if attachment.id:
        payload["image_id"] = attachment.id
    return ToolResult(payload, [attachment])


@tool(
    "search_text",
    "Find text blocks across the open project whose source text or translation contains a phrase "
    "(case-insensitive). Useful to keep names and terms consistent.",
    {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 200}},
    required=("query",),
)
def search_text(context: ToolContext, args: dict[str, Any]) -> Any:
    needle = str(args["query"]).lower()
    limit = int(args.get("limit") or 50)
    view = context.workspace.project_view(context.project())
    hits = []
    for page in view.pages:
        for block in page.blocks:
            if needle in (block.source_text or "").lower() or needle in (block.translation or "").lower():
                hits.append({"page_id": page.id, "page": page.name, "layer_id": block.layer_id, "source": block.source_text, "translation": block.translation})
                if len(hits) >= limit:
                    return {"hits": hits, "truncated": True}
    return {"hits": hits, "truncated": False}


@tool(
    "get_knowledge",
    "The open project's knowledge base, which the translator draws on: glossary entries (source name, aliases, "
    "translation, notes) and free notes. Filter with query.",
    {"query": {"type": "string", "description": "Keep entries containing this phrase."}},
)
def get_knowledge(context: ToolContext, args: dict[str, Any]) -> Any:
    stored = knowledge.read(context.workspace.session(context.project()).snapshot())
    needle = str(args.get("query") or "").lower()
    entries = [
        entry.model_dump(exclude={"origin", "language"})
        for entry in stored.entries
        if needle in " ".join((entry.source, *entry.aliases, entry.translation, entry.text)).lower()
    ]
    return {"enabled": stored.enabled, "entries": entries}


@tool(
    "save_knowledge",
    "Add entries to the project's knowledge base, used by every later translation. Use for character and place "
    "names, recurring terms, and facts a translator needs (gender, how someone speaks, who is related to whom). "
    "`source` is the name exactly as the source text writes it; an existing `source` is updated. Notes with "
    "pinned true go with every page, so keep those short. Check get_knowledge first.",
    {
        "entries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["character", "place", "term", "note"]},
                    "source": {"type": "string"},
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "translation": {"type": "string"},
                    "text": {"type": "string"},
                    "pinned": {"type": "boolean"},
                },
                "additionalProperties": False,
            },
        }
    },
    required=("entries",),
    mutates=True,
)
def save_knowledge(context: ToolContext, args: dict[str, Any]) -> Any:
    entries = [knowledge.EntryInput.model_validate(entry) for entry in args["entries"]]
    language = Language.coerce(context.workspace.config.translation.target_language).tag
    stored = knowledge.add(context.workspace.session(context.project()), entries, language)
    return {"saved": len(entries), "total": len(stored.entries)}


@tool(
    "delete_knowledge",
    "Remove entries from the project's knowledge base.",
    {"ids": {"type": "array", "items": {"type": "string"}, "description": "Entry ids from get_knowledge."}},
    required=("ids",),
    mutates=True,
)
def delete_knowledge(context: ToolContext, args: dict[str, Any]) -> Any:
    stored = knowledge.remove(context.workspace.session(context.project()), [str(i) for i in args["ids"]])
    return {"total": len(stored.entries)}


@tool("get_translation_settings", "The translation provider and model, target language, and custom instructions.")
def get_translation_settings(context: ToolContext, args: dict[str, Any]) -> Any:
    translation = context.workspace.config.translation
    return {
        "provider": translation.model.provider,
        "model": translation.model.model,
        "target_language": translation.target_language,
        "instructions": translation.instructions,
        "languages": [tag for tag, _ in context.workspace.languages()],
    }


@tool("list_translation_models", "Every translation model the configured providers offer (provider id and model id).")
async def list_translation_models(context: ToolContext, args: dict[str, Any]) -> Any:
    models = await asyncio.to_thread(context.workspace.translation_models)
    return [{"provider": m["provider"], "model": m["model"], "name": m["name"], "vision": m.get("vision", False)} for m in models]


@tool(
    "list_fonts",
    "Installed font families for typesetting, optionally filtered by a substring.",
    {"query": {"type": "string"}},
)
async def list_fonts(context: ToolContext, args: dict[str, Any]) -> Any:
    families = [name for name, _ in await asyncio.to_thread(context.workspace.fonts)]
    query = (args.get("query") or "").lower()
    matches = sorted(f for f in families if query in f.lower())
    return {"families": matches[:200], "total": len(matches)}


# -- editing --------------------------------------------------------------------------------------


@tool(
    "edit_text_blocks",
    "Set the translation and/or source text of text blocks on one page. Edits are recorded as the user's, "
    "so later pipeline runs keep them. Each edit is one undo step.",
    {
        "page_id": _PAGE_ID,
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "layer_id": {"type": "string"},
                    "translation": {"type": "string"},
                    "source_text": {"type": "string"},
                },
                "required": ["layer_id"],
                "additionalProperties": False,
            },
        },
    },
    required=("edits",),
    mutates=True,
)
def edit_text_blocks(context: ToolContext, args: dict[str, Any]) -> Any:
    project, page = context.project(), context.page(args.get("page_id"))
    done = []
    for edit in args["edits"]:
        patch = {key: edit[key] for key in ("translation", "source_text") if key in edit}
        if patch:
            context.workspace.update_text_block(project, page, edit["layer_id"], patch)
            done.append(edit["layer_id"])
    return {"updated": done}


_TYPOGRAPHY = {
    "font": {"type": "string", "description": "Font family name from list_fonts; empty for the default."},
    "size": {"type": "number", "description": "Fixed size in points; omit and set auto_fit to fit the frame."},
    "auto_fit": {"type": "boolean"},
    "weight": {"type": "integer", "minimum": 100, "maximum": 900},
    "style": {"type": "string", "enum": ["normal", "italic", "oblique"]},
    "lettering_style": {
        "type": "string",
        "enum": ["", *STYLES],
        "description": "The kind of face the text is set in, which picks its font where none is set: antique for dialogue, mincho for narration, gothic for shouts, rounded for thoughts, handwriting, brush, pop for side text. Empty for the one read from the original.",
    },
    "color": {"type": "string", "description": "#rrggbb or #rrggbbaa"},
    "stroke_color": {"type": "string", "description": "#rrggbb or #rrggbbaa; alpha 00 removes the border"},
    "stroke_width": {"type": "number"},
    "alignment": {"type": "string", "enum": ["Start", "Center", "End"]},
    "writing_mode": {"type": "string", "enum": ["", "Horizontal", "Vertical"], "description": "Empty for automatic."},
}
_TYPOGRAPHY_KEYS = {
    "font": "preferred_font",
    "size": "size",
    "auto_fit": "auto_fit",
    "weight": "font_weight",
    "style": "font_style",
    "lettering_style": "style",
    "color": "color",
    "stroke_color": "stroke_color",
    "stroke_width": "stroke_width",
    "alignment": "alignment",
    "writing_mode": "writing_mode",
}


def _hex(value: str) -> str:
    value = value.strip()
    return value + "ff" if len(value) == 7 else value


@tool(
    "set_typography",
    "Change how text blocks are typeset: font, size (or auto fit), weight, style, colour, border and alignment.",
    {"page_id": _PAGE_ID, "layer_ids": _LAYER_IDS, **_TYPOGRAPHY},
    required=("layer_ids",),
    mutates=True,
)
def set_typography(context: ToolContext, args: dict[str, Any]) -> Any:
    project, page = context.project(), context.page(args.get("page_id"))
    patch: dict[str, Any] = {}
    for key, target in _TYPOGRAPHY_KEYS.items():
        if key in args:
            value = args[key]
            patch[target] = _hex(value) if key in ("color", "stroke_color") and value else value
    if "size" in patch and "auto_fit" not in patch:
        patch["auto_fit"] = False
    for layer_id in args["layer_ids"]:
        context.workspace.update_text_block(project, page, layer_id, {"typography": patch})
    return {"updated": args["layer_ids"], "typography": patch}


@tool(
    "set_layer_visibility",
    "Show or hide layers, or set their opacity (0 to 1).",
    {"page_id": _PAGE_ID, "layer_ids": _LAYER_IDS, "visible": {"type": "boolean"}, "opacity": {"type": "number", "minimum": 0, "maximum": 1}},
    required=("layer_ids",),
    mutates=True,
)
def set_layer_visibility(context: ToolContext, args: dict[str, Any]) -> Any:
    page = context.workspace.set_layer_visibility(context.project(), context.page(args.get("page_id")), args["layer_ids"], args.get("visible"), args.get("opacity"))
    return {"updated": args["layer_ids"], "revision": page.revision}


@tool(
    "create_text_block",
    "Add a text block with its own rectangular frame (page pixels), optionally with a translation.",
    {
        "page_id": _PAGE_ID,
        "x": {"type": "number"},
        "y": {"type": "number"},
        "width": {"type": "number"},
        "height": {"type": "number"},
        "translation": {"type": "string"},
    },
    required=("x", "y", "width", "height"),
    mutates=True,
)
def create_text_block(context: ToolContext, args: dict[str, Any]) -> Any:
    project, page_id = context.project(), context.page(args.get("page_id"))
    bounds = {key: float(args[key]) for key in ("x", "y", "width", "height")}
    page = context.workspace.create_text_block(project, page_id, bounds)
    layer_id = page.blocks[-1].layer_id
    if args.get("translation"):
        context.workspace.update_text_block(project, page_id, layer_id, {"translation": args["translation"]})
    return {"layer_id": layer_id}


@tool(
    "delete_text_blocks",
    "Delete text blocks from a page. This can be undone.",
    {"page_id": _PAGE_ID, "layer_ids": _LAYER_IDS},
    required=("layer_ids",),
    mutates=True,
)
def delete_text_blocks(context: ToolContext, args: dict[str, Any]) -> Any:
    project, page = context.project(), context.page(args.get("page_id"))
    for layer_id in args["layer_ids"]:
        context.workspace.delete_text_block(project, page, layer_id)
    return {"deleted": args["layer_ids"]}


_EDIT_PROMPT = (
    "{scope}\n\n{instruction}\n\n"
    "Change only what the instruction asks for{focus}. Keep everything else exactly as it is: the artwork, line "
    "weight, screentones, colours, framing and composition. Keep the whole image the same size and do not add borders."
)


def _region_box(args: dict[str, Any], blocks: dict[str, Any]) -> tuple[int, int, int, int]:
    """The union of ``region`` and the frames of ``layer_ids``, in page pixels."""
    boxes = []
    if args.get("region"):
        r = args["region"]
        boxes.append((float(r["x"]), float(r["y"]), float(r["x"]) + float(r["width"]), float(r["y"]) + float(r["height"])))
    for layer_id in args.get("layer_ids") or []:
        block = blocks.get(layer_id)
        if block is None:
            raise KeyError(f"the page has no text block {layer_id}")
        if block.bounds is None:
            raise ValueError(f"text block {layer_id} has no frame; give a region instead")
        b = block.bounds
        boxes.append((b.x, b.y, b.x + b.width, b.y + b.height))
    if not boxes:
        raise ValueError("give a region or layer_ids, or use mode 'page'")
    return (
        math.floor(min(b[0] for b in boxes)),
        math.floor(min(b[1] for b in boxes)),
        math.ceil(max(b[2] for b in boxes)),
        math.ceil(max(b[3] for b in boxes)),
    )


@tool(
    "edit_image",
    "Redraw part of a page's art with an image model (the signed-in ChatGPT account's, Nano Banana on Urakatsu "
    "Cloud, or Antigravity's subscription image model) and add the result as a new "
    "'edit' raster layer above the art. For lettering typesetting cannot redo, above all sound effects: give the "
    "region in page pixels, or the layer_ids of text blocks whose frames cover it, and an instruction saying exactly "
    "what to change, e.g. \"Translate the sound effect ドドド into English as RUMBLE, hand-lettered in the same style, "
    "size, angle and colour.\" Name the target language. Only the region changes; the model also sees a margin "
    "around it for context. Covered text blocks are hidden (hide_text) so typeset text does not draw over the edit. "
    "mode 'page' redraws the whole page, translating all of its lettering into the art and hiding every text block; "
    "the model draws at most 1536 pixels on the long side, so large pages come back softer. base 'source' (default) "
    "is the original scan with its original lettering; 'current' is the page as edited (cleanup, paint, earlier "
    "edits) without text. Takes up to a few minutes and uses the ChatGPT plan's image limit, or one image of the "
    "Urakatsu Cloud plan; one undo removes it.",
    {
        "page_id": _PAGE_ID,
        "instruction": {"type": "string"},
        "mode": {"type": "string", "enum": ["region", "page"]},
        "region": {
            "type": "object",
            "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "width": {"type": "number"}, "height": {"type": "number"}},
            "required": ["x", "y", "width", "height"],
            "additionalProperties": False,
        },
        "layer_ids": _LAYER_IDS,
        "base": {"type": "string", "enum": ["source", "current"]},
        "hide_text": {"type": "boolean", "description": "Hide the covered text blocks (default true)."},
        "quality": {"type": "string", "enum": list(QUALITIES)},
    },
    required=("instruction",),
    mutates=True,
    available=lambda context: context.image_editor is not None,
)
async def edit_image(context: ToolContext, args: dict[str, Any]) -> Any:
    project, page_id = context.project(), context.page(args.get("page_id"))
    if context.image_editor is None:
        raise ValueError(
            "no image model is available; sign in with ChatGPT, sign in with Antigravity, or allow image generation on your Urakatsu Cloud key"
        )
    instruction = str(args["instruction"]).strip()
    if not instruction:
        raise ValueError("the instruction is empty")
    page = context.workspace.page(project, page_id)
    width, height = int(page.width), int(page.height)
    hide_text = args.get("hide_text", True)
    whole = (args.get("mode") or "region") == "page"
    hide: tuple[str, ...] = ()
    if whole:
        region = None
        scope, focus = "This is a whole manga page.", ""
    else:
        left, top, right, bottom = _region_box(args, {b.layer_id: b for b in page.blocks})
        left, top, right, bottom = max(left, 0), max(top, 0), min(right, width), min(bottom, height)
        if right - left < 4 or bottom - top < 4:
            raise ValueError(f"the region is outside the page or too small (the page is {width}x{height})")
        region = Box(left, top, right, bottom)
        hide = tuple(args.get("layer_ids") or []) if hide_text else ()
        scope, focus = "This is a crop of a manga page.", ", in the middle of the image; the edges are only context"
    art = await asyncio.to_thread(context.workspace.page_art, project, page_id, args.get("base") or "source")
    prompt = _EDIT_PROMPT.format(scope=scope, instruction=instruction, focus=focus)
    layer, window, size = await edit_region(context.image_editor, art, region, prompt, args.get("quality") or "auto")
    name = "Edit: " + (instruction if len(instruction) <= 40 else instruction[:39].rstrip() + "…")
    view, layer_id, hidden = context.workspace.add_raster_layer(
        project, page_id, name, layer, hide_layers=hide, hide_all_text=whole and hide_text
    )
    box = region or Box(0, 0, width, height)
    return {
        "layer_id": layer_id,
        "page_id": page_id,
        "page": {"width": width, "height": height},
        "region": {"x": box.left, "y": box.top, "width": box.width, "height": box.height},
        "sent": {"x": window.left, "y": window.top, "width": window.width, "height": window.height, "size": f"{size[0]}x{size[1]}"},
        "hidden_text_layers": hidden,
        "revision": view.revision,
    }


def fill_model(context: ToolContext) -> dict[str, Any]:
    """The generative fill model and how it reads a prompt: ``prompted`` models follow one,
    ``instructed`` ones take it as an edit instruction rather than a description (``None``
    when it depends on the installed model, as for the diffusion-model provider)."""
    from urakatsu.core.registry import registry

    provider = context.workspace.config.fill_provider()
    try:
        cls = registry.get(Stage.INPAINTING, provider)
    except KeyError:
        return {"provider": provider, "name": provider, "prompted": False, "instructed": False}
    prompted = bool(getattr(cls, "prompted", False))
    instructed: Optional[bool] = bool(getattr(cls, "instructed", False))
    if prompted and not instructed and cls.uses_catalog():
        instructed = None
    return {"provider": provider, "name": cls.name or cls.id, "prompted": prompted, "instructed": instructed}


def _mask_png(width: int, height: int, box: tuple[int, int, int, int], polygon: Optional[list[dict[str, Any]]]) -> bytes:
    """A page-sized mask, white where the fill model repaints (the canvas's selection mask)."""
    from PIL import Image, ImageDraw

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    if polygon:
        draw.polygon([(float(p["x"]), float(p["y"])) for p in polygon], fill=255)
    else:
        left, top, right, bottom = box
        draw.rectangle((left, top, right - 1, bottom - 1), fill=255)
    out = io.BytesIO()
    mask.save(out, "PNG")
    return out.getvalue()


@tool(
    "fill_region",
    "Repaint part of a page's art with the generative fill model on this machine (or the worker it runs on): the "
    "same as the canvas's selection + Generate. The fill model is the 'fill' stage (get_pipeline; change it with "
    "configure_stage, e.g. to a diffusion model such as FLUX.2 Klein). Give the area as a region in page pixels, a "
    "polygon, or the layer_ids of text blocks whose frames cover it. prompt: for a model that follows edit "
    "instructions say what to change, e.g. \"Replace the sound effect with the English word BOOM, hand-lettered in "
    "the same style\"; for one that takes a description, describe what belongs there, e.g. \"night sky with "
    "stars\"; an empty prompt removes what is there. A model that is not prompted (LaMa, AOT) only removes. The "
    "result goes into the page's Cleanup layer as a user edit; one undo removes it. hide_text (default true) hides "
    "the text blocks named in layer_ids so typeset text does not cover the result.",
    {
        "page_id": _PAGE_ID,
        "prompt": {"type": "string"},
        "region": {
            "type": "object",
            "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "width": {"type": "number"}, "height": {"type": "number"}},
            "required": ["x", "y", "width", "height"],
            "additionalProperties": False,
        },
        "polygon": {
            "type": "array",
            "items": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}}, "required": ["x", "y"], "additionalProperties": False},
            "description": "At least three points in page pixels; used instead of region for an irregular area.",
        },
        "layer_ids": _LAYER_IDS,
        "hide_text": {"type": "boolean"},
    },
    mutates=True,
)
async def fill_region(context: ToolContext, args: dict[str, Any]) -> Any:
    project, page_id = context.project(), context.page(args.get("page_id"))
    page = context.workspace.page(project, page_id)
    width, height = int(page.width), int(page.height)
    polygon = args.get("polygon") or None
    if polygon:
        if len(polygon) < 3:
            raise ValueError("a polygon needs at least three points")
        xs, ys = [float(p["x"]) for p in polygon], [float(p["y"]) for p in polygon]
        box = (math.floor(min(xs)), math.floor(min(ys)), math.ceil(max(xs)), math.ceil(max(ys)))
    else:
        box = _region_box(args, {b.layer_id: b for b in page.blocks})
    left, top, right, bottom = max(box[0], 0), max(box[1], 0), min(box[2], width), min(box[3], height)
    if right - left < 4 or bottom - top < 4:
        raise ValueError(f"the area is outside the page or too small (the page is {width}x{height})")
    model = fill_model(context)
    asked = str(args.get("prompt") or "").strip()
    prompt = asked if model["prompted"] else ""  # LaMa and AOT refuse a prompt; empty removes
    job = await context.workspace.start_run(
        project,
        Operation.only(Stage.INPAINTING),
        [page_id],
        inpainting_mask=_mask_png(width, height, (left, top, right, bottom), polygon),
        fill_prompt=prompt,
    )
    result = await _follow(context, job)
    if result["status"] == "failed":
        raise ValueError(result["error"] or "the fill failed")
    hidden: list[str] = []
    layer_ids = list(args.get("layer_ids") or [])
    if result["status"] == "completed" and layer_ids and args.get("hide_text", True):
        context.workspace.set_layer_visibility(project, page_id, layer_ids, False, None)
        hidden = layer_ids
    out: dict[str, Any] = {
        **result,
        "page_id": page_id,
        "area": {"x": left, "y": top, "width": right - left, "height": bottom - top},
        "fill_model": model,
        "hidden_text_layers": hidden,
    }
    if asked and not model["prompted"]:
        out["note"] = f"{model['name']} does not follow prompts, so it removed what was there"
    return out


@tool("undo", "Undo the last change to the open project.", mutates=True)
def undo(context: ToolContext, args: dict[str, Any]) -> Any:
    view = context.workspace.undo(context.project())
    return {"can_undo": view.can_undo, "can_redo": view.can_redo}


@tool("redo", "Redo the last undone change to the open project.", mutates=True)
def redo(context: ToolContext, args: dict[str, Any]) -> Any:
    view = context.workspace.redo(context.project())
    return {"can_undo": view.can_undo, "can_redo": view.can_redo}


# -- pipeline and settings ------------------------------------------------------------------------


@tool(
    "run_pipeline",
    "Run pipeline stages and wait for them to finish. mode: full (every stage), through (every stage up to "
    "and including `stage`), only (just `stage`), or stages (the listed `stages`). scope: page (the open page, "
    "or page_ids), chapter (the open page's chapter, or chapter_id), or project. Re-runs never overwrite text "
    "the user (or you) edited.",
    {
        "mode": {"type": "string", "enum": ["full", "through", "only", "stages"]},
        "stage": {"type": "string", "enum": STAGES},
        "stages": {"type": "array", "items": {"type": "string", "enum": STAGES}},
        "scope": {"type": "string", "enum": ["page", "chapter", "project"]},
        "page_ids": {"type": "array", "items": {"type": "string"}},
        "chapter_id": {"type": "string"},
    },
    required=("mode", "scope"),
    mutates=True,
)
async def run_pipeline(context: ToolContext, args: dict[str, Any]) -> Any:
    project = context.project()
    mode = args["mode"]
    if mode == "full":
        operation = Operation.full()
    elif mode in ("through", "only"):
        if not args.get("stage"):
            raise ValueError(f"mode {mode!r} needs a stage")
        stage = Stage.parse(args["stage"])
        operation = Operation.through(stage) if mode == "through" else Operation.only(stage)
    else:
        operation = Operation.select([Stage.parse(s) for s in args.get("stages") or []])
    scope = args["scope"]
    if scope == "page":
        page_ids: Optional[list[str]] = list(args.get("page_ids") or [context.page(None)])
    elif scope == "chapter":
        page_ids = list(_chapter_pages(context, args.get("chapter_id")))
    else:
        page_ids = None
    job = await context.workspace.start_run(project, operation, page_ids)
    return await _follow(context, job)


async def _follow(context: ToolContext, job) -> dict[str, Any]:
    """Streams a run's progress to the UI until it ends; stopping the assistant stops the run."""
    try:
        async for progress in context.workspace.events(job.id):
            if progress.kind is ProgressKind.STEP:  # live previews are for the canvas, not the assistant
                continue
            context.emit(
                {
                    "type": "progress",
                    "kind": progress.kind.value,
                    "page_id": progress.page,
                    "stage": progress.stage.value if progress.stage else None,
                    "model": progress.model,
                    "completed": progress.completed,
                    "total": progress.total,
                    "message": progress.message,
                }
            )
    except asyncio.CancelledError:
        # Stopping the assistant stops the run it started.
        context.workspace.stop(job.id)
        raise
    return {"status": job.status, "completed": job.completed, "total": job.total, "error": job.error}


@tool(
    "configure_translation",
    "Change translation settings: target language (a BCP 47 tag from get_translation_settings), custom "
    "instructions for the translator (style, honorifics; they apply to every project, so a series' names "
    "belong in save_knowledge; empty string clears them), or the provider and model (from list_translation_models).",
    {
        "target_language": {"type": "string"},
        "instructions": {"type": "string"},
        "provider": {"type": "string"},
        "model": {"type": "string"},
    },
    mutates=True,
    access="full",
)
def configure_translation(context: ToolContext, args: dict[str, Any]) -> Any:
    config = context.workspace.config.model_copy(deep=True)
    translation = config.translation
    if "target_language" in args:
        translation.target_language = args["target_language"]
    if "instructions" in args:
        translation.instructions = args["instructions"] or None
    if "provider" in args:
        translation.model.provider = args["provider"]
        translation.model.model = args.get("model")
    elif "model" in args:
        translation.model.model = args["model"]
    context.workspace.set_config(config)
    context.changed.add("config")
    return get_translation_settings.handler(context, {})


@tool("open_page", "Show a page in the editor so the user can see it.", {"page_id": {"type": "string"}}, required=("page_id",))
def open_page(context: ToolContext, args: dict[str, Any]) -> Any:
    page = context.workspace.page(context.project(), args["page_id"])
    context.page_id = page.id
    context.emit({"type": "ui", "action": "open_page", "page_id": page.id})
    return {"opened": page.id, "name": page.name}


APP_TOOLS: list[Tool] = [
    list_projects,
    get_project,
    get_page,
    view_page,
    search_text,
    get_knowledge,
    save_knowledge,
    delete_knowledge,
    get_translation_settings,
    list_translation_models,
    list_fonts,
    edit_text_blocks,
    set_typography,
    set_layer_visibility,
    create_text_block,
    delete_text_blocks,
    edit_image,
    fill_region,
    undo,
    redo,
    run_pipeline,
    configure_translation,
    open_page,
]
