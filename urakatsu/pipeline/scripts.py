"""Proofreader script round-trip: export and import text blocks as ``.docx``, LabelPlus ``.txt``, or ``.json``.

Exports a chapter's (or selected pages' / chapters' / project's) text blocks in canvas numbering
order (1-based) so external translators and proofreaders can edit them in Microsoft Word, Google
Docs, LabelPlus, BallonsTranslator, or any JSON editor, then writes edited translations back into
the matching blocks in one undoable scene commit without touching block geometry, typography,
lettering styles, visibility, source text, or raster/mask layers.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any, Literal, Optional
from xml.etree import ElementTree as ET

from pydantic import BaseModel, Field

from urakatsu.pipeline.projects import chapters_of
from urakatsu.scene import components as c
from urakatsu.scene.scene import Snapshot
from urakatsu.scene.session import Session
from urakatsu.service.views import PageView, page_view

ScriptFormat = Literal["docx", "labelplus", "json"]

SCRIPT_MEDIA_TYPES: dict[ScriptFormat, str] = {
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "labelplus": "text/plain; charset=utf-8",
    "json": "application/json; charset=utf-8",
}

SCRIPT_EXTENSIONS: dict[ScriptFormat, str] = {
    "docx": "docx",
    "labelplus": "txt",
    "json": "json",
}

FORMAT_ALIASES: dict[str, ScriptFormat] = {
    "docx": "docx",
    "word": "docx",
    "labelplus": "labelplus",
    "txt": "labelplus",
    "lp": "labelplus",
    "json": "json",
}

SCRIPT_JSON_FORMAT = "urakatsu-script"
SCRIPT_JSON_VERSION = 1

# OOXML namespaces
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML_NS = "http://www.w3.org/XML/1998/namespace"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

_XML_INVALID_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
_LP_PAGE_RE = re.compile(r"^>{4,}\[(.+?)\]<{4,}\s*$")
_LP_BLOCK_RE = re.compile(r"^-{4,}\[(\d+)\]-{4,}(?:\[([^\]]*)\])?\s*$")
_DOCX_PAGE_RE = re.compile(r"^page\s+(\d+)\s*(?:[—–\-:]|\|)\s*(.+)$", re.IGNORECASE)
_NUMBERED_BLOCK_RE = re.compile(r"^(?:\[(\d+)\]|#?(\d+)[.)])\s*(.*)$")
_EXPORT_PREFIX_RE = re.compile(r"^\d{4,}_")


@dataclass
class ScriptBlock:
    index: int
    layer_id: Optional[str] = None
    content_id: Optional[str] = None
    source_text: Optional[str] = None
    translation: Optional[str] = None
    bounds: Optional[dict[str, float]] = None
    role: Optional[str] = None
    coords: Optional[tuple[float, float, int]] = None


@dataclass
class ScriptPage:
    name: str
    id: Optional[str] = None
    index: Optional[int] = None
    chapter_id: Optional[str] = None
    chapter_name: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    blocks: list[ScriptBlock] = field(default_factory=list)


@dataclass
class ScriptDocument:
    pages: list[ScriptPage] = field(default_factory=list)
    project_id: Optional[str] = None
    project_name: str = ""
    target_language: Optional[str] = None


class ScriptBlockChange(BaseModel):
    page_id: str
    page_name: str
    layer_id: str
    block_index: int
    source_text: str = ""
    before: str = ""
    after: str = ""
    changed: bool = True


class ScriptUnmatchedEntry(BaseModel):
    page_name: str
    page_index: Optional[int] = None
    block_index: Optional[int] = None
    layer_id: Optional[str] = None
    translation: str = ""
    reason: str


class ScriptImportReport(BaseModel):
    format: ScriptFormat
    applied: bool
    total_entries: int = 0
    matched_blocks: int = 0
    changed_blocks: int = 0
    unchanged_blocks: int = 0
    unmatched_entries: int = 0
    pages_matched: int = 0
    pages_changed: int = 0
    changes: list[ScriptBlockChange] = Field(default_factory=list)
    unmatched: list[ScriptUnmatchedEntry] = Field(default_factory=list)
    revision: int = 0


def normalize_format(fmt: str) -> ScriptFormat:
    key = fmt.strip().lower().lstrip(".")
    resolved = FORMAT_ALIASES.get(key)
    if resolved is None:
        raise ValueError(f"unsupported script format {fmt!r}; use docx, labelplus (or txt), or json")
    return resolved


def detect_format(filename: Optional[str], data: bytes) -> ScriptFormat:
    if filename:
        suffix = PurePosixPath(filename).suffix.lower().lstrip(".")
        if suffix in FORMAT_ALIASES:
            return FORMAT_ALIASES[suffix]
    if data[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                if "word/document.xml" in archive.namelist():
                    return "docx"
        except zipfile.BadZipFile:
            pass
    stripped = data.lstrip(b"\xef\xbb\xbf \t\r\n")
    if stripped.startswith((b"{", b"[")):
        return "json"
    return "labelplus"


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _clean_xml_text(text: str) -> str:
    return _XML_INVALID_RE.sub("", _normalize_newlines(text))


# ---- extraction from scene snapshot ---------------------------------------------------------------


def build_script_document(
    snapshot: Snapshot,
    project_id: str,
    project_name: str,
    page_ids: list[str],
    target_language: Optional[str] = None,
    include_source: bool = True,
) -> ScriptDocument:
    """Extracts a :class:`ScriptDocument` for ``page_ids`` in the given order."""
    chapter_for_page: dict[str, tuple[str, str]] = {}
    for chapter in chapters_of(snapshot):
        for pid in chapter.pages:
            chapter_for_page[pid] = (chapter.id, chapter.name)

    pages: list[ScriptPage] = []
    for page_index, page_id in enumerate(page_ids, start=1):
        pv = page_view(snapshot, page_id)
        chapter_id, chapter_name = chapter_for_page.get(page_id, (None, None))
        blocks: list[ScriptBlock] = []
        for block_index, block in enumerate(pv.blocks, start=1):
            bounds_dict = None
            coords: tuple[float, float, int] = (0.5, 0.5, 1)
            if block.bounds is not None:
                bounds_dict = {
                    "x": round(block.bounds.x, 2),
                    "y": round(block.bounds.y, 2),
                    "width": round(block.bounds.width, 2),
                    "height": round(block.bounds.height, 2),
                }
                if pv.width > 0 and pv.height > 0:
                    cx = min(max((block.bounds.x + block.bounds.width / 2.0) / pv.width, 0.0), 1.0)
                    cy = min(max((block.bounds.y + block.bounds.height / 2.0) / pv.height, 0.0), 1.0)
                    group = 2 if (block.role or "").lower() in ("sfx", "sound_effect", "outside") else 1
                    coords = (cx, cy, group)
            blocks.append(
                ScriptBlock(
                    index=block_index,
                    layer_id=block.layer_id,
                    content_id=block.content_id,
                    source_text=(block.source_text or "") if include_source else None,
                    translation=block.translation or "",
                    bounds=bounds_dict,
                    role=block.role,
                    coords=coords,
                )
            )
        pages.append(
            ScriptPage(
                id=pv.id,
                index=page_index,
                name=pv.name,
                chapter_id=chapter_id,
                chapter_name=chapter_name,
                width=pv.width,
                height=pv.height,
                blocks=blocks,
            )
        )

    return ScriptDocument(
        pages=pages,
        project_id=project_id,
        project_name=project_name,
        target_language=target_language,
    )


# ---- JSON format ----------------------------------------------------------------------------------


def dump_json(doc: ScriptDocument, include_source: bool = True) -> bytes:
    chapters_seen: dict[str, str] = {}
    for page in doc.pages:
        if page.chapter_id and page.chapter_id not in chapters_seen:
            chapters_seen[page.chapter_id] = page.chapter_name or ""

    payload: dict[str, Any] = {
        "format": SCRIPT_JSON_FORMAT,
        "version": SCRIPT_JSON_VERSION,
        "project_id": doc.project_id,
        "project_name": doc.project_name,
        "target_language": doc.target_language,
        "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "chapters": [{"id": cid, "name": cname} for cid, cname in chapters_seen.items()],
        "pages": [
            {
                "id": page.id,
                "index": page.index,
                "name": page.name,
                "chapter_id": page.chapter_id,
                "chapter_name": page.chapter_name,
                "width": page.width,
                "height": page.height,
                "blocks": [
                    {
                        "index": block.index,
                        "layer_id": block.layer_id,
                        "content_id": block.content_id,
                        **({"source_text": block.source_text or ""} if include_source else {}),
                        "translation": block.translation if block.translation is not None else "",
                        **({"bounds": block.bounds} if block.bounds is not None else {}),
                        **({"role": block.role} if block.role is not None else {}),
                    }
                    for block in page.blocks
                ],
            }
            for page in doc.pages
        ],
    }
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def parse_json(data: bytes) -> ScriptDocument:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"JSON script is not valid UTF-8: {error}") from error
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON script: {error.msg} (line {error.lineno})") from error

    if isinstance(raw, list):
        raw_pages = raw
        project_id = None
        project_name = ""
        target_language = None
    elif isinstance(raw, dict) and isinstance(raw.get("pages"), list):
        raw_pages = raw["pages"]
        project_id = raw.get("project_id") if isinstance(raw.get("project_id"), str) else None
        project_name = raw.get("project_name") if isinstance(raw.get("project_name"), str) else ""
        target_language = raw.get("target_language") if isinstance(raw.get("target_language"), str) else None
    else:
        raise ValueError("JSON script must be an object with a 'pages' list (or a list of pages)")

    pages: list[ScriptPage] = []
    for p_pos, raw_page in enumerate(raw_pages, start=1):
        if not isinstance(raw_page, dict):
            raise ValueError(f"Page entry #{p_pos} in JSON script must be an object")
        raw_blocks = raw_page.get("blocks")
        if raw_blocks is None:
            raw_blocks = []
        if not isinstance(raw_blocks, list):
            raise ValueError(f"Page entry #{p_pos} 'blocks' must be a list")
        blocks: list[ScriptBlock] = []
        for b_pos, raw_block in enumerate(raw_blocks, start=1):
            if not isinstance(raw_block, dict):
                raise ValueError(f"Block entry #{b_pos} on page #{p_pos} must be an object")
            idx_val = raw_block.get("index", b_pos)
            try:
                idx = int(idx_val)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid block index {idx_val!r} on page #{p_pos}") from error
            translation = raw_block.get("translation")
            if translation is not None and not isinstance(translation, str):
                translation = str(translation)
            source = raw_block.get("source_text")
            if source is not None and not isinstance(source, str):
                source = str(source)
            layer_id = raw_block.get("layer_id")
            content_id = raw_block.get("content_id")
            blocks.append(
                ScriptBlock(
                    index=idx,
                    layer_id=str(layer_id) if isinstance(layer_id, str) and layer_id else None,
                    content_id=str(content_id) if isinstance(content_id, str) and content_id else None,
                    source_text=source,
                    translation=translation,
                )
            )
        p_idx = raw_page.get("index")
        try:
            page_index = int(p_idx) if p_idx is not None else p_pos
        except (TypeError, ValueError):
            page_index = p_pos
        page_id = raw_page.get("id")
        chapter_id = raw_page.get("chapter_id")
        chapter_name = raw_page.get("chapter_name")
        page_name = raw_page.get("name")
        pages.append(
            ScriptPage(
                id=str(page_id) if isinstance(page_id, str) and page_id else None,
                index=page_index,
                name=str(page_name) if isinstance(page_name, str) else "",
                chapter_id=str(chapter_id) if isinstance(chapter_id, str) and chapter_id else None,
                chapter_name=str(chapter_name) if isinstance(chapter_name, str) and chapter_name else None,
                blocks=blocks,
            )
        )

    return ScriptDocument(pages=pages, project_id=project_id, project_name=project_name, target_language=target_language)


# ---- LabelPlus .txt format ------------------------------------------------------------------------


def dump_labelplus(doc: ScriptDocument) -> bytes:
    """Serializes ``doc`` in standard LabelPlus v1.0 format (compatible with LabelPlus & BallonsTranslator)."""
    lines: list[str] = [
        "1,0",
        "-",
        "框内",
        "框外",
        "-",
        f"Exported by Urakatsu{f' - {doc.project_name}' if doc.project_name else ''}",
        "",
    ]
    for page in doc.pages:
        lines.append(f">>>>>>>>[{page.name}]<<<<<<<<")
        for block in page.blocks:
            cx, cy, group = block.coords if block.coords is not None else (0.5, 0.5, 1)
            lines.append(f"----------------[{block.index}]----------------[{cx:.3f},{cy:.3f},{group}]")
            text = _normalize_newlines(block.translation or "")
            if text:
                lines.append(text)
            lines.append("")
        if not page.blocks:
            lines.append("")
    return ("\n".join(lines)).encode("utf-8")


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16", "gb18030", "cp932"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Script file encoding is not supported (expected UTF-8)")


def _parse_lp_coords(raw: Optional[str]) -> Optional[tuple[float, float, int]]:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) < 2:
        return None
    try:
        x = float(parts[0])
        y = float(parts[1])
        group = int(parts[2]) if len(parts) >= 3 else 1
        return (x, y, group)
    except ValueError:
        return None


def parse_labelplus(data: bytes) -> ScriptDocument:
    text = _normalize_newlines(_decode_text(data))
    pages: list[ScriptPage] = []
    current_page: Optional[ScriptPage] = None
    current_block: Optional[ScriptBlock] = None
    buffer: list[str] = []

    def flush_block() -> None:
        nonlocal current_block, buffer
        if current_block is None:
            return
        while buffer and buffer[-1] == "":
            buffer.pop()
        current_block.translation = "\n".join(buffer)
        if current_page is not None:
            current_page.blocks.append(current_block)
        current_block = None
        buffer = []

    for line in text.split("\n"):
        page_match = _LP_PAGE_RE.match(line)
        if page_match:
            flush_block()
            current_page = ScriptPage(name=page_match.group(1).strip(), index=len(pages) + 1)
            pages.append(current_page)
            continue
        block_match = _LP_BLOCK_RE.match(line)
        if block_match:
            flush_block()
            if current_page is None:
                # Some minimal snippets omit the page header; keep an unnamed page so it reports clearly.
                current_page = ScriptPage(name="", index=1)
                pages.append(current_page)
            current_block = ScriptBlock(
                index=int(block_match.group(1)),
                coords=_parse_lp_coords(block_match.group(2)),
            )
            buffer = []
            continue
        if current_block is not None:
            buffer.append(line)

    flush_block()
    if not pages:
        raise ValueError("File is not a valid LabelPlus script (no >>>>>>>>[page]<<<<<<<< markers found)")
    return ScriptDocument(pages=pages)


# ---- .docx (OOXML) format -------------------------------------------------------------------------


def _w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def _sub(parent: ET.Element, tag: str, attrib: Optional[dict[str, str]] = None, text: Optional[str] = None) -> ET.Element:
    elem = ET.SubElement(parent, _w(tag), attrib or {})
    if text is not None:
        elem.text = text
    return elem


def _add_paragraph(
    parent: ET.Element,
    text: str,
    *,
    style: Optional[str] = None,
    bold: bool = False,
    italic: bool = False,
    color: Optional[str] = None,
    size_half_pt: Optional[int] = None,
    align: Optional[str] = None,
    space_before: Optional[int] = None,
    space_after: Optional[int] = None,
    keep_next: bool = False,
) -> ET.Element:
    p = _sub(parent, "p")
    p_pr = _sub(p, "pPr")
    if style:
        _sub(p_pr, "pStyle", {_w("val"): style})
    if keep_next:
        _sub(p_pr, "keepNext")
    if align:
        _sub(p_pr, "jc", {_w("val"): align})
    if space_before is not None or space_after is not None:
        sp_attrs: dict[str, str] = {}
        if space_before is not None:
            sp_attrs[_w("before")] = str(space_before)
        if space_after is not None:
            sp_attrs[_w("after")] = str(space_after)
        _sub(p_pr, "spacing", sp_attrs)
    if len(p_pr) == 0:
        p.remove(p_pr)

    clean = _clean_xml_text(text)
    if clean != "":
        r = _sub(p, "r")
        r_pr = _sub(r, "rPr")
        if bold:
            _sub(r_pr, "b")
        if italic:
            _sub(r_pr, "i")
        if color:
            _sub(r_pr, "color", {_w("val"): color})
        if size_half_pt is not None:
            _sub(r_pr, "sz", {_w("val"): str(size_half_pt)})
            _sub(r_pr, "szCs", {_w("val"): str(size_half_pt)})
        if len(r_pr) == 0:
            r.remove(r_pr)
        t = _sub(r, "t", {f"{{{XML_NS}}}space": "preserve"}, clean)
        _ = t
    return p


def _add_cell(
    row: ET.Element,
    text: str,
    width_dxa: int,
    *,
    bold: bool = False,
    color: Optional[str] = None,
    fill: Optional[str] = None,
    align: Optional[str] = None,
    size_half_pt: int = 20,
) -> ET.Element:
    tc = _sub(row, "tc")
    tc_pr = _sub(tc, "tcPr")
    _sub(tc_pr, "tcW", {_w("w"): str(width_dxa), _w("type"): "dxa"})
    if fill:
        _sub(tc_pr, "shd", {_w("val"): "clear", _w("color"): "auto", _w("fill"): fill})
    _sub(tc_pr, "vAlign", {_w("val"): "top"})
    lines = _clean_xml_text(text).split("\n")
    for idx, line in enumerate(lines):
        _add_paragraph(
            tc,
            line,
            bold=bold,
            color=color,
            size_half_pt=size_half_pt,
            align=align,
            space_before=0,
            space_after=40 if idx < len(lines) - 1 else 0,
        )
    return tc


def _xml_bytes(root: ET.Element) -> bytes:
    return b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n' + ET.tostring(root, encoding="utf-8")


def dump_docx(doc: ScriptDocument, include_source: bool = True) -> bytes:
    """Builds a Word / Google Docs compatible ``.docx`` script grouped by page."""
    ET.register_namespace("w", W_NS)
    ET.register_namespace("r", R_NS)

    document = ET.Element(_w("document"))
    body = _sub(document, "body")

    chapters = list(dict.fromkeys(p.chapter_name for p in doc.pages if p.chapter_name))
    title = doc.project_name or "Urakatsu Script"
    if len(chapters) == 1:
        title = f"{title} — {chapters[0]}" if doc.project_name else chapters[0]

    _add_paragraph(body, title, style="Title", bold=True, size_half_pt=32, color="111827", space_after=80)
    _add_paragraph(
        body,
        "Edit the Translation column and import this file back into Urakatsu. Keep page headings and block numbers intact.",
        italic=True,
        size_half_pt=18,
        color="6B7280",
        space_after=200,
    )

    # 6.5 in printable width at 1 in margins = 9360 dxa; 0.75 in margins = 10080 dxa.
    col_widths = (640, 4200, 5240) if include_source else (640, 9440)
    total_width = sum(col_widths)

    for idx, page in enumerate(doc.pages, start=1):
        p_num = page.index or idx
        heading = f"Page {p_num} — {page.name}"
        _add_paragraph(
            body,
            heading,
            style="Heading2",
            bold=True,
            size_half_pt=24,
            color="1F2937",
            space_before=240 if idx > 1 else 80,
            space_after=100,
            keep_next=True,
        )
        if not page.blocks:
            _add_paragraph(body, "(No text blocks on this page)", italic=True, size_half_pt=18, color="9CA3AF", space_after=120)
            continue

        tbl = _sub(body, "tbl")
        tbl_pr = _sub(tbl, "tblPr")
        _sub(tbl_pr, "tblW", {_w("w"): str(total_width), _w("type"): "dxa"})
        _sub(tbl_pr, "tblLayout", {_w("type"): "fixed"})
        borders = _sub(tbl_pr, "tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            _sub(borders, edge, {_w("val"): "single", _w("sz"): "4", _w("space"): "0", _w("color"): "D1D5DB"})
        cell_mar = _sub(tbl_pr, "tblCellMar")
        for side, val in (("top", "80"), ("bottom", "80"), ("left", "120"), ("right", "120")):
            _sub(cell_mar, side, {_w("w"): val, _w("type"): "dxa"})

        grid = _sub(tbl, "tblGrid")
        for width in col_widths:
            _sub(grid, "gridCol", {_w("w"): str(width)})

        header_row = _sub(tbl, "tr")
        header_pr = _sub(header_row, "trPr")
        _sub(header_pr, "tblHeader")
        _sub(header_pr, "cantSplit")
        if include_source:
            _add_cell(header_row, "#", col_widths[0], bold=True, color="374151", fill="F3F4F6", align="center", size_half_pt=19)
            _add_cell(header_row, "Source", col_widths[1], bold=True, color="374151", fill="F3F4F6", size_half_pt=19)
            _add_cell(header_row, "Translation", col_widths[2], bold=True, color="374151", fill="F3F4F6", size_half_pt=19)
        else:
            _add_cell(header_row, "#", col_widths[0], bold=True, color="374151", fill="F3F4F6", align="center", size_half_pt=19)
            _add_cell(header_row, "Translation", col_widths[1], bold=True, color="374151", fill="F3F4F6", size_half_pt=19)

        for block in page.blocks:
            tr = _sub(tbl, "tr")
            tr_pr = _sub(tr, "trPr")
            _sub(tr_pr, "cantSplit")
            if include_source:
                _add_cell(tr, str(block.index), col_widths[0], color="6B7280", align="center", size_half_pt=19)
                _add_cell(tr, block.source_text or "", col_widths[1], color="4B5563", size_half_pt=19)
                _add_cell(tr, block.translation or "", col_widths[2], color="111827", size_half_pt=20)
            else:
                _add_cell(tr, str(block.index), col_widths[0], color="6B7280", align="center", size_half_pt=19)
                _add_cell(tr, block.translation or "", col_widths[1], color="111827", size_half_pt=20)

    sect_pr = _sub(body, "sectPr")
    _sub(sect_pr, "pgSz", {_w("w"): "12240", _w("h"): "15840"})
    _sub(sect_pr, "pgMar", {_w("top"): "1080", _w("right"): "1080", _w("bottom"): "1080", _w("left"): "1080", _w("header"): "720", _w("footer"): "720", _w("gutter"): "0"})

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        "</Types>"
    ).encode("utf-8")

    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
        "</Relationships>"
    ).encode("utf-8")

    doc_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        "</Relationships>"
    ).encode("utf-8")

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f'<w:styles xmlns:w="{W_NS}">'
        "<w:docDefaults><w:rPrDefault><w:rPr>"
        '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri" w:eastAsia="Noto Sans CJK JP"/>'
        '<w:sz w:val="20"/><w:szCs w:val="20"/>'
        "</w:rPr></w:rPrDefault></w:docDefaults>"
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
        '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/>'
        '<w:rPr><w:b/><w:sz w:val="32"/><w:szCs w:val="32"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/>'
        '<w:pPr><w:keepNext/><w:outlineLvl w:val="1"/></w:pPr>'
        '<w:rPr><w:b/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr></w:style>'
        "</w:styles>"
    ).encode("utf-8")

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    core_props = ET.Element(
        "{http://schemas.openxmlformats.org/package/2006/metadata/core-properties}coreProperties",
        {
            "xmlns:dc": "http://purl.org/dc/elements/1.1/",
            "xmlns:dcterms": "http://purl.org/dc/terms/",
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
        },
    )
    ET.SubElement(core_props, "{http://purl.org/dc/elements/1.1/}title").text = _clean_xml_text(title)
    ET.SubElement(core_props, "{http://purl.org/dc/elements/1.1/}creator").text = "Urakatsu"
    created = ET.SubElement(
        core_props,
        "{http://purl.org/dc/terms/}created",
        {"{http://www.w3.org/2001/XMLSchema-instance}type": "dcterms:W3CDTF"},
    )
    created.text = now_iso

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", root_rels)
        archive.writestr("docProps/core.xml", _xml_bytes(core_props))
        archive.writestr("word/_rels/document.xml.rels", doc_rels)
        archive.writestr("word/styles.xml", styles_xml)
        archive.writestr("word/document.xml", _xml_bytes(document))
    return buffer.getvalue()


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _paragraph_text(p_elem: ET.Element) -> str:
    """Extracts visible text from a ``<w:p>``, honoring line breaks/tabs and Word Track Changes."""
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        name = _local(node.tag)
        # Skip deleted revisions, field instructions, and property blocks.
        if name in ("del", "delText", "instrText", "fldChar", "pPr", "rPr", "proofErr", "bookmarkStart", "bookmarkEnd"):
            return
        if name == "t":
            if node.text:
                parts.append(node.text)
            return
        if name in ("br", "cr"):
            parts.append("\n")
            return
        if name == "tab":
            parts.append("\t")
            return
        for child in node:
            walk(child)

    walk(p_elem)
    return "".join(parts)


def _paragraph_style(p_elem: ET.Element) -> str:
    for child in p_elem:
        if _local(child.tag) == "pPr":
            for prop in child:
                if _local(prop.tag) == "pStyle":
                    for attr_k, attr_v in prop.attrib.items():
                        if _local(attr_k) == "val":
                            return attr_v
    return ""


def _cell_text(tc_elem: ET.Element) -> str:
    paragraphs = [_paragraph_text(child) for child in tc_elem if _local(child.tag) == "p"]
    return "\n".join(paragraphs)


def _parse_block_number(raw: str) -> Optional[int]:
    cleaned = raw.strip().lstrip("#").strip("[](). ")
    if not cleaned:
        return None
    try:
        num = int(cleaned)
    except ValueError:
        return None
    return num if num >= 1 else None


def _detect_columns(header_cells: list[str]) -> Optional[tuple[int, Optional[int], int]]:
    """Detects ``(index_col, source_col, translation_col)`` if ``header_cells`` is a table header row."""
    idx_col: Optional[int] = None
    src_col: Optional[int] = None
    trans_col: Optional[int] = None

    for col, raw in enumerate(header_cells):
        token = re.sub(r"[^a-z0-9#]+", "", raw.strip().lower())
        if token in ("#", "no", "num", "number", "index", "idx", "block", "block#", "id") and idx_col is None:
            idx_col = col
        elif token in ("source", "original", "ocr", "raw", "sourcetext", "jp", "japanese") and src_col is None:
            src_col = col
        elif token in ("translation", "translated", "text", "tl", "proofread", "edited", "script", "english", "en") and trans_col is None:
            trans_col = col

    if trans_col is not None:
        if idx_col is None:
            idx_col = 0 if trans_col != 0 else -1
        return (idx_col, src_col, trans_col)
    if idx_col is not None and len(header_cells) >= 2:
        remaining = [i for i in range(len(header_cells)) if i != idx_col]
        if len(remaining) == 1:
            return (idx_col, None, remaining[0])
        return (idx_col, remaining[0], remaining[1])
    return None


def _heading_page_info(text: str, style: str) -> Optional[tuple[Optional[int], str]]:
    stripped = text.strip()
    if not stripped:
        return None
    lp = _LP_PAGE_RE.match(stripped)
    if lp:
        return (None, lp.group(1).strip())
    m = _DOCX_PAGE_RE.match(stripped)
    if m:
        return (int(m.group(1)), m.group(2).strip())
    norm_style = re.sub(r"\s+", "", style).lower()
    if norm_style in ("heading2", "heading3", "heading4"):
        return (None, stripped)
    return None


def parse_docx(data: bytes) -> ScriptDocument:
    """Parses a ``.docx`` script (table-based per page, or paragraph fallback)."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as error:
        raise ValueError("File is not a valid .docx document") from error

    with archive:
        if "word/document.xml" not in archive.namelist():
            raise ValueError("File is not a valid .docx document (missing word/document.xml)")
        xml_bytes = archive.read("word/document.xml")

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as error:
        raise ValueError(f"Malformed XML inside .docx document: {error}") from error

    body = next((child for child in root if _local(child.tag) == "body"), None)
    if body is None:
        raise ValueError("Malformed .docx document (missing document body)")

    pages: list[ScriptPage] = []
    current_page: Optional[ScriptPage] = None
    has_tables = False
    raw_paragraphs: list[tuple[str, str]] = []

    for child in body:
        tag = _local(child.tag)
        if tag == "p":
            text = _paragraph_text(child)
            style = _paragraph_style(child)
            raw_paragraphs.append((text, style))
            info = _heading_page_info(text, style)
            if info is not None:
                p_idx, p_name = info
                current_page = ScriptPage(name=p_name, index=p_idx if p_idx is not None else len(pages) + 1)
                pages.append(current_page)
        elif tag == "tbl":
            has_tables = True
            rows: list[list[str]] = []
            for tr in child:
                if _local(tr.tag) != "tr":
                    continue
                cells = [_cell_text(tc) for tc in tr if _local(tc.tag) == "tc"]
                if cells:
                    rows.append(cells)
            if not rows:
                continue

            detected = _detect_columns(rows[0])
            if detected is not None:
                idx_col, src_col, trans_col = detected
                data_rows = rows[1:]
            else:
                cols = len(rows[0])
                if cols >= 3:
                    idx_col, src_col, trans_col = 0, 1, 2
                elif cols == 2:
                    idx_col, src_col, trans_col = 0, None, 1
                else:
                    continue
                data_rows = rows

            if current_page is None:
                current_page = ScriptPage(name="", index=len(pages) + 1)
                pages.append(current_page)

            auto_index = len(current_page.blocks)
            for row_cells in data_rows:
                if all(not cell.strip() for cell in row_cells):
                    continue
                if idx_col >= 0 and idx_col < len(row_cells):
                    block_num = _parse_block_number(row_cells[idx_col])
                    if block_num is None:
                        continue
                else:
                    auto_index += 1
                    block_num = auto_index
                translation = row_cells[trans_col] if trans_col < len(row_cells) else ""
                source_text = row_cells[src_col] if (src_col is not None and src_col < len(row_cells)) else None
                current_page.blocks.append(ScriptBlock(index=block_num, source_text=source_text, translation=translation))

    if not has_tables:
        # Fallback: LabelPlus lines pasted into a .docx, or heading + numbered paragraphs (`[1] ...` / `1. ...`).
        joined = "\n".join(text for text, _ in raw_paragraphs)
        if _LP_PAGE_RE.search(joined) or any(_LP_PAGE_RE.match(t) for t, _ in raw_paragraphs):
            return parse_labelplus(joined.encode("utf-8"))
        pages = []
        current_page = None
        for text, style in raw_paragraphs:
            info = _heading_page_info(text, style)
            if info is not None:
                p_idx, p_name = info
                current_page = ScriptPage(name=p_name, index=p_idx if p_idx is not None else len(pages) + 1)
                pages.append(current_page)
                continue
            m = _NUMBERED_BLOCK_RE.match(text.strip())
            if m and current_page is not None:
                num = int(m.group(1) or m.group(2))
                current_page.blocks.append(ScriptBlock(index=num, translation=m.group(3)))

    if not pages or not any(p.blocks for p in pages):
        # Allow pages with 0 blocks if at least one page heading was explicitly parsed from tables/doc.
        if not pages:
            raise ValueError("No script pages or text blocks found in .docx document")
    return ScriptDocument(pages=pages)


# ---- unified export / parse / apply ---------------------------------------------------------------


def serialize_script(doc: ScriptDocument, fmt: ScriptFormat, include_source: bool = True) -> bytes:
    if fmt == "docx":
        return dump_docx(doc, include_source=include_source)
    if fmt == "labelplus":
        return dump_labelplus(doc)
    if fmt == "json":
        return dump_json(doc, include_source=include_source)
    raise ValueError(f"unsupported script format {fmt!r}")


def parse_script(data: bytes, filename: Optional[str] = None, fmt: Optional[str] = None) -> tuple[ScriptFormat, ScriptDocument]:
    resolved = normalize_format(fmt) if fmt else detect_format(filename, data)
    if resolved == "docx":
        return resolved, parse_docx(data)
    if resolved == "labelplus":
        return resolved, parse_labelplus(data)
    if resolved == "json":
        return resolved, parse_json(data)
    raise ValueError(f"unsupported script format {resolved!r}")


def _page_stem(name: str, strip_export_prefix: bool = False) -> str:
    stem = PurePosixPath(name.replace("\\", "/")).stem.strip().casefold()
    if strip_export_prefix:
        stem = _EXPORT_PREFIX_RE.sub("", stem)
    return stem


def _resolve_candidate_page(
    sp: ScriptPage,
    candidates: list[PageView],
    all_page_ids: set[str],
    chapter_for_page: dict[str, tuple[str, str]],
    matched_page_ids: set[str],
) -> Optional[PageView]:
    by_id = {pv.id: pv for pv in candidates}
    if sp.id:
        if sp.id in by_id:
            return by_id[sp.id]
        if sp.id in all_page_ids:
            return None

    target_name = sp.name.strip()
    if not target_name:
        if sp.index is not None and 1 <= sp.index <= len(candidates):
            return candidates[sp.index - 1]
        return None

    def pick(matches: list[PageView]) -> Optional[PageView]:
        if not matches:
            return None
        if len(matches) == 1:
            return matches[0]
        # Disambiguate duplicate filenames across chapters using chapter id/name, then page index, then sequential order.
        if sp.chapter_id:
            scoped = [pv for pv in matches if chapter_for_page.get(pv.id, ("", ""))[0] == sp.chapter_id]
            if len(scoped) == 1:
                return scoped[0]
            if scoped:
                matches = scoped
        if sp.chapter_name:
            scoped = [pv for pv in matches if chapter_for_page.get(pv.id, ("", ""))[1].casefold() == sp.chapter_name.casefold()]
            if len(scoped) == 1:
                return scoped[0]
            if scoped:
                matches = scoped
        if sp.index is not None and 1 <= sp.index <= len(candidates):
            positional = candidates[sp.index - 1]
            if positional in matches:
                return positional
        unused = [pv for pv in matches if pv.id not in matched_page_ids]
        return unused[0] if unused else matches[0]

    # 1. Exact name match
    exact = [pv for pv in candidates if pv.name.strip() == target_name]
    found = pick(exact)
    if found is not None:
        return found

    # 2. Case-insensitive name match
    ci = [pv for pv in candidates if pv.name.strip().casefold() == target_name.casefold()]
    found = pick(ci)
    if found is not None:
        return found

    # 3. Stem match (e.g. "001.png" <-> "001.jpg")
    sp_stem = _page_stem(target_name)
    if sp_stem:
        stem_matches = [pv for pv in candidates if _page_stem(pv.name) == sp_stem]
        found = pick(stem_matches)
        if found is not None:
            return found

    # 4. Urakatsu exported prefix stem match (e.g. "0001_012.png" <-> "012.jpg")
    sp_unprefixed = _page_stem(target_name, strip_export_prefix=True)
    if sp_unprefixed and sp_unprefixed != sp_stem:
        prefix_matches = [pv for pv in candidates if _page_stem(pv.name, strip_export_prefix=True) == sp_unprefixed]
        found = pick(prefix_matches)
        if found is not None:
            return found

    return None


def apply_script(
    session: Session,
    doc: ScriptDocument,
    fmt: ScriptFormat,
    target_language: Optional[str] = None,
    chapter_id: Optional[str] = None,
    page_ids: Optional[list[str]] = None,
    dry_run: bool = False,
) -> ScriptImportReport:
    """Matches ``doc`` against ``session`` and writes changed translations back in one undoable commit.

    Unmatched entries are reported and never overwrite existing blocks. Existing block geometry,
    typography, lettering styles, visibility, source text, and masks/raster layers are untouched.
    """
    snapshot = session.snapshot()
    all_chapters = chapters_of(snapshot)
    chapter_for_page: dict[str, tuple[str, str]] = {}
    ordered_pages: list[str] = []
    for ch in all_chapters:
        for pid in ch.pages:
            chapter_for_page[pid] = (ch.id, ch.name)
            ordered_pages.append(pid)

    if page_ids:
        known = set(ordered_pages)
        missing = [pid for pid in page_ids if pid not in known]
        if missing:
            raise KeyError(f"page {missing[0]} does not exist")
        wanted_set = set(page_ids)
        candidate_ids = [pid for pid in ordered_pages if pid in wanted_set]
    elif chapter_id:
        chapter = next((ch for ch in all_chapters if ch.id == chapter_id), None)
        if chapter is None:
            raise KeyError(f"chapter {chapter_id} does not exist")
        candidate_ids = list(chapter.pages)
    else:
        candidate_ids = list(ordered_pages)

    candidates = [page_view(snapshot, pid) for pid in candidate_ids]

    total_entries = 0
    matched_blocks = 0
    unchanged_blocks = 0
    changes: list[ScriptBlockChange] = []
    unmatched: list[ScriptUnmatchedEntry] = []
    matched_page_ids: set[str] = set()
    changed_page_ids: set[str] = set()
    seen_layers: set[tuple[str, str]] = set()
    pending_writes: dict[str, str] = {}

    all_page_ids = set(ordered_pages)
    for sp in doc.pages:
        pv = _resolve_candidate_page(sp, candidates, all_page_ids, chapter_for_page, matched_page_ids)
        if pv is None:
            if not sp.blocks:
                total_entries += 1
                unmatched.append(
                    ScriptUnmatchedEntry(
                        page_name=sp.name or f"Page {sp.index or '?'}",
                        page_index=sp.index,
                        reason=f"Page {sp.name!r} not found in target scope",
                    )
                )
            else:
                for blk in sp.blocks:
                    total_entries += 1
                    unmatched.append(
                        ScriptUnmatchedEntry(
                            page_name=sp.name or f"Page {sp.index or '?'}",
                            page_index=sp.index,
                            block_index=blk.index,
                            layer_id=blk.layer_id,
                            translation=blk.translation or "",
                            reason=f"Page {sp.name!r} not found in target scope",
                        )
                    )
            continue

        matched_page_ids.add(pv.id)
        by_layer = {b.layer_id: (idx, b) for idx, b in enumerate(pv.blocks, start=1)}
        by_content = {b.content_id: (idx, b) for idx, b in enumerate(pv.blocks, start=1)}

        for blk in sp.blocks:
            total_entries += 1
            if blk.translation is None:
                unmatched.append(
                    ScriptUnmatchedEntry(
                        page_name=pv.name,
                        page_index=sp.index,
                        block_index=blk.index,
                        layer_id=blk.layer_id,
                        reason="Entry has no translation text",
                    )
                )
                continue

            target_pair: Optional[tuple[int, Any]] = None
            if blk.layer_id:
                target_pair = by_layer.get(blk.layer_id)
                if target_pair is None and blk.content_id:
                    target_pair = by_content.get(blk.content_id)
                if target_pair is None:
                    unmatched.append(
                        ScriptUnmatchedEntry(
                            page_name=pv.name,
                            page_index=sp.index,
                            block_index=blk.index,
                            layer_id=blk.layer_id,
                            translation=blk.translation,
                            reason=f"Block ID {blk.layer_id!r} not found on {pv.name}",
                        )
                    )
                    continue
            elif blk.content_id:
                target_pair = by_content.get(blk.content_id)
                if target_pair is None:
                    unmatched.append(
                        ScriptUnmatchedEntry(
                            page_name=pv.name,
                            page_index=sp.index,
                            block_index=blk.index,
                            layer_id=blk.layer_id,
                            translation=blk.translation,
                            reason=f"Content ID {blk.content_id!r} not found on {pv.name}",
                        )
                    )
                    continue
            else:
                if 1 <= blk.index <= len(pv.blocks):
                    target_pair = (blk.index, pv.blocks[blk.index - 1])
                else:
                    unmatched.append(
                        ScriptUnmatchedEntry(
                            page_name=pv.name,
                            page_index=sp.index,
                            block_index=blk.index,
                            translation=blk.translation,
                            reason=f"Block #{blk.index} not found on {pv.name} (page has {len(pv.blocks)} block{'s' if len(pv.blocks) != 1 else ''})",
                        )
                    )
                    continue

            block_num, target = target_pair
            layer_key = (pv.id, target.layer_id)
            if layer_key in seen_layers:
                unmatched.append(
                    ScriptUnmatchedEntry(
                        page_name=pv.name,
                        page_index=sp.index,
                        block_index=blk.index,
                        layer_id=target.layer_id,
                        translation=blk.translation,
                        reason=f"Duplicate entry for block #{block_num} on {pv.name}",
                    )
                )
                continue
            seen_layers.add(layer_key)

            matched_blocks += 1
            before = _normalize_newlines(target.translation or "")
            after = _normalize_newlines(blk.translation)
            if after == before:
                unchanged_blocks += 1
                continue

            changed_page_ids.add(pv.id)
            changes.append(
                ScriptBlockChange(
                    page_id=pv.id,
                    page_name=pv.name,
                    layer_id=target.layer_id,
                    block_index=block_num,
                    source_text=target.source_text or "",
                    before=before,
                    after=after,
                    changed=True,
                )
            )
            pending_writes[target.content_id] = after

    revision = snapshot.revision
    if not dry_run and pending_writes:
        edit = snapshot.edit()
        for content_id, new_text in pending_writes.items():
            current = snapshot.component(content_id, c.Translation)
            language = (current.language if current and current.language else None) or target_language
            edit.set(content_id, c.Translation(text=c.Authored.user(new_text), language=language, styles=[]))
        session.commit(edit.finish())
        revision = session.snapshot().revision

    return ScriptImportReport(
        format=fmt,
        applied=not dry_run,
        total_entries=total_entries,
        matched_blocks=matched_blocks,
        changed_blocks=len(changes),
        unchanged_blocks=unchanged_blocks,
        unmatched_entries=len(unmatched),
        pages_matched=len(matched_page_ids),
        pages_changed=len(changed_page_ids),
        changes=changes,
        unmatched=unmatched,
        revision=revision,
    )
