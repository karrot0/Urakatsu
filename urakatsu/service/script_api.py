"""HTTP routes for proofreader script export and import/write-back (``urakatsu.pipeline.scripts``)."""

from __future__ import annotations

from typing import Optional
from urllib.parse import quote

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response

from .http_api import http_error
from .workspace import Workspace


def _attachment(data: bytes, filename: str, media: str) -> Response:
    ascii_name = filename.encode("ascii", "replace").decode().replace("?", "_").replace('"', "_")
    disposition = f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(filename)}"
    return Response(content=data, media_type=media, headers={"content-disposition": disposition})


def script_router(ws: Workspace) -> APIRouter:
    router = APIRouter()

    def guard(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except HTTPException:
            raise
        except Exception as error:
            raise http_error(error)

    @router.get("/projects/{project_id}/script/export")
    def export_script(
        project_id: str,
        format: str = Query("docx"),
        chapter: list[str] = Query(default=[]),
        page: list[str] = Query(default=[]),
        include_source: bool = Query(True),
    ):
        """Exports a proofreader script (``docx``, ``labelplus``/``txt``, or ``json``) for selected
        chapters (``?chapter=...``), selected pages (``?page=...``), or the entire project."""
        data, filename, media = guard(
            ws.export_script,
            project_id,
            format,
            chapter or None,
            page or None,
            include_source,
        )
        return _attachment(data, filename, media)

    @router.post("/projects/{project_id}/script/import")
    async def import_script(
        project_id: str,
        file: UploadFile = File(...),
        format: Optional[str] = Form(None),
        chapter_id: Optional[str] = Form(None),
        page_ids: list[str] = Form(default=[]),
        dry_run: bool = Form(False),
    ):
        """Previews (``dry_run=true``) or applies (``dry_run=false``) a proofreader script
        (``.docx``, LabelPlus ``.txt``, or ``.json``) back onto the project's matching text blocks."""
        data = await file.read()
        clean_chapter = chapter_id if chapter_id else None
        clean_pages = [pid for pid in page_ids if pid]
        clean_format = format if format else None
        return guard(
            ws.import_script,
            project_id,
            data,
            file.filename,
            clean_format,
            clean_chapter,
            clean_pages or None,
            dry_run,
        )

    return router


__all__ = ["script_router"]
