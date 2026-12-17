"""Project store: one scene session per project directory under ``URAKATSU_HOME/projects``.

A page entity sized to the image with the
decoded image attached under the ``source`` asset role.

Projects are organized as Project -> Chapters -> Pages. Chapters live in the
project's scene state (the ``Chapters`` project component), so arranging them is
an ordinary undoable commit, and the scene page order is always the chapters'
pages flattened in order. A project that never stored chapters has one implicit
"Chapter 1" holding every page.

A project's format (``project.json``) says whether it holds manga pages or webtoon strips
(webtoon, manhwa, manhua). Webtoon chapters are restitched (``pipeline/stitch.py``): imported
chapters on arrival, others on request.
"""

from __future__ import annotations

import atexit
import io
import json
import logging
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, Optional, Sequence

from PIL import Image

from urakatsu.core import codecs, files
from urakatsu.core.config import home
from urakatsu.core.errors import ProjectBusy
from urakatsu.core.results import LayoutDetections
from urakatsu.pipeline.stitch import Detector, ProjectFormat, common_width, restitch, scaled_height
from urakatsu.scene import At, AssetInput, AssetMetadata, Chapter, Chapters, Edit, Geometry, Page, Region, RemovePolicy, Session, Snapshot
from urakatsu.scene.components import RegionKinds

log = logging.getLogger(__name__)

DEFAULT_CHAPTER_ID = "default"


@dataclass
class ProjectSummary:
    id: str
    name: str
    pages: int
    created_at: float
    updated_at: float
    chapters: int = 1


def chapters_of(snapshot: Snapshot) -> list[Chapter]:
    """The project's chapters reconciled with its pages.

    Stored page ids that no longer exist are dropped; pages no chapter lists (imported
    before chapters existed) are appended to the last chapter.
    """
    stored = snapshot.project_component(Chapters)
    pages = snapshot.pages()
    present = set(pages)
    if stored is None:
        chapters = [Chapter(id=DEFAULT_CHAPTER_ID, name="Chapter 1")]
    else:
        chapters = [
            Chapter(
                id=ch.id,
                name=ch.name,
                remote=ch.remote,
                pages=[p for p in ch.pages if p in present],
                raw_sources=list(ch.raw_sources),
            )
            for ch in stored.chapters
        ]
    listed = {page for chapter in chapters for page in chapter.pages}
    orphans = [page for page in pages if page not in listed]
    if orphans:
        if not chapters:
            chapters.append(Chapter(id=DEFAULT_CHAPTER_ID, name="Chapter 1"))
        chapters[-1].pages.extend(orphans)
    return chapters


def write_chapters(edit: Edit, chapters: list[Chapter]) -> None:
    """Stores ``chapters`` and makes the scene page order their pages, flattened."""
    edit.set_page_order([page for chapter in chapters for page in chapter.pages])
    edit.set_project(Chapters(chapters=chapters))


def _find(chapters: list[Chapter], chapter_id: str) -> Chapter:
    for chapter in chapters:
        if chapter.id == chapter_id:
            return chapter
    raise KeyError(f"chapter {chapter_id} does not exist")


# Every edit marks its project updated; the time reaches project.json at most this often (seconds).
TOUCH_WRITE_INTERVAL = 5.0


class ProjectStore:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else home() / "projects"
        self.root.mkdir(parents=True, exist_ok=True)
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()
        self.lossless_pages = False  # StorageConfig.lossless_pages, set by the workspace
        # Runs the detection model while restitching webtoon chapters; set by the workspace.
        self.detector: Optional[Detector] = None
        # Update times not yet written, and the timers that will write them.
        self._touched: dict[str, float] = {}
        self._touch_timers: dict[str, threading.Timer] = {}
        self._touch_lock = threading.Lock()
        atexit.register(self.flush)

    def _meta_path(self, project_id: str) -> Path:
        return self.root / project_id / "project.json"

    def _read_meta(self, project_id: str) -> dict:
        return json.loads(self._meta_path(project_id).read_text(encoding="utf-8"))

    def _write_meta(self, project_id: str, meta: dict) -> None:
        files.write_text(self._meta_path(project_id), json.dumps(meta))

    def create(self, name: str) -> str:
        project_id = uuid.uuid4().hex[:12]
        (self.root / project_id).mkdir(parents=True)
        now = time.time()
        self._write_meta(project_id, {"name": name or "Untitled", "created_at": now, "updated_at": now})
        return project_id

    def session(self, project_id: str) -> Session:
        with self._lock:
            if project_id not in self._sessions:
                if not self._meta_path(project_id).exists():
                    raise KeyError(f"project {project_id} does not exist")
                self._sessions[project_id] = Session(self.root / project_id / "scene")
            return self._sessions[project_id]

    def name(self, project_id: str) -> str:
        return self._read_meta(project_id)["name"]

    def rename(self, project_id: str, name: str) -> None:
        meta = self._read_meta(project_id)
        meta.update(name=name, updated_at=time.time())
        self._write_meta(project_id, meta)

    def format(self, project_id: str) -> ProjectFormat:
        return ProjectFormat.model_validate(self._read_meta(project_id).get("format") or {})

    def set_format(self, project_id: str, value: ProjectFormat) -> None:
        meta = self._read_meta(project_id)
        meta.update(format=value.model_dump(mode="json"), updated_at=time.time())
        self._write_meta(project_id, meta)

    def touch(self, project_id: str) -> None:
        """Marks the project updated. Every edit (each brush stroke) calls this, so the time is kept
        in memory and written at most every TOUCH_WRITE_INTERVAL: on a USB hard disk one write of
        project.json costs ~45 ms."""
        with self._touch_lock:
            self._touched[project_id] = time.time()
            if project_id in self._touch_timers:
                return
            timer = threading.Timer(TOUCH_WRITE_INTERVAL, self._write_touch, (project_id,))
            timer.daemon = True
            self._touch_timers[project_id] = timer
            timer.start()

    def _write_touch(self, project_id: str) -> None:
        with self._touch_lock:
            self._touch_timers.pop(project_id, None)
            when = self._touched.pop(project_id, None)
        if when is None:
            return
        try:
            meta = self._read_meta(project_id)
            meta["updated_at"] = max(meta.get("updated_at", 0.0), when)
            self._write_meta(project_id, meta)
        except FileNotFoundError:
            pass  # deleted meanwhile

    def flush(self) -> None:
        """Writes pending update times now (at exit)."""
        with self._touch_lock:
            pending = list(self._touch_timers.items())
        for project_id, timer in pending:
            timer.cancel()
            self._write_touch(project_id)

    def _updated_at(self, project_id: str, meta: dict) -> float:
        with self._touch_lock:
            return max(meta["updated_at"], self._touched.get(project_id, 0.0))

    def delete(self, project_id: str) -> None:
        with self._lock:
            self._sessions.pop(project_id, None)
        shutil.rmtree(self.root / project_id, ignore_errors=True)

    def list(self) -> list[ProjectSummary]:
        summaries = []
        for meta_path in self.root.glob("*/project.json"):
            project_id = meta_path.parent.name
            try:
                meta = self._read_meta(project_id)
                snapshot = self.session(project_id).snapshot()
            except Exception:
                continue
            summaries.append(
                ProjectSummary(
                    project_id,
                    meta["name"],
                    len(snapshot.pages()),
                    meta["created_at"],
                    self._updated_at(project_id, meta),
                    len(chapters_of(snapshot)),
                )
            )
        return sorted(summaries, key=lambda s: s.updated_at, reverse=True)

    # -- chapters ------------------------------------------------------------------------------------

    def create_chapter(self, project_id: str, name: str, index: Optional[int] = None) -> str:
        session = self.session(project_id)
        snapshot = session.snapshot()
        chapters = chapters_of(snapshot)
        chapter = Chapter(id=uuid.uuid4().hex[:12], name=name.strip() or f"Chapter {len(chapters) + 1}")
        position = len(chapters) if index is None else max(0, min(index, len(chapters)))
        chapters.insert(position, chapter)
        edit = snapshot.edit()
        write_chapters(edit, chapters)
        session.commit(edit.finish())
        self.touch(project_id)
        return chapter.id

    def rename_chapter(self, project_id: str, chapter_id: str, name: str) -> None:
        session = self.session(project_id)
        snapshot = session.snapshot()
        chapters = chapters_of(snapshot)
        _find(chapters, chapter_id).name = name.strip() or "Untitled chapter"
        edit = snapshot.edit()
        write_chapters(edit, chapters)
        session.commit(edit.finish())
        self.touch(project_id)

    def delete_chapter(self, project_id: str, chapter_id: str) -> None:
        """Removes the chapter and every page in it, in one undoable commit."""
        session = self.session(project_id)
        snapshot = session.snapshot()
        chapters = chapters_of(snapshot)
        doomed = _find(chapters, chapter_id)
        edit = snapshot.edit()
        for page in doomed.pages:
            edit.remove_entity(page, RemovePolicy.CASCADE)
        write_chapters(edit, [chapter for chapter in chapters if chapter.id != chapter_id])
        session.commit(edit.finish())
        self.touch(project_id)

    def arrange(self, project_id: str, layout: list[tuple[str, list[str]]]) -> None:
        """Reorders chapters and moves pages within and between them.

        ``layout`` lists every chapter id with its pages, in the new order. It must
        name exactly the current chapters and pages; names are kept.
        """
        session = self.session(project_id)
        snapshot = session.snapshot()
        chapters = chapters_of(snapshot)
        names = {chapter.id: chapter.name for chapter in chapters}
        remotes = {chapter.id: chapter.remote for chapter in chapters}
        raw_sources = {chapter.id: list(chapter.raw_sources) for chapter in chapters}
        old_pages = {chapter.id: list(chapter.pages) for chapter in chapters}
        if sorted(cid for cid, _ in layout) != sorted(names):
            raise ValueError("arrangement must list every chapter exactly once")
        pages = [page for _, chapter_pages in layout for page in chapter_pages]
        if len(pages) != len(set(pages)) or set(pages) != set(snapshot.pages()):
            raise ValueError("arrangement must list every page exactly once")
        edit = snapshot.edit()
        write_chapters(
            edit,
            [
                Chapter(
                    id=cid,
                    name=names[cid],
                    remote=remotes[cid],
                    pages=list(chapter_pages),
                    # Keep raw sources only when the chapter's page membership/order did not change.
                    raw_sources=raw_sources[cid] if list(chapter_pages) == old_pages[cid] else [],
                )
                for cid, chapter_pages in layout
            ],
        )
        session.commit(edit.finish())
        self.touch(project_id)

    def restitch_chapter(
        self,
        project_id: str,
        chapter_id: str,
        cuts: Optional[Sequence[int]] = None,
        strip_height: Optional[int] = None,
    ) -> None:
        """Joins the chapter's source images and cuts them again where no text or art is cut
        (or at explicit ``cuts``), replacing its pages in one undoable commit.

        Original pre-stitch source blobs are preserved in ``chapter.raw_sources`` so repeated
        restitches and manual cut adjustments never suffer generational lossy re-encoding.
        Page work (text, cleanup) is discarded: it belonged to the old cuts. Text the pages
        already had detected is never cut during automatic restitching."""
        session = self.session(project_id)
        snapshot = session.snapshot()
        chapter = _find(chapters_of(snapshot), chapter_id)
        if not chapter.pages:
            raise ValueError(f"{chapter.name} has no pages to restitch")

        raw_blobs, raw_images = _chapter_raw_images(snapshot, chapter)
        lossless = all(image.format == "PNG" for image in raw_images)
        images = [_upright(image) for image in raw_images]
        width = common_width(image.size for image in images)
        total_height = sum(scaled_height(image.size, width) for image in images)

        mapped_cuts: Optional[list[int]] = None
        if cuts is not None:
            if strip_height and strip_height > 0 and strip_height != total_height:
                scale = total_height / strip_height
                mapped_cuts = [round(cut * scale) for cut in cuts]
            else:
                mapped_cuts = [int(round(cut)) for cut in cuts]

        avoid_strip: list[tuple[float, float]] = []
        if mapped_cuts is None:
            top = 0.0
            for page_id in chapter.pages:
                page = snapshot.page(page_id)
                scale = width / page.width if page.width > 0 else 1.0
                for y0, y1 in _text_bands(snapshot, page_id):
                    avoid_strip.append((top + y0 * scale, top + y1 * scale))
                top += page.height * scale

        slices = restitch(
            images,
            self.format(project_id).stitch,
            detect=self.detector if mapped_cuts is None else None,
            avoid_strip=avoid_strip,
            cuts=mapped_cuts,
        )
        encoded = _encode_slices(slices, lossless, self.lossless_pages)

        snapshot = session.snapshot()
        chapters = chapters_of(snapshot)
        target = _find(chapters, chapter_id)
        if target.pages != chapter.pages:
            raise ProjectBusy(f"{chapter.name} changed while it was restitched; try again")
        edit = snapshot.edit()
        for page in target.pages:
            edit.remove_entity(page, RemovePolicy.CASCADE)
        pad = len(str(len(encoded)))
        target.pages = [
            _add_page(edit, f"{number:0{pad}d}", data, media_type, w, h) for number, (data, media_type, w, h) in enumerate(encoded, start=1)
        ]
        target.raw_sources = raw_blobs
        write_chapters(edit, chapters)
        session.commit(edit.finish())
        self.touch(project_id)

    def remove_page(self, project_id: str, page_id: str) -> None:
        self.remove_pages(project_id, [page_id])

    def remove_pages(self, project_id: str, page_ids: list[str]) -> None:
        """Removes pages in one undoable commit. Every id is checked first, so an unknown one
        removes nothing."""
        session = self.session(project_id)
        snapshot = session.snapshot()
        doomed = list(dict.fromkeys(page_ids))
        for page_id in doomed:
            snapshot.page(page_id)
        chapters = chapters_of(snapshot)
        gone = set(doomed)
        for chapter in chapters:
            if any(page in gone for page in chapter.pages):
                chapter.raw_sources = []
            chapter.pages[:] = [page for page in chapter.pages if page not in gone]
        edit = snapshot.edit()
        for page_id in doomed:
            edit.remove_entity(page_id, RemovePolicy.CASCADE)
        write_chapters(edit, chapters)
        session.commit(edit.finish())
        self.touch(project_id)

    def swap_page_source(self, project_id: str, page_id: str, data: bytes) -> str:
        """Replaces a page's source image in one undoable commit and returns the page's id (it is
        the same page). Page work (text, translations, masks, cleanup and paint layers) is kept;
        an image of another size scales it to fit, so a better scan of the page keeps its place."""
        return self.swap_page_sources(project_id, [(page_id, data)])[0]

    def swap_page_sources(self, project_id: str, sources: list[tuple[str, bytes]]) -> list[str]:
        """:meth:`swap_page_source` for several pages (page id, image bytes) in one undoable commit.
        Every image is read before anything changes, so one bad file leaves every page alone."""
        if len({page_id for page_id, _ in sources}) != len(sources):
            raise ValueError("each page can take only one new source image")
        images = [(page_id, *_normalize(data, self.lossless_pages)) for page_id, data in sources]
        session = self.session(project_id)
        snapshot = session.snapshot()
        swapped = {page_id for page_id, _ in sources}
        chapters = chapters_of(snapshot)
        clear_raw = False
        for chapter in chapters:
            if chapter.raw_sources and any(pid in swapped for pid in chapter.pages):
                chapter.raw_sources = []
                clear_raw = True
        edit = snapshot.edit()
        for page_id, data, media_type, width, height in images:
            page = snapshot.page(page_id)
            old = (round(page.width), round(page.height))
            edit.set_asset(page_id, "source", AssetInput(data=data, media_type=media_type, metadata=AssetMetadata(width=width, height=height)))
            if (width, height) != old:
                from urakatsu.pipeline.glyphs import GLYPH_MASK, resample_glyph_asset

                edit.scale_page(page_id, float(width), float(height))
                for entity in snapshot.subtree(page_id):
                    for role, asset in snapshot.state.entity(entity).assets.items():
                        if (entity, role) == (page_id, "source"):
                            continue
                        if role == GLYPH_MASK:
                            edit.resample_asset(entity, role, resample_glyph_asset(snapshot.blobs.read(asset.blob), asset.metadata, old, (width, height)))
                        elif (asset.metadata.width, asset.metadata.height) == old:
                            edit.resample_asset(entity, role, _resampled(snapshot.blobs.read(asset.blob), asset.metadata, (width, height)))
        if clear_raw:
            write_chapters(edit, chapters)
        session.commit(edit.finish())
        self.touch(project_id)
        return [page_id for page_id, _ in sources]

    # -- pages ---------------------------------------------------------------------------------------

    def import_page(
        self,
        project_id: str,
        label: str,
        data: bytes,
        index: Optional[int] = None,
        chapter_id: Optional[str] = None,
    ) -> str:
        """Adds a page to ``chapter_id`` (default: the last chapter) at ``index`` within it (default: its end)."""
        data, media_type, width, height = _normalize(data, self.lossless_pages)
        session = self.session(project_id)
        snapshot = session.snapshot()
        chapters = chapters_of(snapshot)
        if not chapters:
            chapters.append(Chapter(id=uuid.uuid4().hex[:12], name="Chapter 1"))
        target = _find(chapters, chapter_id) if chapter_id else chapters[-1]
        edit = snapshot.edit()
        page = _add_page(edit, label, data, media_type, width, height)
        position = len(target.pages) if index is None else max(0, min(index, len(target.pages)))
        target.pages.insert(position, page)
        write_chapters(edit, chapters)
        session.commit(edit.finish())
        self.touch(project_id)
        return page

    def import_chapter(
        self,
        project_id: str,
        name: str,
        pages: list[tuple[str, bytes]],
        place: Optional[Callable[[list[Chapter]], int]] = None,
        remote: Optional[str] = None,
    ) -> str:
        """Adds a chapter of ``pages`` (label, image bytes) in one undoable commit.

        ``place`` picks the chapter position from the current chapters (default: the end).
        A project that never stored chapters loses its empty implicit "Chapter 1".
        In a webtoon project the pages are restitched first.
        """
        webtoon = self.format(project_id).kind == "webtoon"
        decoded = self._prepare(project_id, pages, webtoon)
        session = self.session(project_id)
        raw_blobs = [session.blobs.write(data) for _, data in pages] if webtoon and pages else []
        snapshot = session.snapshot()
        chapters = chapters_of(snapshot) if snapshot.project_component(Chapters) is not None or snapshot.pages() else []
        chapter = Chapter(
            id=uuid.uuid4().hex[:12],
            name=name.strip() or f"Chapter {len(chapters) + 1}",
            remote=remote,
            raw_sources=raw_blobs,
        )
        edit = snapshot.edit()
        chapter.pages = [_add_page(edit, label, data, media_type, width, height) for label, data, media_type, width, height in decoded]
        position = len(chapters) if place is None else max(0, min(place(chapters), len(chapters)))
        chapters.insert(position, chapter)
        write_chapters(edit, chapters)
        session.commit(edit.finish())
        self.touch(project_id)
        return chapter.id

    def import_chapters(
        self,
        project_id: str,
        chapters: list[tuple[str, list[tuple[str, bytes]]]],
        loose: list[tuple[str, bytes]] = (),  # type: ignore[assignment]
        chapter_id: Optional[str] = None,
    ) -> list[str]:
        """Adds new ``chapters`` (name, pages) and ``loose`` pages in one undoable commit and returns
        the new pages' ids in project order: an archive, folder, or batch upload (``imports.gather``).

        The pages go to ``chapter_id`` (default: the last chapter), the *target*: loose pages join
        its end and the chapters follow it in the order given. An empty target is filled rather than
        left behind: by the loose pages, else by the first chapter, which also gives it its name
        unless the user named it (any name other than the default ``Chapter N``). In a webtoon
        project each new chapter and any loose upload batch is restitched atomically; if the target
        chapter already has unworked pages, existing and incoming raw sources are stitched together
        seamlessly, while already-worked chapters keep their earlier pages untouched and append the
        restitched incoming batch.
        """
        webtoon = self.format(project_id).kind == "webtoon"
        session = self.session(project_id)
        prepared = [
            (name, self._prepare(project_id, pages, webtoon), [session.blobs.write(data) for _, data in pages] if webtoon else [])
            for name, pages in chapters
            if pages
        ]
        loose_list = list(loose)
        if not prepared and not loose_list:
            raise ValueError("found no images to import")

        snapshot = session.snapshot()
        current = chapters_of(snapshot)
        target = _find(current, chapter_id) if chapter_id else current[-1]

        added: list[tuple[str, bytes, str, int, int]] = []
        loose_raw_blobs: list[str] = []
        replace_target = False
        target_pages_before = list(target.pages)

        if loose_list:
            if webtoon:
                if not target.pages:
                    added = self._prepare(project_id, loose_list, restitched=True)
                    loose_raw_blobs = [session.blobs.write(data) for _, data in loose_list]
                elif not _chapter_has_work(snapshot, target):
                    existing_blobs, existing_images = _chapter_raw_images(snapshot, target)
                    incoming_images = [_open_import_image(label, data) for label, data in loose_list]
                    all_raw = existing_images + incoming_images
                    lossless = all(image.format == "PNG" for image in all_raw)
                    slices = restitch([_upright(image) for image in all_raw], self.format(project_id).stitch, detect=_lenient(self.detector))
                    pad = len(str(len(slices)))
                    added = [
                        (f"{number:0{pad}d}", data, media_type, w, h)
                        for number, (data, media_type, w, h) in enumerate(_encode_slices(slices, lossless, self.lossless_pages), start=1)
                    ]
                    loose_raw_blobs = existing_blobs + [session.blobs.write(data) for _, data in loose_list]
                    replace_target = True
                else:
                    existing_blobs, _ = _chapter_raw_images(snapshot, target)
                    added = self._prepare(project_id, loose_list, restitched=True)
                    loose_raw_blobs = existing_blobs + [session.blobs.write(data) for _, data in loose_list]
            else:
                added = self._prepare(project_id, loose_list, restitched=False)

        # Re-read snapshot after potentially slow stitching so concurrent edits are detected.
        snapshot = session.snapshot()
        current = chapters_of(snapshot)
        target = _find(current, chapter_id) if chapter_id else current[-1]
        if replace_target and target.pages != target_pages_before:
            raise ProjectBusy(f"{target.name} changed while pages were being stitched; try again")

        edit = snapshot.edit()
        if added:
            if replace_target:
                for page in target.pages:
                    edit.remove_entity(page, RemovePolicy.CASCADE)
                target.pages = [_add_page(edit, *page) for page in added]
            else:
                target.pages.extend(_add_page(edit, *page) for page in added)
            if webtoon:
                target.raw_sources = loose_raw_blobs
        elif prepared and not target.pages:
            name, pages, raw_blobs = prepared.pop(0)
            target.pages = [_add_page(edit, *page) for page in pages]
            target.raw_sources = raw_blobs
            if re.fullmatch(r"Chapter \d+", target.name):
                target.name = name.strip() or target.name
        position = current.index(target) + 1
        for offset, (name, pages, raw_blobs) in enumerate(prepared):
            fresh = Chapter(id=uuid.uuid4().hex[:12], name=name.strip() or f"Chapter {len(current) + 1}", raw_sources=raw_blobs)
            fresh.pages = [_add_page(edit, *page) for page in pages]
            current.insert(position + offset, fresh)
        write_chapters(edit, current)
        session.commit(edit.finish())
        self.touch(project_id)
        known = set(snapshot.pages())
        return [page for chapter in current for page in chapter.pages if page not in known]

    def _prepare(self, project_id: str, pages: list[tuple[str, bytes]], restitched: bool) -> list[tuple[str, bytes, str, int, int]]:
        """Pages as stored, ``(label, data, media type, width, height)``: restitched first when
        asked (webtoon chapters), then each normalized (:func:`_normalize`)."""
        if restitched and pages:
            images = [_open_import_image(label, data) for label, data in pages]
            lossless = all(image.format == "PNG" for image in images)
            slices = restitch([_upright(image) for image in images], self.format(project_id).stitch, detect=_lenient(self.detector))
            width = len(str(len(slices)))
            return [
                (f"{number:0{width}d}", data, media_type, w, h)
                for number, (data, media_type, w, h) in enumerate(_encode_slices(slices, lossless, self.lossless_pages), start=1)
            ]

        def normalize(page: tuple[str, bytes]) -> tuple[str, bytes, str, int, int]:
            label, data = page
            try:
                return (label, *_normalize(data, self.lossless_pages))
            except (OSError, SyntaxError, ValueError) as error:  # Pillow's words for a file it cannot read
                raise ValueError(f"{label} is not an image Urakatsu can read") from error

        # Pages that need converting do so in parallel: Pillow releases the GIL while encoding.
        with ThreadPoolExecutor(min(8, max(1, len(pages)))) as pool:
            return list(pool.map(normalize, pages))


# Formats stored as they arrive: every browser shows them and Pillow reads them.
KEPT_FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
EXIF_ORIENTATION = 0x0112
# Lossless WebP at low effort: on real manga pages 15% smaller than PNG in ~0.2 s a page; the
# highest effort saves 1% more and takes ~17 s. WebP cannot hold a side over 16383 pixels.
LOSSLESS_WEBP = {"format": "WEBP", "lossless": True, "method": 3, "quality": 0}
WEBP_MAX_SIDE = 16383


def _normalize(data: bytes, lossless: bool = False) -> tuple[bytes, str, int, int]:
    """A page image as stored: its own bytes when they can be kept, else PNG; with its media type and size.

    Bytes are kept for JPEG, PNG and WebP in RGB, RGBA or grayscale without an EXIF rotation
    (browsers apply the rotation, the stages would not). Anything else is converted to PNG.
    With ``lossless``, a page that would be stored as PNG becomes lossless WebP when that is
    smaller (the same pixels); JPEG and WebP pages are left alone.
    """
    image = codecs.open_page(data)  # reads the header only; JPEG XL needs its plugin registered
    media_type = KEPT_FORMATS.get(image.format or "")
    if media_type and image.mode in ("RGB", "RGBA", "L") and image.getexif().get(EXIF_ORIENTATION, 1) == 1:
        if not (lossless and media_type == "image/png"):
            return data, media_type, image.width, image.height
        stored = (data, media_type)
        image.load()
    else:
        image.load()
        if image.mode not in ("RGB", "RGBA", "L"):
            image = image.convert("RGB")
        stored = (_encode(image, format="PNG"), "image/png")
    if lossless and max(image.width, image.height) <= WEBP_MAX_SIDE:
        webp = _encode(image, **LOSSLESS_WEBP)
        if len(webp) < len(stored[0]):
            stored = (webp, "image/webp")
    return stored[0], stored[1], image.width, image.height


# Restitched pages from lossy sources: one more lossy encode at this quality is invisible.
SLICE_WEBP = {"format": "WEBP", "quality": 95, "method": 4}


def _lenient(detect: Optional[Detector]) -> Optional[Detector]:
    """``detect`` for chapters restitched on import: when the detection model cannot run, the
    chapter still arrives, cut by pixel comparison alone (Restitch can try again later)."""
    if detect is None:
        return None

    def run(tiles: list[Image.Image]):
        try:
            return detect(tiles)
        except Exception as error:  # noqa: BLE001 - a download must not fail on detection
            log.warning("restitching an imported chapter without text detection: %s", error)
            return [LayoutDetections(tile.width, tile.height) for tile in tiles]

    return run


def _upright(image: Image.Image) -> Image.Image:
    """``image`` decoded with its EXIF rotation applied, as the pages store it."""
    from PIL import ImageOps

    return ImageOps.exif_transpose(image) or image


def _open_import_image(label: str, data: bytes) -> Image.Image:
    try:
        image = codecs.open_page(data)
        image.load()
        return image
    except (OSError, SyntaxError, ValueError) as error:
        raise ValueError(f"{label} is not an image Urakatsu can read") from error


def _chapter_has_work(snapshot: Snapshot, chapter: Chapter) -> bool:
    """Whether any page in ``chapter`` already has detected/authored descendants (blocks, regions, layers)."""
    return any(snapshot.descendants(page_id) for page_id in chapter.pages)


def _chapter_raw_images(snapshot: Snapshot, chapter: Chapter) -> tuple[list[str], list[Image.Image]]:
    """The chapter's untouched pre-stitch source blobs and decoded PIL images.

    Reads ``chapter.raw_sources`` when available and intact; otherwise falls back to the chapter's
    current page source blobs (capturing them as the raw baseline for future restitches).
    """
    if chapter.raw_sources:
        try:
            images = []
            for blob in chapter.raw_sources:
                image = codecs.open_page(snapshot.blobs.read(blob))
                image.load()
                images.append(image)
            return list(chapter.raw_sources), images
        except OSError:
            pass  # fall back to current page sources if a legacy blob is missing
    blobs: list[str] = []
    images = []
    for page in chapter.pages:
        asset = snapshot.asset(page, "source")
        if asset is None:
            raise ValueError(f"page {page} has no source image")
        blobs.append(asset.blob)
        image = codecs.open_page(snapshot.blobs.read(asset.blob))
        image.load()
        images.append(image)
    return blobs, images


def _source_image(snapshot: Snapshot, page: str) -> Image.Image:
    asset = snapshot.asset(page, "source")
    if asset is None:
        raise ValueError(f"page {page} has no source image")
    image = Image.open(io.BytesIO(snapshot.blobs.read(asset.blob)))
    image.load()
    return image


def _text_bands(snapshot: Snapshot, page: str) -> list[tuple[float, float]]:
    """Rows of ``page`` covered by text or bubbles it already has (detected or drawn)."""
    bands = []
    for entity in snapshot.descendants(page):
        region = snapshot.component(entity, Region)
        geometry = snapshot.component(entity, Geometry)
        if region is None or geometry is None or not geometry.points or region.kind not in (RegionKinds.TEXT, RegionKinds.BUBBLE):
            continue
        ys = [point.y for point in geometry.points]
        bands.append((min(ys), max(ys)))
    return bands


def _encode_slices(slices: list[Image.Image], lossless: bool, lossless_pages: bool = False) -> list[tuple[bytes, str, int, int]]:
    """Restitched pages as stored: PNG (through :func:`_normalize`, so ``lossless_pages`` applies)
    when every source was lossless, else WebP at SLICE_WEBP; encoded in parallel."""

    def encode(image: Image.Image) -> tuple[bytes, str, int, int]:
        if lossless or max(image.size) > WEBP_MAX_SIDE:
            return _normalize(_encode(image, format="PNG", compress_level=3), lossless_pages)
        return _encode(image, **SLICE_WEBP), "image/webp", image.width, image.height

    with ThreadPoolExecutor(min(8, max(1, len(slices)))) as pool:
        return list(pool.map(encode, slices))


def _resampled(data: bytes, metadata: AssetMetadata, size: tuple[int, int]) -> AssetInput:
    """A page-sized asset (a mask or a layer) at ``size``: masks keep hard edges, layers are filtered."""
    image = Image.open(io.BytesIO(data))
    if image.mode in ("1", "L", "P"):
        image = image.resize(size, Image.Resampling.NEAREST)
    else:  # premultiplied, so transparent pixels do not bleed their color into the edges
        image = image.convert("RGBa").resize(size, Image.Resampling.LANCZOS).convert("RGBA")
    resized = metadata.model_copy(update={"width": size[0], "height": size[1]})
    return AssetInput(data=_encode(image, format="PNG"), media_type="image/png", metadata=resized)


def _encode(image: Image.Image, **options) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, **options)
    return buffer.getvalue()


def _add_page(edit: Edit, label: str, data: bytes, media_type: str, width: int, height: int) -> str:
    page = edit.add_page(Page(label=label, width=float(width), height=float(height)), At.END)
    edit.set_asset(page, "source", AssetInput(data=data, media_type=media_type, metadata=AssetMetadata(width=width, height=height)))
    return page
