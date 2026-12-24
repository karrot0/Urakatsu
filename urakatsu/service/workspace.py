"""The workspace: one process-wide owner of configuration, runtimes, projects, renders, and jobs.

Both transports (gRPC and JSON HTTP) call into this object; it keeps no
transport-specific state so both can run in one service.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import math
import threading
import time
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, AsyncIterator, Callable, Optional

from PIL import Image
from pydantic import BaseModel

from urakatsu import __version__
from urakatsu.core import codecs, files
from urakatsu.core.config import PipelineConfig, home, load_config, save_config
from urakatsu.core.errors import ProcessingError, ProjectBusy
from urakatsu.core.progress import Progress, ProgressKind
from urakatsu.core.registry import registry
from urakatsu.core.stage import Operation, Stage
from urakatsu.core.stop import StopToken
from urakatsu.core.styles import STYLES
from urakatsu.pipeline import (
    EntitiesScope,
    PagesScope,
    Pipeline,
    PipelineError,
    ProjectScope,
    ProjectStore,
    ProjectSummary,
    RegionScope,
    Request,
)
from urakatsu.core.results import LayoutDetections
from urakatsu.pipeline import imports, scripts
from urakatsu.pipeline.projects import chapters_of
from urakatsu.pipeline.scope import Bounds
from urakatsu.pipeline.stitch import ProjectFormat, stitch
from urakatsu.pipeline.stages import InpaintingMask
from urakatsu.remote import OFFLOADED, workers
from urakatsu.runtimes.manager import RuntimeManager, RuntimeReport
from urakatsu.scene import components as c
from urakatsu.scene import At, Chapter, RemovePolicy, Session
from urakatsu.scene.scene import Snapshot
from urakatsu.sources import SourceSystems
from urakatsu.sources.komga import KomgaConnection, KomgaLinks
from urakatsu.sources.links import SourceLinks

from . import placed
from .automations import Automations
from .views import PageView, page_view, parse_rgba

log = logging.getLogger(__name__)

RENDER_CACHE = 16
# Frames are much bigger than their PNGs: keep the last few, for lifting blocks off a page just rendered.
FRAME_CACHE = 2


class ChapterView(BaseModel):
    id: str
    name: str
    page_ids: list[str]


class ProjectView(BaseModel):
    id: str
    name: str
    created_at: float
    updated_at: float
    revision: int
    pages: list[PageView]
    can_undo: bool
    can_redo: bool
    chapters: list[ChapterView] = []
    format: ProjectFormat = ProjectFormat()


class JobInfo(BaseModel):
    id: str
    project_id: str
    status: str
    completed: int
    total: int
    started_at: float
    error: Optional[str] = None


@dataclass
class Job:
    id: str
    project_id: str
    stop: StopToken
    started_at: float = field(default_factory=time.time)
    status: str = "running"
    completed: int = 0
    total: int = 0
    error: Optional[str] = None
    events: list[Progress] = field(default_factory=list)
    queues: list[asyncio.Queue] = field(default_factory=list)
    task: Optional[asyncio.Task] = None

    def publish(self, progress: Progress) -> None:
        if progress.kind is not ProgressKind.STEP:  # previews are live only, never replayed
            self.events.append(progress)
        if progress.total:
            self.total = progress.total
        if progress.completed:
            self.completed = progress.completed
        for queue in list(self.queues):
            queue.put_nowait(progress)

    def finish(self) -> None:
        for queue in list(self.queues):
            queue.put_nowait(None)


class Workspace:
    def __init__(self, device: str | None = None):
        self.config: PipelineConfig = load_config()
        if device:
            self.config.device = device
        self.runtimes = RuntimeManager(self.config.device)
        self.store = ProjectStore()
        self.store.lossless_pages = self.config.storage.lossless_pages
        self.pipeline = Pipeline(self.config, self.runtimes)
        self.systems = SourceSystems()
        self.links = SourceLinks(self.store, self.systems)
        self.komga = KomgaConnection()
        self.komga_links = KomgaLinks(self.store, self.links, self.komga, self.chapter_pages, lambda: self.config.translation.target_language)
        self.automations = Automations(self)
        self.jobs: dict[str, Job] = {}
        self._renders: OrderedDict[tuple[str, str, int], bytes] = OrderedDict()
        # The same renders' text layout per block (font size, line starts), for the on-canvas text editor.
        self._text_layouts: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
        self._frames: OrderedDict[tuple[str, str, int], Any] = OrderedDict()
        # The same renders split for the editor (``render_parts``): the art under the text, as drawn while
        # rendering (kept with the frames), and the encoded pair once asked for.
        self._bases: dict[tuple[str, str, int], Image.Image] = {}
        self._parts: OrderedDict[tuple[str, str, int], tuple[bytes, bytes]] = OrderedDict()
        self._thumbnails: dict[str, bytes] = {}
        self._render_lock = threading.Lock()
        # Assets are served from worker threads; the renderer draws one page at a time.
        self._draw_lock = threading.Lock()
        self._renderer = None
        # The service's event loop (``bind``): restitching runs detection from worker threads.
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._restitching: set[str] = set()
        registry.sync(self.config.providers)  # discovers providers, then adds the settings' presets

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        """Lets worker threads (source downloads) run models on ``loop``, the service's."""
        self._loop = loop
        self.store.detector = self._detect_tiles

    def _detect_tiles(self, tiles: list[Image.Image]) -> list[LayoutDetections]:
        """Detection for webtoon restitching, from a worker thread (never the loop's own)."""
        loop = self._loop
        if loop is None or loop.is_closed():
            raise ProcessingError("the detection model cannot run outside the service")
        return asyncio.run_coroutine_threadsafe(self.pipeline.detect_layout(tiles), loop).result()

    # -- capabilities / configuration ------------------------------------------------------------

    def report(self) -> RuntimeReport:
        return self.runtimes.describe()

    def providers(self) -> list:
        registry.sync(self.config.providers)
        return registry.info()

    def loaded(self) -> dict[Stage, str]:
        return self.pipeline.loaded()

    def languages(self) -> list[tuple[str, str]]:
        try:
            from urakatsu.providers.translation import languages

            return [tuple(item) for item in languages()]  # type: ignore[misc]
        except Exception:
            return []

    def translation_models(self) -> list[dict[str, Any]]:
        try:
            from urakatsu.providers.translation import models
        except Exception:
            return []
        result = []
        for model in models(self.config):
            result.append(model.model_dump(mode="json") if hasattr(model, "model_dump") else dict(vars(model)))
        return result

    def memory(self) -> dict[str, Any]:
        """GPU and system memory with Urakatsu's share of each; the UI polls this."""
        from urakatsu.runtimes.memory import report

        loaded = [
            {"stage": stage.value, "provider": provider.id, "name": getattr(provider, "name", provider.id)}
            for stage, provider in self.pipeline.loaded_providers().items()
        ]
        return {**report(self.runtimes.device).model_dump(mode="json"), "loaded": loaded, "busy": self.pipeline.busy}

    async def unload_models(self, stage: Optional[str] = None) -> list[str]:
        """Unloads one stage's model (``stage``), or every model, outside a run; returns the stages unloaded."""
        return [s.value for s in await self.pipeline.unload(Stage.parse(stage) if stage else None)]

    def capabilities(self) -> dict[str, Any]:
        report = self.report()
        return {
            "version": __version__,
            "device": report.device.model_dump(mode="json"),
            "devices": [d.model_dump(mode="json") for d in report.hardware.candidates()],
            "platform": report.hardware.platform,
            "runtimes": report.runtimes,
            "providers": [p.model_dump(mode="json") for p in self.providers()],
            "stages": [s.value for s in Stage.all()],
            "store_root": report.store_root,
            "store_bytes": report.store_bytes,
            "loaded": {stage.value: provider for stage, provider in self.loaded().items()},
            "languages": [{"tag": tag, "name": name} for tag, name in self.languages()],
        }

    def get_config(self) -> PipelineConfig:
        return self.config

    def set_config(self, config: PipelineConfig) -> PipelineConfig:
        registry.sync(config.providers)  # OpenAI-compatible presets are providers of their own
        for stage in Stage.all():
            cls = registry.get(stage, config.provider_for(stage))
            runtime = config.runtime_for(cls.id)
            if runtime is not None and runtime not in cls.runtimes_declared():
                raise ValueError(f"{cls.id} cannot run on {runtime!r}; supported: {list(cls.runtimes_declared())}")
        declared = {runtime for cls in registry.list() for runtime in cls.runtimes_declared()}
        for provider_id, runtime in config.runtimes.items():
            # A device runtime, a worker or Urakatsu Cloud, or an API a provider declares (gemini).
            if runtime not in RuntimeManager.RUNTIMES and runtime not in OFFLOADED and runtime not in declared:
                raise ValueError(f"unknown runtime {runtime!r} for {provider_id}")
        if not self.automations.busy:  # a running batch applies the saved settings when it ends
            self.pipeline.configure(config)
        if config.typesetting != self.config.typesetting:
            self._renderer = None
            with self._render_lock:
                self._renders.clear()
                self._text_layouts.clear()
                self._frames.clear()
                self._bases.clear()
                self._parts.clear()
        self.config = config
        self.store.lossless_pages = config.storage.lossless_pages
        save_config(config)
        workers.sync(config)  # workers that answer start loading models newly assigned to them
        return config

    # -- projects ------------------------------------------------------------------------------------

    def list_projects(self) -> list[ProjectSummary]:
        return self.store.list()

    def session(self, project_id: str) -> Session:
        return self.store.session(project_id)

    def project_view(self, project_id: str) -> ProjectView:
        session = self.session(project_id)
        snapshot = session.snapshot()
        meta = self.store._read_meta(project_id)
        return ProjectView(
            id=project_id,
            name=meta["name"],
            created_at=meta["created_at"],
            updated_at=self.store._updated_at(project_id, meta),
            revision=snapshot.revision,
            pages=[page_view(snapshot, page) for page in snapshot.pages()],
            can_undo=session.can_undo,
            can_redo=session.can_redo,
            chapters=[ChapterView(id=ch.id, name=ch.name, page_ids=ch.pages) for ch in chapters_of(snapshot)],
            format=ProjectFormat.model_validate(meta.get("format") or {}),
        )

    def create_project(self, name: str) -> ProjectView:
        return self.project_view(self.store.create(name))

    def rename_project(self, project_id: str, name: str) -> ProjectView:
        self.store.rename(project_id, name)
        return self.project_view(project_id)

    def set_project_format(self, project_id: str, value: ProjectFormat) -> ProjectView:
        """Manga or webtoon, and how webtoon chapters are cut. Applies to chapters imported from
        now on; existing chapters change only when restitched."""
        self.store.set_format(project_id, value)
        return self.project_view(project_id)

    def delete_project(self, project_id: str) -> None:
        for job in self.jobs.values():
            if job.project_id == project_id and job.status == "running":
                job.stop.stop()
        self.links.cancel_all(project_id)
        self.automations.forget(project_id)
        self.store.delete(project_id)
        with self._render_lock:
            for key in [k for k in self._renders if k[0] == project_id]:
                del self._renders[key]
            for key in [k for k in self._text_layouts if k[0] == project_id]:
                del self._text_layouts[key]
            for cache in (self._frames, self._bases, self._parts):
                for key in [k for k in cache if k[0] == project_id]:
                    del cache[key]

    def undo(self, project_id: str) -> ProjectView:
        self.session(project_id).undo()
        return self.project_view(project_id)

    def redo(self, project_id: str) -> ProjectView:
        self.session(project_id).redo()
        return self.project_view(project_id)

    # -- chapters ------------------------------------------------------------------------------------

    def _idle(self, project_id: str) -> None:
        for job in self.jobs.values():
            if job.project_id == project_id and job.status == "running":
                raise ProjectBusy("stop the running job before restructuring the project")

    async def restitch_chapter(
        self,
        project_id: str,
        chapter_id: str,
        cuts: Optional[list[int]] = None,
        strip_height: Optional[int] = None,
    ) -> ProjectView:
        """Cuts a chapter's strip again (``ProjectStore.restitch_chapter``). When ``cuts`` is
        omitted, SmartStitch finds quiet rows and waits for the detection model if busy; when
        ``cuts`` is supplied, slices at those exact interior Y coordinates."""
        self._idle(project_id)
        if self.automations.busy:
            raise ProjectBusy("an automation is running; stop it before restitching")
        if project_id in self._restitching:
            raise ProjectBusy("this project is already being restitched")
        if self._loop is None:
            self.bind(asyncio.get_running_loop())
        self._restitching.add(project_id)
        try:
            await asyncio.to_thread(self.store.restitch_chapter, project_id, chapter_id, cuts, strip_height)
        finally:
            self._restitching.discard(project_id)
        return self.project_view(project_id)

    def create_chapter(self, project_id: str, name: str, index: int | None = None) -> ProjectView:
        self.store.create_chapter(project_id, name, index)
        return self.project_view(project_id)

    def rename_chapter(self, project_id: str, chapter_id: str, name: str) -> ProjectView:
        self.store.rename_chapter(project_id, chapter_id, name)
        return self.project_view(project_id)

    def export_chapter(self, project_id: str, chapter_id: str, format: str, image: str = "png", quality: int = codecs.DEFAULT_QUALITY) -> tuple[bytes, str]:
        """A chapter's pages as rendered (translation typeset), in chapter order, packed as a
        comic book archive (``cbz``), a plain ``zip``, or stitched into one long ``strip`` PNG
        (webtoon readers); returns the file and its name.

        CBZ export: the :meth:`chapter_pages` entries, stored uncompressed
        since images are already compressed. ``image`` is the page format (``png``, ``jpeg``,
        ``webp``, ``avif`` or ``jxl``; see ``urakatsu.core.codecs``) at ``quality``.
        """
        if format not in ("cbz", "zip", "strip", "psd"):
            raise ValueError("format must be cbz, zip, strip or psd")
        _check_image(image)
        if format == "psd":
            chapter, pages = self.chapter_pages(project_id, chapter_id, psd=True)
            name = files.safe_stem(f"{self.store.name(project_id)} - {chapter.name}") or "chapter"
            return _zip(pages, deflate=True), f"{name} (PSD).zip"
        chapter, pages = self.chapter_pages(project_id, chapter_id, image=image, quality=quality)
        if format == "strip":
            strip = stitch([codecs.open_page(data) for _, data in pages])
            name = files.safe_stem(f"{self.store.name(project_id)} - {chapter.name}") or "chapter"
            return codecs.encode_page(strip, image, quality), f"{name}.{codecs.EXPORT_FORMATS[image][1]}"
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
            for name, data in pages:
                archive.writestr(name, data)
        name = files.safe_stem(f"{self.store.name(project_id)} - {chapter.name}") or "chapter"
        return buffer.getvalue(), f"{name}.{format}"

    def export_chapters(self, project_id: str, chapter_ids: list[str], format: str, image: str = "png", quality: int = codecs.DEFAULT_QUALITY) -> tuple[bytes, str]:
        """Several chapters in one ZIP named after the project, each chapter as
        :meth:`export_chapter` makes it: ``<chapter>.cbz``, a ``<chapter>/`` folder of images
        (``zip``), or ``<chapter>.png`` (``strip``); ``image`` and ``quality`` as there. Chapters go in project order; empty ones
        are skipped and named in the error if none is left. Importing the ZIP gives the
        chapters back (``urakatsu/pipeline/imports.py``)."""
        if format not in ("cbz", "zip", "strip", "psd"):
            raise ValueError("format must be cbz, zip, strip or psd")
        _check_image(image)
        known = {ch.id: ch for ch in chapters_of(self.session(project_id).snapshot())}
        missing = [cid for cid in chapter_ids if cid not in known]
        if missing:
            raise KeyError(f"chapter {missing[0]} does not exist")
        wanted = [cid for cid in known if cid in set(chapter_ids)]
        filled = [cid for cid in wanted if known[cid].pages]
        if not filled:
            raise ValueError("the selected chapters have no pages to export")
        project = self.store.name(project_id)
        taken: set[str] = set()
        buffer = io.BytesIO()
        # PSD channels are PackBits, which leaves the flat areas of a page for deflate to shrink.
        compression = zipfile.ZIP_DEFLATED if format == "psd" else zipfile.ZIP_STORED
        with zipfile.ZipFile(buffer, "w", compression=compression) as archive:
            for chapter_id in filled:
                stem = files.safe_stem(known[chapter_id].name) or "chapter"
                name, n = stem, 1
                while name.casefold() in taken:
                    n += 1
                    name = f"{stem} ({n})"
                taken.add(name.casefold())
                if format in ("zip", "psd"):
                    for page, data in self.chapter_pages(project_id, chapter_id, psd=format == "psd", image=image, quality=quality)[1]:
                        archive.writestr(f"{name}/{page}", data)
                else:
                    data, _ = self.export_chapter(project_id, chapter_id, format, image, quality)
                    archive.writestr(f"{name}.{codecs.EXPORT_FORMATS[image][1] if format == 'strip' else 'cbz'}", data)
        return buffer.getvalue(), f"{files.safe_stem(project) or 'chapters'}.zip"

    def export_pages(self, project_id: str, page_ids: list[str], format: str, image: str = "png", quality: int = codecs.DEFAULT_QUALITY) -> tuple[bytes, str]:
        """Pages picked in the sidebar, in project order, packed as :meth:`export_chapter` packs a
        chapter: a ``cbz``, a ``zip`` of PNGs, one long ``strip`` PNG, or a ``psd`` ZIP of layered
        Photoshop files. Named ``<project> - <n> pages``."""
        if format not in ("cbz", "zip", "strip", "psd"):
            raise ValueError("format must be cbz, zip, strip or psd")
        _check_image(image)
        snapshot = self.session(project_id).snapshot()
        order = [page_id for chapter in chapters_of(snapshot) for page_id in chapter.pages]
        missing = [page_id for page_id in page_ids if page_id not in set(order)]
        if missing:
            raise KeyError(f"page {missing[0]} does not exist")
        wanted = [page_id for page_id in order if page_id in set(page_ids)]
        if not wanted:
            raise ValueError("name at least one page to export")
        pages = self._numbered(project_id, wanted, snapshot, psd=format == "psd", image=image, quality=quality)
        name = files.safe_stem(f"{self.store.name(project_id)} - {len(wanted)} pages") or "pages"
        if format == "psd":
            return _zip(pages, deflate=True), f"{name} (PSD).zip"
        if format == "strip":
            return codecs.encode_page(stitch([codecs.open_page(data) for _, data in pages]), image, quality), f"{name}.{codecs.EXPORT_FORMATS[image][1]}"
        return _zip(pages, deflate=False), f"{name}.{format}"

    def chapter_pages(
        self, project_id: str, chapter_id: str, psd: bool = False, image: str = "png", quality: int = codecs.DEFAULT_QUALITY
    ) -> tuple[Chapter, list[tuple[str, bytes]]]:
        """A chapter and its pages as rendered, in chapter order, as ``(file name, image)``:
        ``0001_<page>.png`` (or the ``image`` format's extension), numbered so any reader sorts
        them right. With ``psd``, layered Photoshop files instead (``page_psd``)."""
        snapshot = self.session(project_id).snapshot()
        chapter = next((ch for ch in chapters_of(snapshot) if ch.id == chapter_id), None)
        if chapter is None:
            raise KeyError(f"chapter {chapter_id} does not exist")
        if not chapter.pages:
            raise ValueError(f"{chapter.name} has no pages to export")
        return chapter, self._numbered(project_id, chapter.pages, snapshot, psd, image, quality)

    def _numbered(
        self, project_id: str, page_ids: list[str], snapshot: Snapshot, psd: bool, image: str = "png", quality: int = codecs.DEFAULT_QUALITY
    ) -> list[tuple[str, bytes]]:
        """Pages as ``(0001_<page>.png, PNG)`` in the given order (re-encoded as ``image`` when
        that is not ``png``), or ``.psd`` layered files."""
        extension = codecs.EXPORT_FORMATS[image][1]
        width = max(4, len(str(len(page_ids))))
        pages = []
        for index, page_id in enumerate(page_ids, start=1):
            label = files.safe_stem(snapshot.page(page_id).label or "") or "page"
            if psd:
                pages.append((f"{index:0{width}d}_{label}.psd", self.page_psd(project_id, page_id, snapshot)))
            else:
                pages.append((f"{index:0{width}d}_{label}.{extension}", self.page_image(project_id, page_id, image, quality, snapshot)))
        return pages

    def page_image(self, project_id: str, page_id: str, image: str = "png", quality: int = codecs.DEFAULT_QUALITY, snapshot: Optional[Snapshot] = None) -> bytes:
        """The page as rendered, encoded as ``image`` (``png``, ``jpeg``, ``webp``, ``avif`` or ``jxl``) at ``quality``."""
        data = self.render(project_id, page_id, snapshot)
        if image == "png":
            return data
        return codecs.encode_page(codecs.open_page(data), image, quality)

    def page_psd(self, project_id: str, page_id: str, snapshot: Optional[Snapshot] = None) -> bytes:
        """A page as a layered Photoshop file (``urakatsu.renderer.psd``): the art, cleanup and brush
        layers, and each text block as its own layer, so edits stay apart in other editors."""
        from urakatsu.renderer.psd import frame_psd

        snapshot = snapshot or self.session(project_id).snapshot()
        frame, _ = self._drawn(project_id, page_id, snapshot)
        return frame_psd(frame)

    def export_page(self, project_id: str, page_id: str, format: str, quality: int = codecs.DEFAULT_QUALITY) -> tuple[bytes, str]:
        """One page as a layered ``psd``, or flattened as ``png``, ``jpeg``, ``webp``, ``avif`` or
        ``jxl`` at ``quality`` (the PNG is also the ``render`` asset)."""
        if format in codecs.EXPORT_FORMATS:
            snapshot = self.session(project_id).snapshot()
            label = files.safe_stem(snapshot.page(page_id).label or "") or "page"
            return self.page_image(project_id, page_id, format, quality, snapshot), f"{label}.{codecs.EXPORT_FORMATS[format][1]}"
        if format != "psd":
            raise ValueError(f"format must be psd or one of {', '.join(codecs.EXPORT_FORMATS)}")
        snapshot = self.session(project_id).snapshot()
        label = files.safe_stem(snapshot.page(page_id).label or "") or "page"
        return self.page_psd(project_id, page_id, snapshot), f"{label}.psd"

    # -- proofreader scripts -------------------------------------------------------------------------

    def export_script(
        self,
        project_id: str,
        format: str = "docx",
        chapter_ids: Optional[list[str]] = None,
        page_ids: Optional[list[str]] = None,
        include_source: bool = True,
    ) -> tuple[bytes, str, str]:
        """Exports text blocks for selected chapters, selected pages, or the entire project as a
        proofreader script (``.docx``, LabelPlus ``.txt``, or ``.json``). Returns ``(data, filename, media_type)``."""
        fmt = scripts.normalize_format(format)
        snapshot = self.session(project_id).snapshot()
        chapters = chapters_of(snapshot)
        order = [pid for ch in chapters for pid in ch.pages]
        project_name = self.store.name(project_id)

        if page_ids and not chapter_ids:
            known = set(order)
            missing = [pid for pid in page_ids if pid not in known]
            if missing:
                raise KeyError(f"page {missing[0]} does not exist")
            wanted_set = set(page_ids)
            selected = [pid for pid in order if pid in wanted_set]
            if not selected:
                raise ValueError("name at least one page to export")
            if len(selected) == 1:
                label = snapshot.page(selected[0]).label or "page"
                stem = files.safe_stem(f"{project_name} - {label}") or "script"
            else:
                stem = files.safe_stem(f"{project_name} - {len(selected)} pages") or "script"
        elif chapter_ids:
            known_ch = {ch.id: ch for ch in chapters}
            missing_ch = [cid for cid in chapter_ids if cid not in known_ch]
            if missing_ch:
                raise KeyError(f"chapter {missing_ch[0]} does not exist")
            wanted_ch = [ch for ch in chapters if ch.id in set(chapter_ids)]
            selected = [pid for ch in wanted_ch for pid in ch.pages]
            if not selected:
                raise ValueError("the selected chapters have no pages to export")
            if len(wanted_ch) == 1:
                stem = files.safe_stem(f"{project_name} - {wanted_ch[0].name}", extension=False) or "script"
            else:
                stem = files.safe_stem(project_name, extension=False) or "script"
        else:
            selected = order
            if not selected:
                raise ValueError("this project has no pages to export")
            stem = files.safe_stem(project_name, extension=False) or "script"

        doc = scripts.build_script_document(
            snapshot=snapshot,
            project_id=project_id,
            project_name=project_name,
            page_ids=selected,
            target_language=self.config.translation.target_language,
            include_source=include_source,
        )
        data = scripts.serialize_script(doc, fmt, include_source=include_source)
        filename = f"{stem}.{scripts.SCRIPT_EXTENSIONS[fmt]}"
        return data, filename, scripts.SCRIPT_MEDIA_TYPES[fmt]

    def import_script(
        self,
        project_id: str,
        data: bytes,
        filename: Optional[str] = None,
        format: Optional[str] = None,
        chapter_id: Optional[str] = None,
        page_ids: Optional[list[str]] = None,
        dry_run: bool = False,
    ) -> scripts.ScriptImportReport:
        """Parses a proofreader script (``.docx``, LabelPlus ``.txt``, or ``.json``) and previews or
        writes changed translations back in one undoable commit."""
        if not dry_run:
            self._idle(project_id)
        session = self.session(project_id)
        fmt, doc = scripts.parse_script(data, filename=filename, fmt=format)
        report = scripts.apply_script(
            session=session,
            doc=doc,
            fmt=fmt,
            target_language=self.config.translation.target_language,
            chapter_id=chapter_id,
            page_ids=page_ids or None,
            dry_run=dry_run,
        )
        if not dry_run and report.changed_blocks > 0:
            self.store.touch(project_id)
        return report

    def delete_chapter(self, project_id: str, chapter_id: str) -> ProjectView:
        self._idle(project_id)
        self.store.delete_chapter(project_id, chapter_id)
        return self.project_view(project_id)

    def arrange(self, project_id: str, layout: list[tuple[str, list[str]]]) -> ProjectView:
        self._idle(project_id)
        self.store.arrange(project_id, layout)
        return self.project_view(project_id)

    # -- pages ---------------------------------------------------------------------------------------

    def add_page(
        self, project_id: str, name: str, data: bytes, index: int | None = None, chapter_id: str | None = None
    ) -> PageView:
        page = self.store.import_page(project_id, name, data, index, chapter_id)
        return self.page(project_id, page)

    def import_files(self, project_id: str, uploads: list[tuple[str, bytes]], chapter_id: str | None = None) -> dict:
        """Images, ZIP/CBZ archives and folders' files, each ``(path it had, bytes)``, added in one
        undo step: archives and folders as chapters, loose images to ``chapter_id``
        (``imports.gather``, ``ProjectStore.import_chapters``). Returns the new pages' ids."""
        batch = imports.gather(uploads)
        if not batch.pages:
            raise ValueError("found no images to import (Urakatsu imports images, folders of images, and ZIP or CBZ archives)")
        pages = self.store.import_chapters(project_id, batch.chapters, batch.loose, chapter_id)
        return {"pages": pages, "chapters": len(batch.chapters)}

    def remove_page(self, project_id: str, page_id: str) -> ProjectView:
        self._idle(project_id)
        self.store.remove_page(project_id, page_id)
        return self.project_view(project_id)

    def remove_pages(self, project_id: str, page_ids: list[str]) -> ProjectView:
        """Several pages removed in one undo step (the sidebar's selection)."""
        if not page_ids:
            raise ValueError("name at least one page to remove")
        self._idle(project_id)
        self.store.remove_pages(project_id, page_ids)
        return self.project_view(project_id)

    def swap_page_source(self, project_id: str, page_id: str, data: bytes) -> PageView:
        self._idle(project_id)
        return self.page(project_id, self.store.swap_page_source(project_id, page_id, data))

    def swap_page_sources(self, project_id: str, sources: list[tuple[str, bytes]]) -> ProjectView:
        self._idle(project_id)
        self.store.swap_page_sources(project_id, sources)
        return self.project_view(project_id)

    def page(self, project_id: str, page_id: str) -> PageView:
        snapshot = self.session(project_id).snapshot()
        snapshot.page(page_id)
        return page_view(snapshot, page_id)

    # -- assets / rendering ----------------------------------------------------------------------

    def renderer(self):
        if self._renderer is None:
            from urakatsu.renderer import Renderer

            self._renderer = Renderer(self.config.typesetting)
        return self._renderer

    def render(self, project_id: str, page_id: str, snapshot: Optional[Snapshot] = None) -> bytes:
        """The page as rendered, flattened to one PNG (exports, the ``render`` asset)."""
        snapshot = snapshot or self.session(project_id).snapshot()
        key = (project_id, page_id, snapshot.revision)
        with self._render_lock:
            cached = self._renders.get(key)
            if cached is not None:
                self._renders.move_to_end(key)
                return cached
        from urakatsu.renderer.svg import split_index

        frame, base = self._drawn(project_id, page_id, snapshot)
        image = replace(frame, layers=frame.layers[split_index(frame) :]).composite(onto=base)
        data = _png(image)
        with self._render_lock:
            self._renders[key] = data
            while len(self._renders) > RENDER_CACHE:
                self._renders.popitem(last=False)
        return data

    def _drawn(self, project_id: str, page_id: str, snapshot: Snapshot) -> tuple[Any, Image.Image]:
        """The page's rendered frame and the art under its text, drawn once per revision and kept
        (``_keep_frame``). The editor shows the art and the text apart (``render_parts``), so this
        flattens nothing further and encodes nothing: only exports need the whole page as a PNG."""
        from urakatsu.renderer.svg import split_index

        key = (project_id, page_id, snapshot.revision)
        with self._render_lock:
            frame, base = self._frames.get(key), self._bases.get(key)
        if frame is not None and base is not None:
            return frame, base
        with self._draw_lock:
            with self._render_lock:
                frame, base = self._frames.get(key), self._bases.get(key)
            if frame is None:
                frame = self.renderer().render(snapshot, page_id)
            if base is None:
                base = replace(frame, layers=frame.layers[: split_index(frame)]).composite()
        layouts = {
            layer.entity: {"font_size": layer.kind.font_size, "line_starts": list(layer.kind.line_starts), "writing_mode": layer.kind.writing_mode.value}
            for layer in frame.layers
            if layer.is_text()
        }
        with self._render_lock:
            self._text_layouts.pop(key, None)
            self._text_layouts[key] = layouts
            while len(self._text_layouts) > RENDER_CACHE:
                self._text_layouts.pop(next(iter(self._text_layouts)))
            self._keep_frame(key, frame, base)
        return frame, base

    def text_layout(self, project_id: str, page_id: str) -> dict[str, dict[str, Any]]:
        """How the render laid out each text block: the font size auto-fit chose and where each line (or
        column) starts in the text, so the on-canvas editor shows the text as rendered. Rendered if need be."""
        snapshot = self.session(project_id).snapshot()
        key = (project_id, page_id, snapshot.revision)
        with self._render_lock:
            if key in self._text_layouts:
                return self._text_layouts[key]
        self._drawn(project_id, page_id, snapshot)
        with self._render_lock:
            return self._text_layouts.get(key, {})

    def lift(
        self,
        project_id: str,
        page_id: str,
        layer_id: str,
        outline: Optional[list[dict[str, float]]] = None,
        font: Optional[str] = None,
        cover: bool = False,
    ) -> dict[str, Any]:
        """A text block lifted off its page as rendered, so the canvas can move it without a render per
        move: the block's own pixels and the page under them (the render without the block), both
        cropped to the block, as PNG data URLs, and where on the page the crop is. With ``outline``, as
        the block would render with that frame (unsaved): a free-form block turns as its box. With
        ``font``, as it would render in that family ("" for the default). ``cover`` widens the crop
        over the block as it is now saved, so the pair can lie over the render and hide it there."""
        snapshot = self.session(project_id).snapshot()
        if layer_id not in snapshot.text_layers(page_id):
            raise KeyError(f"page {page_id} has no text layer {layer_id}")
        if outline is not None or font is not None:
            edit = snapshot.edit()
            if outline is not None:
                _set_frame(edit, snapshot, layer_id, outline)
            if font is not None:
                edit.set(layer_id, _typography({"preferred_font": font or None}, snapshot.component(layer_id, c.Typography)))
            with self._draw_lock:
                frame = self.renderer().render(edit.snapshot(), page_id)
        else:
            frame, _ = self._drawn(project_id, page_id, snapshot)
        layer = frame.layer(layer_id)
        if layer is None or not layer.is_text():
            raise KeyError(f"text block {layer_id} is not drawn on page {page_id}")
        bounds = layer.bounds
        x0, y0, x1, y1 = bounds.x, bounds.y, bounds.x + bounds.width, bounds.y + bounds.height
        now = self._drawn(project_id, page_id, snapshot)[0].layer(layer_id) if cover else None
        if now is not None:
            x0, y0 = min(x0, now.bounds.x), min(y0, now.bounds.y)
            x1, y1 = max(x1, now.bounds.x + now.bounds.width), max(y1, now.bounds.y + now.bounds.height)
        left, top = max(math.floor(x0), 0), max(math.floor(y0), 0)
        right, bottom = min(math.ceil(x1), frame.width), min(math.ceil(y1), frame.height)
        if right <= left or bottom <= top:
            raise KeyError(f"text block {layer_id} is not drawn on page {page_id}")
        box = (left, top, right, bottom)
        text = replace(frame, layers=[layer]).composite(box)
        under = replace(frame, layers=[other for other in frame.layers if other is not layer]).composite(box)
        return {"x": left, "y": top, "width": right - left, "height": bottom - top, "text": _data_url(text), "under": _data_url(under)}

    def lift_image(self, project_id: str, page_id: str, layer_id: str) -> dict[str, Any]:
        """The page's art under a placed image and the raster layers over it (empty when there are none),
        as PNG data URLs, so the canvas can show the image between them while it is moved or scaled."""
        snapshot = self.session(project_id).snapshot()
        if layer_id not in snapshot.raster_layers(page_id):
            raise KeyError(f"page {page_id} has no raster layer {layer_id}")
        frame, _ = self._drawn(project_id, page_id, snapshot)
        art = [layer for layer in frame.layers if not layer.is_text()]
        at = next((i for i, layer in enumerate(art) if layer.entity == layer_id), len(art))
        over = art[at + 1 :]
        return {
            "under": _data_url(replace(frame, layers=art[:at]).composite()),
            "over": _data_url(replace(frame, layers=over).composite()) if any(layer.presentation.visible for layer in over) else "",
        }

    def _keep_frame(self, key: tuple[str, str, int], frame, base: Optional[Image.Image] = None) -> None:
        """Keeps a rendered frame for lifting its blocks (hold ``_render_lock``), with the art under its
        text when the render drew it."""
        self._frames[key] = frame
        self._frames.move_to_end(key)
        if base is not None:
            self._bases[key] = base
        while len(self._frames) > FRAME_CACHE:
            evicted, _ = self._frames.popitem(last=False)
            self._bases.pop(evicted, None)

    def render_parts(self, project_id: str, page_id: str, snapshot: Optional[Snapshot] = None) -> tuple[bytes, bytes]:
        """The render as the editor shows it: the art under the text (PNG) and everything from the first
        text layer up as SVG, glyphs as outlines (``urakatsu.renderer.svg``). The browser draws the SVG at
        the size the page is shown, so text stays sharp when zoomed in, as Koharu's WebGPU canvas
        keeps it; the export is still the raster render at the page's size."""
        from urakatsu.renderer.svg import layers_svg, split_index

        snapshot = snapshot or self.session(project_id).snapshot()
        key = (project_id, page_id, snapshot.revision)
        with self._render_lock:
            cached = self._parts.get(key)
            if cached is not None:
                self._parts.move_to_end(key)
                return cached
        frame, base = self._drawn(project_id, page_id, snapshot)
        parts = (_png(base), layers_svg(frame, frame.layers[split_index(frame) :]))
        with self._render_lock:
            self._parts[key] = parts
            while len(self._parts) > RENDER_CACHE:
                self._parts.popitem(last=False)
        return parts

    def _thumbnail(self, blob: str, read: Callable[[], bytes]) -> bytes:
        """A sidebar thumbnail of a source image, kept on disk under its blob's (content) hash so a
        restart does not decode every page again: decoding a page is most of a cold sidebar's load."""
        path = home() / "cache" / "thumbnails" / f"{blob}.jpg"
        try:
            return path.read_bytes()
        except OSError:
            pass
        image = Image.open(io.BytesIO(read())).convert("RGB")
        image.thumbnail((256, 256))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=80)
        data = buffer.getvalue()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        except OSError:
            pass  # a read-only or full disk only costs the next start a decode
        return data

    def chapter_thumbnail(self, project_id: str, chapter_id: str, width: int = 160, max_height: int = 420) -> Optional[tuple[bytes, str]]:
        """A stitched vertical preview thumbnail of a chapter's top slices, cached under the
        content hash of the contributing page blobs so webtoon chapters preview as one continuous
        strip rather than Slice #1 alone."""
        import hashlib

        snapshot = self.session(project_id).snapshot()
        chapter = next((ch for ch in chapters_of(snapshot) if ch.id == chapter_id), None)
        if chapter is None:
            raise KeyError(f"chapter {chapter_id} does not exist")
        if not chapter.pages:
            return None

        # Pick enough top pages to fill ``max_height`` once scaled to ``width``.
        chosen: list[tuple[str, int]] = []
        accumulated = 0
        for page_id in chapter.pages:
            asset = snapshot.asset(page_id, "source")
            if asset is None:
                continue
            meta = snapshot.page(page_id)
            scaled_h = max(1, round(meta.height * width / max(1.0, meta.width)))
            chosen.append((asset.blob, scaled_h))
            accumulated += scaled_h
            if accumulated >= max_height:
                break
        if not chosen:
            return None

        digest = hashlib.blake2b(
            f"{width}x{max_height}:" .encode("ascii") + ",".join(blob for blob, _ in chosen).encode("ascii"),
            digest_size=16,
        ).hexdigest()
        cache_key = f"ch:{digest}"
        cached = self._thumbnails.get(cache_key)
        if cached is not None:
            return cached, "image/jpeg"

        path = home() / "cache" / "thumbnails" / f"ch_{digest}.jpg"
        try:
            data = path.read_bytes()
            self._thumbnails[cache_key] = data
            return data, "image/jpeg"
        except OSError:
            pass

        out_height = min(max_height, accumulated)
        canvas = Image.new("RGB", (width, out_height), (255, 255, 255))
        y = 0
        for blob, scaled_h in chosen:
            if y >= out_height:
                break
            image = codecs.open_page(snapshot.blobs.read(blob)).convert("RGB")
            resized = image.resize((width, scaled_h), Image.Resampling.LANCZOS)
            remaining = out_height - y
            if resized.height > remaining:
                resized = resized.crop((0, 0, width, remaining))
            canvas.paste(resized, (0, y))
            y += resized.height

        buffer = io.BytesIO()
        canvas.save(buffer, format="JPEG", quality=82)
        data = buffer.getvalue()
        self._thumbnails[cache_key] = data
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        except OSError:
            pass
        return data, "image/jpeg"

    def asset(self, project_id: str, page_id: str, kind: str) -> Optional[tuple[bytes, str, int, int]]:
        snapshot = self.session(project_id).snapshot()
        meta = snapshot.page(page_id)
        size = (int(meta.width), int(meta.height))
        if kind == "render":
            return self.render(project_id, page_id, snapshot), "image/png", *size
        if kind == "render-base":
            return self.render_parts(project_id, page_id, snapshot)[0], "image/png", *size
        if kind == "render-text":
            return self.render_parts(project_id, page_id, snapshot)[1], "image/svg+xml", *size
        if kind == "thumbnail":
            source = snapshot.asset(page_id, "source")
            if source is None:
                return None
            if source.blob not in self._thumbnails:
                self._thumbnails[source.blob] = self._thumbnail(source.blob, lambda: snapshot.blobs.read(source.blob))
            return self._thumbnails[source.blob], "image/jpeg", *size
        if kind.startswith("layer:"):
            layer = kind.removeprefix("layer:")
            if layer not in snapshot.raster_layers(page_id):
                return None
            asset = snapshot.asset(layer, "source")
            return (snapshot.blobs.read(asset.blob), asset.media_type, *size) if asset else None
        if kind.startswith("original:"):
            layer = kind.removeprefix("original:")
            asset = snapshot.asset(layer, placed.ORIGINAL) if layer in snapshot.raster_layers(page_id) else None
            if asset is None:
                return None
            return snapshot.blobs.read(asset.blob), asset.media_type, asset.metadata.width or 0, asset.metadata.height or 0
        if kind == "cleanup":
            for layer in snapshot.raster_layers(page_id, c.RasterLayerKind.CLEANUP):
                asset = snapshot.asset(layer, "source")
                if asset is not None:
                    return snapshot.blobs.read(asset.blob), asset.media_type, *size
            return None
        asset = snapshot.asset(page_id, kind)
        if asset is None:
            return None
        return snapshot.blobs.read(asset.blob), asset.media_type, *size

    # -- text blocks (user edits, committed with user authorship) ------------------------------------

    def update_text_block(self, project_id: str, page_id: str, layer_id: str, patch: dict[str, Any]) -> PageView:
        session = self.session(project_id)
        snapshot = session.snapshot()
        if layer_id not in snapshot.text_layers(page_id):
            raise KeyError(f"page {page_id} has no text layer {layer_id}")
        content = snapshot.layer_content(layer_id)
        edit = snapshot.edit()
        if "source_text" in patch:
            current = snapshot.component(content, c.SourceText)
            edit.set(content, c.SourceText(text=c.Authored.user(patch["source_text"] or ""), language=current.language if current else None))
        if "translation" in patch:
            current = snapshot.component(content, c.Translation)
            language = current.language if current else self.config.translation.target_language
            text = patch["translation"] or ""
            # Rich text comes with the text it formats; a translation without styles is plain.
            styles = [
                c.TextStyle(**{**style, "color": parse_rgba(style.get("color")), "gradient": _gradient(style.get("gradient"))})
                for style in patch.get("translation_styles") or []
            ]
            styles = c.normalize_text_styles(styles, len(text))
            edit.set(content, c.Translation(text=c.Authored.user(text), language=language, styles=styles))
        if "typography" in patch:
            edit.set(layer_id, _typography(patch["typography"], snapshot.component(layer_id, c.Typography)))
        if "frame" in patch:
            _set_frame(edit, snapshot, layer_id, patch["frame"])
        if "warp" in patch or "distort" in patch:
            _set_distortion(edit, snapshot, layer_id, patch)
        if "visible" in patch:
            visibility = snapshot.component(layer_id, c.Visibility) or c.Visibility()
            visibility.visible = bool(patch["visible"])
            edit.set(layer_id, visibility)
        session.commit(edit.finish())
        self.store.touch(project_id)
        return self.page(project_id, page_id)

    def fit_text_block_to_bubble(self, project_id: str, page_id: str, layer_id: str, margin: Optional[float] = None) -> PageView:
        """Frames a text layer in its speech bubble's inner contour, ``margin`` pixels in from the edge.

        Only the editor's manual "Fit to bubble" does this; the pipeline never does. The bubble is the
        one the text flows in, else the smallest bubble around the text's centre. The frame becomes an
        inset of the bubble (its share of it, when other text flows in the same bubble), the layer is
        made to flow in that bubble so the layout follows its contour line by line, and the size goes
        back to fitting the space."""
        from urakatsu.renderer.bubble import bubble_margin, inset_polygon
        from urakatsu.renderer.renderer import _resolve_balloon_flows

        session = self.session(project_id)
        snapshot = session.snapshot()
        if layer_id not in snapshot.text_layers(page_id):
            raise KeyError(f"page {page_id} has no text layer {layer_id}")
        bubble = snapshot.balloon_target(layer_id) or _bubble_around(snapshot, page_id, layer_id)
        if bubble is None:
            raise ValueError("this text is not inside a speech bubble")
        geometry = snapshot.component(bubble, c.Geometry)
        if geometry is None or len(geometry.points) < 3:
            raise ValueError("the speech bubble has no outline")
        if snapshot.balloon_target(layer_id) == bubble:
            # Its share of a bubble that several texts flow in (as the renderer divides it).
            shared = _resolve_balloon_flows(snapshot, page_id).get(layer_id)
            if shared is not None and len(shared.geometry.points) >= 3:
                geometry = shared.geometry
        polygon = [(p.x, p.y) for p in geometry.points]
        inset = inset_polygon(polygon, bubble_margin(polygon) if margin is None else max(0.0, float(margin))) or polygon
        edit = snapshot.edit()
        _set_frame(edit, snapshot, layer_id, [{"x": x, "y": y} for x, y in inset])
        if snapshot.balloon_target(layer_id) != bubble:
            for kind in (c.Relations.FLOWS_IN, c.Relations.FITS_TO):
                relation = snapshot.relation_from(layer_id, kind)
                if relation is not None:
                    edit.remove_relation(relation.id)
            edit.relate(c.Relations.FLOWS_IN, layer_id, bubble)
        edit.set(layer_id, _typography({"auto_fit": True, "size": None}, snapshot.component(layer_id, c.Typography)))
        session.commit(edit.finish())
        self.store.touch(project_id)
        return self.page(project_id, page_id)

    def create_text_block(self, project_id: str, page_id: str, bounds: dict[str, float]) -> PageView:
        """A manual paragraph layer with its own frame (no detected region)."""
        session = self.session(project_id)
        snapshot = session.snapshot()
        snapshot.page(page_id)
        edit = snapshot.edit()
        content = edit.add_text_content(page_id, At.END)
        layer = edit.add_text_layer(page_id, At.END, content, c.TextLayout(kind=c.TextLayoutKind.PARAGRAPH))
        edit.set(layer, c.Geometry.rectangle(bounds["x"], bounds["y"], bounds["width"], bounds["height"]))
        session.commit(edit.finish())
        self.store.touch(project_id)
        return self.page(project_id, page_id)

    def delete_text_block(self, project_id: str, page_id: str, layer_id: str) -> PageView:
        session = self.session(project_id)
        snapshot = session.snapshot()
        if layer_id not in snapshot.text_layers(page_id):
            raise KeyError(f"page {page_id} has no text layer {layer_id}")
        content = snapshot.layer_content(layer_id)
        edit = snapshot.edit()
        edit.remove_entity(layer_id, RemovePolicy.CASCADE)
        still_presented = [r for r in snapshot.relations_to(content, c.Relations.PRESENTS) if r.source != layer_id]
        if not still_presented:
            # The text region it was read from goes with it, so a page whose text is all deleted
            # is detected again on the next run (DetectionStage.skip).
            for relation in snapshot.relations_from(content, c.Relations.RECOGNIZED_FROM):
                if not [r for r in snapshot.relations_to(relation.target, c.Relations.RECOGNIZED_FROM) if r.source != content]:
                    edit.remove_entity(relation.target, RemovePolicy.CASCADE)
            edit.remove_entity(content, RemovePolicy.CASCADE)
        session.commit(edit.finish())
        self.store.touch(project_id)
        return self.page(project_id, page_id)

    # -- layers (any layer: text or raster) ------------------------------------------------------------

    def _layer_siblings(self, snapshot: Snapshot, page_id: str, layer_id: str) -> list[str]:
        if layer_id in snapshot.text_layers(page_id):
            return snapshot.text_layers(page_id)
        if layer_id in snapshot.raster_layers(page_id):
            return snapshot.raster_layers(page_id)
        raise KeyError(f"page {page_id} has no layer {layer_id}")

    def set_layer_visibility(
        self, project_id: str, page_id: str, layer_ids: list[str], visible: Optional[bool], opacity: Optional[float]
    ) -> PageView:
        session = self.session(project_id)
        snapshot = session.snapshot()
        edit = snapshot.edit()
        for layer_id in layer_ids:
            self._layer_siblings(snapshot, page_id, layer_id)
            visibility = snapshot.component(layer_id, c.Visibility) or c.Visibility()
            if visible is not None:
                visibility.visible = visible
            if opacity is not None:
                visibility.opacity = min(1.0, max(0.0, float(opacity)))
            edit.set(layer_id, visibility)
        session.commit(edit.finish())
        self.store.touch(project_id)
        return self.page(project_id, page_id)

    def move_layer(self, project_id: str, page_id: str, layer_id: str, delta: int) -> PageView:
        """Moves a layer ``delta`` places among its siblings (positive is later, which draws on top)."""
        session = self.session(project_id)
        snapshot = session.snapshot()
        siblings = self._layer_siblings(snapshot, page_id, layer_id)
        index = siblings.index(layer_id)
        target = max(0, min(len(siblings) - 1, index + delta))
        if target == index:
            return self.page(project_id, page_id)
        anchor = siblings[target]
        edit = snapshot.edit()
        edit.move_entity(layer_id, snapshot.parent(layer_id), At.after(anchor) if target > index else At.before(anchor))
        session.commit(edit.finish())
        self.store.touch(project_id)
        return self.page(project_id, page_id)

    def set_raster_layer(
        self, project_id: str, page_id: str, kind: str, layer_id: Optional[str], png: bytes, at: Optional[tuple[int, int]] = None
    ) -> PageView:
        """Replaces a raster layer's pixels (brush and eraser strokes); creates the paint layer on first use.

        With ``at``, ``png`` is a patch: it replaces the layer's pixels in its rectangle at that offset.
        """
        layer_kind = c.RasterLayerKind(kind)
        image = Image.open(io.BytesIO(png))
        image.load()  # decodes it all, so a damaged upload fails here
        session = self.session(project_id)
        snapshot = session.snapshot()
        meta = snapshot.page(page_id)
        size = (int(meta.width), int(meta.height))
        if at is None and image.size != size:
            raise ValueError(f"layer is {image.width}x{image.height}, the page is {size[0]}x{size[1]}")
        if at is not None and not (0 <= at[0] and 0 <= at[1] and at[0] + image.width <= size[0] and at[1] + image.height <= size[1]):
            raise ValueError(f"a {image.width}x{image.height} patch at {at} is outside the {size[0]}x{size[1]} page")
        edit = snapshot.edit()
        rasters = snapshot.raster_layers(page_id)
        if layer_id:
            if layer_id not in rasters:
                raise KeyError(f"page {page_id} has no raster layer {layer_id}")
            entity = layer_id
        else:
            existing = snapshot.raster_layers(page_id, layer_kind)
            if existing:
                entity = existing[-1]
            else:
                entity = edit.add_entity(page_id, At.after(rasters[-1]) if rasters else At.START)
                edit.set(entity, c.RasterLayer(origin=c.user(), name=layer_kind.value.capitalize(), kind=layer_kind))
        if at is not None:
            current = snapshot.asset(entity, "source") if entity in rasters else None
            layer = Image.open(io.BytesIO(snapshot.blobs.read(current.blob))).convert("RGBA") if current else Image.new("RGBA", size)
            layer.paste(image.convert("RGBA"), at)
            data = _png(layer)
        elif image.format == "PNG" and image.mode == "RGBA":
            data = png  # already what is stored: re-encoding would cost ~40 ms for the same pixels
        else:
            data = _png(image.convert("RGBA"))
        edit.set_asset(
            entity,
            "source",
            c.AssetInput(
                data=data,
                media_type="image/png",
                metadata=c.AssetMetadata(width=size[0], height=size[1], attributes={}),
            ),
        )
        layer = snapshot.component(entity, c.RasterLayer) if entity in rasters else None
        if layer is not None and layer.kind is c.RasterLayerKind.IMAGE:
            # Painting on a placed image makes it an ordinary paint layer (Photoshop's Rasterize):
            # drawing it again from the picture would drop the strokes.
            edit.set(entity, layer.model_copy(update={"kind": c.RasterLayerKind.PAINT}))
            edit.remove(entity, c.Geometry)
            edit.remove_asset(entity, placed.ORIGINAL)
        session.commit(edit.finish())
        self.store.touch(project_id)
        return self.page(project_id, page_id)

    def page_art(self, project_id: str, page_id: str, base: str = "source") -> Image.Image:
        """The page's pixels without text, as RGB: the original scan (``source``), or what the
        editor shows under the text layers (``current``: the scan with cleanup, paint and edits)."""
        snapshot = self.session(project_id).snapshot()
        if base == "source":
            asset = snapshot.asset(page_id, "source")
            if asset is None:
                raise KeyError(f"page {page_id} has no source image")
            return Image.open(io.BytesIO(snapshot.blobs.read(asset.blob))).convert("RGB")
        if base != "current":
            raise ValueError(f"unknown base {base!r}; use source or current")
        with self._draw_lock:
            frame = self.renderer().render(snapshot, page_id)
        art = replace(frame, layers=[layer for layer in frame.layers if not layer.is_text()]).composite()
        flat = Image.new("RGB", art.size, (255, 255, 255))
        flat.paste(art, mask=art.getchannel("A"))
        return flat

    def add_raster_layer(
        self,
        project_id: str,
        page_id: str,
        name: str,
        image: Image.Image,
        kind: str = "edit",
        hide_layers: tuple[str, ...] = (),
        hide_all_text: bool = False,
    ) -> tuple[PageView, str, list[str]]:
        """Adds a raster layer above the others and hides text layers in the same commit, so one
        undo removes both: ``hide_layers``, or every visible one with ``hide_all_text``. Which
        exist is read now, not when the caller looked (an image edit takes minutes, and a
        re-run in between replaces the page's text layers); ids that are gone are skipped.
        Returns the page, the new layer's id and the layers hidden."""
        session = self.session(project_id)
        snapshot = session.snapshot()
        meta = snapshot.page(page_id)
        if image.size != (int(meta.width), int(meta.height)):
            raise ValueError(f"layer is {image.width}x{image.height}, the page is {int(meta.width)}x{int(meta.height)}")
        texts = snapshot.text_layers(page_id)
        buffer = io.BytesIO()
        image.convert("RGBA").save(buffer, format="PNG")
        edit = snapshot.edit()
        rasters = snapshot.raster_layers(page_id)
        entity = edit.add_entity(page_id, At.after(rasters[-1]) if rasters else At.START)
        edit.set(entity, c.RasterLayer(origin=c.user(), name=name, kind=c.RasterLayerKind(kind)))
        edit.set_asset(
            entity,
            "source",
            c.AssetInput(
                data=buffer.getvalue(),
                media_type="image/png",
                metadata=c.AssetMetadata(width=image.width, height=image.height, attributes={}),
            ),
        )
        hidden = []
        for layer_id in texts if hide_all_text else [t for t in hide_layers if t in texts]:
            visibility = snapshot.component(layer_id, c.Visibility) or c.Visibility()
            if visibility.visible:
                visibility.visible = False
                edit.set(layer_id, visibility)
                hidden.append(layer_id)
        session.commit(edit.finish())
        self.store.touch(project_id)
        return self.page(project_id, page_id), entity, hidden

    def add_empty_layer(self, project_id: str, page_id: str, name: Optional[str] = None, above: Optional[str] = None) -> PageView:
        """Adds an empty paint layer (Photoshop's New Layer) directly above raster layer ``above``, or
        above every raster layer. It has no pixels until its first stroke; the renderer skips it till then."""
        session = self.session(project_id)
        snapshot = session.snapshot()
        snapshot.page(page_id)
        rasters = snapshot.raster_layers(page_id)
        if above is not None and above not in rasters:
            raise KeyError(f"page {page_id} has no raster layer {above}")
        if not name:
            taken = {snapshot.component(layer, c.RasterLayer).name for layer in rasters}
            name = next(f"Layer {n}" for n in range(1, len(rasters) + 2) if f"Layer {n}" not in taken)
        edit = snapshot.edit()
        anchor = above or (rasters[-1] if rasters else None)
        entity = edit.add_entity(page_id, At.after(anchor) if anchor else At.START)
        edit.set(entity, c.RasterLayer(origin=c.user(), name=name, kind=c.RasterLayerKind.PAINT))
        session.commit(edit.finish())
        self.store.touch(project_id)
        return self.page(project_id, page_id)

    def place_image(
        self, project_id: str, page_id: str, data: bytes, name: Optional[str] = None, above: Optional[str] = None
    ) -> PageView:
        """Places a picture over the page as a layer of its own, transparency and all (Photoshop's Place):
        in the middle, at its own size or as large as fits, directly above raster layer ``above`` or
        above every raster layer."""
        picture, stored, media_type = placed.read_picture(data)
        session = self.session(project_id)
        snapshot = session.snapshot()
        meta = snapshot.page(page_id)
        size = (int(meta.width), int(meta.height))
        rasters = snapshot.raster_layers(page_id)
        if above is not None and above not in rasters:
            raise KeyError(f"page {page_id} has no raster layer {above}")
        edit = snapshot.edit()
        anchor = above or (rasters[-1] if rasters else None)
        entity = edit.add_entity(page_id, At.after(anchor) if anchor else At.START)
        edit.set(entity, c.RasterLayer(origin=c.user(), name=(name or "").strip() or "Image", kind=c.RasterLayerKind.IMAGE))
        edit.set_asset(
            entity,
            placed.ORIGINAL,
            c.AssetInput(data=stored, media_type=media_type, metadata=c.AssetMetadata(width=picture.width, height=picture.height, attributes={})),
        )
        _draw_placed(edit, entity, picture, placed.centred(picture.size, size), size)
        session.commit(edit.finish())
        self.store.touch(project_id)
        return self.page(project_id, page_id)

    def set_layer_frame(self, project_id: str, page_id: str, layer_id: str, frame: list[dict[str, float]]) -> PageView:
        """Moves, scales or turns a placed image: ``frame`` is where its corners go, from the top left clockwise."""
        session = self.session(project_id)
        snapshot = session.snapshot()
        original = snapshot.asset(layer_id, placed.ORIGINAL) if layer_id in snapshot.raster_layers(page_id) else None
        if original is None:
            raise KeyError(f"page {page_id} has no placed image {layer_id}")
        meta = snapshot.page(page_id)
        size = (int(meta.width), int(meta.height))
        corners = placed.checked_frame([(p["x"], p["y"]) for p in frame], size)
        picture, _, _ = placed.read_picture(snapshot.blobs.read(original.blob))
        edit = snapshot.edit()
        _draw_placed(edit, layer_id, picture, corners, size)
        session.commit(edit.finish())
        self.store.touch(project_id)
        return self.page(project_id, page_id)

    def delete_layer(self, project_id: str, page_id: str, layer_id: str) -> PageView:
        snapshot = self.session(project_id).snapshot()
        if layer_id in snapshot.text_layers(page_id):
            return self.delete_text_block(project_id, page_id, layer_id)
        if layer_id not in snapshot.raster_layers(page_id):
            raise KeyError(f"page {page_id} has no layer {layer_id}")
        session = self.session(project_id)
        edit = snapshot.edit()
        edit.remove_entity(layer_id, RemovePolicy.CASCADE)
        session.commit(edit.finish())
        self.store.touch(project_id)
        return self.page(project_id, page_id)

    # -- jobs ----------------------------------------------------------------------------------------

    async def start_run(
        self,
        project_id: str,
        operation: Operation,
        page_ids: list[str] | None = None,
        region: Optional[Bounds] = None,
        entities: list[str] | None = None,
        inpainting_mask: Optional[bytes] = None,
        fill_prompt: Optional[str] = None,
        force: bool = False,
    ) -> Job:
        """Starts a pipeline run. ``fill_prompt`` (with ``inpainting_mask``) makes it a generative fill;
        ``force`` redoes stages on pages that already have their results (Redo), keeping user edits."""
        session = self.session(project_id)
        if self.automations.busy:
            raise ProjectBusy("an automation is running; stop it to run the pipeline by hand")
        if project_id in self._restitching:
            raise ProjectBusy("wait for the chapter to finish restitching")
        if entities:
            scope = EntitiesScope(tuple(entities))
        elif region is not None:
            if not page_ids or len(page_ids) != 1:
                raise ValueError("region scope requires exactly one page")
            scope = RegionScope(page_ids[0], region)
        elif page_ids:
            scope = PagesScope(tuple(page_ids))
        else:
            scope = ProjectScope()
        mask = None
        if fill_prompt is not None and not inpainting_mask:
            raise ValueError("generative fill requires a selection mask")
        if inpainting_mask:
            if not page_ids or len(page_ids) != 1:
                raise ValueError("an inpainting mask requires exactly one page")
            mask = InpaintingMask(page=page_ids[0], png=inpainting_mask, prompt=fill_prompt.strip() if fill_prompt else None, generative=fill_prompt is not None)
        job = Job(id=f"job_{int(time.time() * 1000):x}{len(self.jobs)}", project_id=project_id, stop=StopToken())
        request = Request(operation=operation, scope=scope, stop=job.stop, progress=job.publish, inpainting_mask=mask, force=force)
        self.jobs[job.id] = job
        job.publish(Progress(kind=ProgressKind.QUEUED))

        async def runner() -> None:
            try:
                report = await self.pipeline.execute(session, request)
                job.completed, job.total = report.completed, report.total
                job.status = report.status.value
                job.publish(
                    Progress(
                        kind=ProgressKind.STOPPED if job.status == "stopped" else ProgressKind.COMPLETED,
                        completed=report.completed,
                        total=report.total,
                        elapsed_ms=report.elapsed_ms,
                    )
                )
            except PipelineError as error:
                job.status = "failed"
                job.error = str(error)
                job.publish(Progress(kind=ProgressKind.FAILED, stage=error.stage, message=str(error)))
            except Exception as error:
                log.exception("run %s crashed", job.id)
                job.status = "failed"
                job.error = str(error)
                job.publish(Progress(kind=ProgressKind.FAILED, message=str(error)))
            finally:
                self.store.touch(project_id)
                job.finish()

        job.task = asyncio.create_task(runner())
        return job

    async def events(self, job_id: str) -> AsyncIterator[Progress]:
        job = self.jobs[job_id]
        queue: asyncio.Queue = asyncio.Queue()
        for event in job.events:
            queue.put_nowait(event)
        if job.status != "running":
            queue.put_nowait(None)
        else:
            job.queues.append(queue)
        try:
            while True:
                event = await queue.get()
                if event is None:
                    return
                yield event
        finally:
            if queue in job.queues:
                job.queues.remove(queue)

    def stop(self, job_id: str) -> None:
        self.jobs[job_id].stop.stop()

    def prioritize(
        self,
        job_id: str,
        page_id: str,
        stages: list[Stage] | None = None,
        force: bool = False,
        inpainting_mask: Optional[bytes] = None,
        fill_prompt: Optional[str] = None,
    ) -> bool:
        """Next: puts ``page_id`` first in the running job ``job_id`` (``pipeline/scheduler.py``).
        With ``inpainting_mask`` (and ``fill_prompt`` for a generative fill), the masked job goes
        first instead, as ``start_run`` would run it. False when the job is not the one running
        now; the caller then starts a run of its own."""
        job = self.jobs[job_id]
        if job.status != "running":
            return False
        mask = None
        if fill_prompt is not None and not inpainting_mask:
            raise ValueError("generative fill requires a selection mask")
        if inpainting_mask:
            mask = InpaintingMask(page=page_id, png=inpainting_mask, prompt=fill_prompt.strip() if fill_prompt else None, generative=fill_prompt is not None)
        return self.pipeline.prioritize(job.stop, page_id, stages or None, force, mask)

    def job_info(self) -> list[JobInfo]:
        return [
            JobInfo(id=j.id, project_id=j.project_id, status=j.status, completed=j.completed, total=j.total, started_at=j.started_at, error=j.error)
            for j in sorted(self.jobs.values(), key=lambda j: j.started_at, reverse=True)
        ]

    # -- fonts ----------------------------------------------------------------------------------------

    def fonts(self) -> list[tuple[str, list[str]]]:
        families = self.renderer().available_fonts()
        result = []
        for family in families:
            name = getattr(family, "name", None) or family.get("name")  # type: ignore[union-attr]
            faces = getattr(family, "faces", None) or family.get("faces", [])  # type: ignore[union-attr]
            result.append((name, [getattr(f, "post_script_name", str(f)) for f in faces]))
        return result

    def font_face(self, family: str, weight: int = 400, italic: bool = False) -> Optional[tuple[bytes, str]]:
        """The font file the renderer draws ``family`` with at that weight and style, with its media type, for
        the browser: the on-canvas text editor shows text in the layer's font, which may come from the bundled
        catalog rather than the system. None when the family is not installed, or is a face in a collection
        (browsers load whole files only)."""
        from urakatsu.renderer.types import FontStyle

        for font in self.renderer().fonts.resolve(family, weight, FontStyle.ITALIC if italic else None, [], "A"):
            if font.family_name.lower() != family.lower():
                continue
            data = font.data()
            if font.index != 0 or data[:4] == b"ttcf":
                return None
            return data, "font/otf" if data[:4] == b"OTTO" else "font/ttf"
        return None

    async def close(self) -> None:
        await self.automations.close()
        for job in self.jobs.values():
            job.stop.stop()
        tasks = [j.task for j in self.jobs.values() if j.task and not j.task.done()]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.links.close()
        self.systems.close()
        self.pipeline.unload_all()


def _zip(entries: list[tuple[str, bytes]], deflate: bool = False) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED if deflate else zipfile.ZIP_STORED) as archive:
        for name, data in entries:
            archive.writestr(name, data)
    return buffer.getvalue()


def _check_image(image: str) -> None:
    if image not in codecs.EXPORT_FORMATS:
        raise ValueError(f"image must be one of {', '.join(codecs.EXPORT_FORMATS)}")
    codecs.require(image)


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=3)
    return buffer.getvalue()


def _draw_placed(edit, layer_id: str, picture: Image.Image, corners: list[tuple[float, float]], size: tuple[int, int]) -> None:
    """Gives a placed image its frame and the page-sized pixels that go with it."""
    edit.set(layer_id, c.Geometry(points=[c.Point(x=x, y=y) for x, y in corners]))
    edit.set_asset(
        layer_id,
        "source",
        c.AssetInput(
            data=_png(placed.draw(picture, corners, size)),
            media_type="image/png",
            metadata=c.AssetMetadata(width=size[0], height=size[1], attributes={}),
        ),
    )


def _set_frame(edit, snapshot: Snapshot, layer_id: str, frame: list[dict[str, float]]) -> None:
    """Gives a text layer a new frame; its layout becomes the user's, its angle the frame's own."""
    points = [c.Point(x=float(p["x"]), y=float(p["y"])) for p in frame]
    if len(points) < 3:
        raise ValueError("a frame needs at least three points")
    edit.set(layer_id, c.Geometry(points=points))
    layout = snapshot.component(layer_id, c.TextLayout)
    if layout is not None:
        edit.set(layer_id, layout.model_copy(update={"origin": c.user(), "angle_degrees": None}))


def _set_distortion(edit, snapshot: Snapshot, layer_id: str, patch: dict[str, Any]) -> None:
    """The user's warp (``{"style", "bend"}``, ``None`` or a zero bend for none) and free-transform
    corners (four fractional points, empty for none) of a text layer."""
    layout = snapshot.component(layer_id, c.TextLayout)
    if layout is None:
        raise KeyError(f"text layer {layer_id} has no layout")
    update: dict[str, Any] = {}
    if "warp" in patch:
        warp = patch["warp"]
        bend = max(-1.0, min(1.0, float(warp.get("bend") or 0.0))) if warp else 0.0
        if warp and bend and not math.isfinite(bend):
            raise ValueError("the warp's bend is a number between -1 and 1")
        update["warp"] = c.TextWarp(style=c.TextWarpStyle(warp.get("style") or "arc"), bend=bend) if warp and bend else None
    if "distort" in patch:
        points = [c.Point(x=float(p["x"]), y=float(p["y"])) for p in patch["distort"] or []]
        if points and len(points) != 4:
            raise ValueError("a free transform moves the four corners of the box")
        if any(not (math.isfinite(p.x) and math.isfinite(p.y)) or abs(p.x) > 50 or abs(p.y) > 50 for p in points):
            raise ValueError("free-transform corners are fractions of the box's size")
        identity = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        if points and all(abs(p.x - x) < 1e-6 and abs(p.y - y) < 1e-6 for p, (x, y) in zip(points, identity)):
            points = []
        update["distort"] = points or None
    edit.set(layer_id, layout.model_copy(update={**update, "origin": c.user()}))


def _bubble_around(snapshot: Snapshot, page_id: str, layer_id: str) -> Optional[str]:
    """The smallest speech bubble on the page around the centre of a text layer's frame."""
    from urakatsu.renderer.bubble import _point_in_polygon

    frame = snapshot.frame(layer_id)
    if frame is None or not frame.points:
        return None
    cx = sum(p.x for p in frame.points) / len(frame.points)
    cy = sum(p.y for p in frame.points) / len(frame.points)
    best: Optional[tuple[float, str]] = None
    for entity in snapshot.descendants(page_id):
        region = snapshot.component(entity, c.Region)
        if region is None or region.kind != c.RegionKinds.BUBBLE:
            continue
        geometry = snapshot.component(entity, c.Geometry)
        if geometry is None or len(geometry.points) < 3:
            continue
        polygon = [(p.x, p.y) for p in geometry.points]
        if not _point_in_polygon(polygon, (cx, cy), 1e-6):
            continue
        area = abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]))) / 2
        if best is None or area < best[0]:
            best = (area, entity)
    return best[1] if best else None


def _data_url(image: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(_png(image)).decode("ascii")


def _gradient(data: Optional[dict[str, Any]]) -> Optional[c.Gradient]:
    """A gradient from the client's form (hex colours); fewer than two stops is no gradient."""
    if not data:
        return None
    stops = [c.GradientStop(offset=float(stop["offset"]), color=parse_rgba(stop["color"])) for stop in data.get("stops", []) if parse_rgba(stop.get("color"))]
    if len(stops) < 2:
        return None
    return c.Gradient(kind=c.GradientKind(data.get("kind") or "linear"), angle=float(data.get("angle", 90.0)), stops=stops)


def _typography(data: dict[str, Any], current: Optional[c.Typography]) -> c.Typography:
    """Merges ``data`` (the properties the user set) into the layer's style, which becomes user-authored.

    Differs from Koharu, whose ``set_typography`` stores the inspector's whole style as user-authored:
    a writing mode the detector guessed (vertical for vertical Japanese) is only a hint the renderer
    ignores for a horizontal-script translation, but once user-authored it is obeyed, so changing
    just the color turned an English free-text block into vertical letter columns. A generated
    writing mode is therefore dropped (back to automatic) unless the user sets one.
    """
    base = current.model_dump() if current else {}
    base.pop("origin", None)
    if current is not None and not isinstance(current.origin, c.UserOrigin) and "writing_mode" not in data:
        base["writing_mode"] = None
    value = dict(base)
    for key in ("preferred_font", "font_weight", "size", "stroke_width", "tracking", "line_height"):
        if key in data:
            value[key] = data[key]
    if value.get("line_height") is not None and not 0.1 <= value["line_height"] <= 10.0:
        raise ValueError("leading is a multiple of the size between 0.1 and 10")
    if value.get("tracking") is not None and not -1000.0 <= value["tracking"] <= 10000.0:
        raise ValueError("tracking is between -1000 and 10000 thousandths of an em")
    if "auto_fit" in data:
        value["auto_fit"] = bool(data["auto_fit"])
    if "style" in data:
        if data["style"] and data["style"] not in STYLES:
            raise ValueError(f"unknown lettering style {data['style']!r}; expected one of {list(STYLES)}")
        value["style"] = data["style"] or None
    if "font_style" in data:
        value["font_style"] = c.FontStyle(data["font_style"]) if data["font_style"] else None
    if "alignment" in data:
        value["alignment"] = c.TextAlignment(data["alignment"]) if data["alignment"] else None
    if "writing_mode" in data:
        value["writing_mode"] = c.WritingMode(data["writing_mode"]) if data["writing_mode"] else None
    for key in ("color", "stroke_color"):
        if key in data:
            value[key] = parse_rgba(data[key])
    for key in ("fill_gradient", "stroke_gradient"):
        if key in data:
            value[key] = _gradient(data[key])
    if not value.get("auto_fit", True) and value.get("size") is None:
        raise ValueError("a fixed-size typography needs a size")
    return c.Typography(**value)
