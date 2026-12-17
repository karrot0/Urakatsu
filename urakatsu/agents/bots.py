"""Autonomous chapter-translation bots: schedule, Home Chat, Needs You items, and stylized avatars.

A bot lives under ``~/.urakatsu/agents/bots.json`` (custom avatars under
``~/.urakatsu/agents/bot-avatars``) and owns a dedicated ``Home Chat`` conversation in
``ConversationStore``. On its schedule (interval, daily, weekly) or when triggered manually,
it finds untranslated chapters, runs the configured pipeline stages and/or an AI agent
review/glossary/vision-QA pass, logs progress into Home Chat, and raises ``needs_you``
items when the user's attention is requested.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import time
from datetime import datetime, timedelta
from datetime import time as clock
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional

from PIL import Image
from pydantic import BaseModel, Field, field_validator

from urakatsu.core.config import home
from urakatsu.core.stage import Operation, Stage

from .messages import Message, decode_image_data_url, new_id
from .tools import DEFAULT_ACCESS, access_rank

if TYPE_CHECKING:  # pragma: no cover
    from .service import AgentService

log = logging.getLogger(__name__)

TICK_SECONDS = 15.0
MAX_RUNS = 20
MAX_NEEDS_YOU = 50
AVATAR_SIZE = 512

AVATAR_PRESETS: tuple[str, ...] = ("octopus", "manta", "penguin", "shiba", "cat", "red_panda")
AVATAR_COLORS: tuple[str, ...] = (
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
)

Frequency = Literal["manual", "interval", "daily", "weekly"]
BotMode = Literal["pipeline", "agent", "pipeline_and_review"]
ReviewGate = Literal["none", "on_errors", "always"]


class BotAvatar(BaseModel):
    kind: Literal["preset", "custom"] = "preset"
    preset: str = "octopus"
    bg: str = "#bae6fd"
    image_id: Optional[str] = None

    @field_validator("preset")
    @classmethod
    def _preset(cls, value: str) -> str:
        return value if value in AVATAR_PRESETS else AVATAR_PRESETS[0]

    @field_validator("bg")
    @classmethod
    def _bg(cls, value: str) -> str:
        clean = value.strip()
        if len(clean) == 7 and clean.startswith("#"):
            try:
                int(clean[1:], 16)
                return clean.lower()
            except ValueError:
                pass
        return AVATAR_COLORS[0]


class BotSchedule(BaseModel):
    frequency: Frequency = "daily"
    interval_minutes: int = 120
    time: str = "01:00"
    days: list[int] = Field(default_factory=lambda: list(range(7)))

    @field_validator("interval_minutes")
    @classmethod
    def _interval(cls, value: int) -> int:
        return max(5, min(int(value), 7 * 24 * 60))

    @field_validator("time")
    @classmethod
    def _time(cls, value: str) -> str:
        hours, minutes = value.split(":")
        clock(int(hours), int(minutes))
        return f"{int(hours):02d}:{int(minutes):02d}"

    @field_validator("days")
    @classmethod
    def _days(cls, value: list[int]) -> list[int]:
        cleaned = sorted({int(day) for day in value if 0 <= int(day) <= 6})
        return cleaned or list(range(7))

    def next_after(self, after: float) -> Optional[float]:
        if self.frequency == "manual":
            return None
        if self.frequency == "interval":
            return after + self.interval_minutes * 60.0
        hours, minutes = (int(part) for part in self.time.split(":"))
        at = clock(hours, minutes)
        days = self.days if self.frequency == "weekly" else list(range(7))
        start = datetime.fromtimestamp(after).date()
        for offset in range(8):
            day = start + timedelta(days=offset)
            if day.weekday() in days:
                when = datetime.combine(day, at).timestamp()
                if when > after:
                    return when
        return None


class BotSettings(BaseModel):
    mode: BotMode = "pipeline_and_review"
    model: str = ""
    access: str = DEFAULT_ACCESS
    stages: list[str] = Field(default_factory=lambda: [s.value for s in Stage.all()])
    target_language: Optional[str] = None
    max_chapters_per_run: Optional[int] = 3
    download_new: bool = False
    auto_glossary: bool = True
    vision_qa: bool = True
    review_gate: ReviewGate = "on_errors"
    export_komga: bool = False
    instructions: str = ""

    @field_validator("access")
    @classmethod
    def _access(cls, value: str) -> str:
        access_rank(value)
        return value

    @field_validator("max_chapters_per_run")
    @classmethod
    def _max_chapters(cls, value: Optional[int]) -> Optional[int]:
        if value is None or value <= 0:
            return None
        return min(int(value), 100)


class NeedsYouItem(BaseModel):
    id: str = Field(default_factory=lambda: new_id("ny"))
    title: str
    detail: str = ""
    kind: Literal["review", "error", "decision"] = "review"
    project_id: Optional[str] = None
    chapter_id: Optional[str] = None
    page_id: Optional[str] = None
    created_at: float = Field(default_factory=time.time)
    resolved: bool = False


class BotRun(BaseModel):
    id: str = Field(default_factory=lambda: new_id("run"))
    trigger: Literal["schedule", "manual"] = "manual"
    status: Literal["running", "completed", "failed", "stopped"] = "running"
    started_at: float = Field(default_factory=time.time)
    finished_at: Optional[float] = None
    chapters: list[str] = Field(default_factory=list)
    pages: int = 0
    summary: str = ""
    error: Optional[str] = None


class TranslationBot(BaseModel):
    id: str = Field(default_factory=lambda: new_id("bot"))
    name: str = "Chapter Translator"
    enabled: bool = True
    project_id: Optional[str] = None
    avatar: BotAvatar = Field(default_factory=BotAvatar)
    schedule: BotSchedule = Field(default_factory=BotSchedule)
    settings: BotSettings = Field(default_factory=BotSettings)
    home_conversation_id: Optional[str] = None
    completed_chapters: list[str] = Field(default_factory=list)
    needs_you: list[NeedsYouItem] = Field(default_factory=list)
    runs: list[BotRun] = Field(default_factory=list)
    status: Literal["idle", "running", "error"] = "idle"
    status_text: str = ""
    next_run: Optional[float] = None
    last_run: Optional[float] = None
    last_activity: float = Field(default_factory=time.time)
    created_at: float = Field(default_factory=time.time)

    def open_needs_you(self) -> int:
        return sum(1 for item in self.needs_you if not item.resolved)

    def to_json(self) -> dict[str, Any]:
        return {**self.model_dump(mode="json"), "needs_you_count": self.open_needs_you()}


class BotBody(BaseModel):
    name: str = "Chapter Translator"
    enabled: bool = True
    project_id: Optional[str] = None
    avatar: BotAvatar = Field(default_factory=BotAvatar)
    schedule: BotSchedule = Field(default_factory=BotSchedule)
    settings: BotSettings = Field(default_factory=BotSettings)


def _hex_rgb(color: str) -> tuple[int, int, int]:
    clean = color.lstrip("#")
    if len(clean) != 6:
        return (186, 230, 253)
    return (int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16))


def _square_png(image: Image.Image, size: int = AVATAR_SIZE) -> bytes:
    rgba = image.convert("RGBA")
    side = min(rgba.width, rgba.height)
    left = (rgba.width - side) // 2
    top = (rgba.height - side) // 2
    cropped = rgba.crop((left, top, left + side, top + side))
    if side != size:
        cropped = cropped.resize((size, size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    cropped.save(buffer, format="PNG")
    return buffer.getvalue()


class BotManager:
    """Owns all translation bots, their schedule loop, Home Chats, and custom avatars."""

    def __init__(self, service: "AgentService", root: Optional[Path] = None):
        self.service = service
        self.root = root or home() / "agents"
        self.path = self.root / "bots.json"
        self.avatars_dir = self.root / "bot-avatars"
        self._bots: dict[str, TranslationBot] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._loop_task: Optional[asyncio.Task] = None
        self._load()

    # -- persistence -----------------------------------------------------------------------------

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = self.path.read_text(encoding="utf-8")
            import json

            items = json.loads(raw)
            if isinstance(items, list):
                for entry in items:
                    bot = TranslationBot.model_validate(entry)
                    # A process restart leaves no live run behind.
                    if bot.status == "running":
                        bot.status = "idle"
                        bot.status_text = ""
                    self._bots[bot.id] = bot
        except Exception as error:
            log.warning("could not read bots from %s: %s", self.path, error)

    def _save(self) -> None:
        import json

        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        payload = [bot.model_dump(mode="json") for bot in self._bots.values()]
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        temporary.replace(self.path)

    # -- CRUD ------------------------------------------------------------------------------------

    def list(self, project_id: Optional[str] = None) -> list[TranslationBot]:
        bots = [
            bot
            for bot in self._bots.values()
            if project_id is None or bot.project_id is None or bot.project_id == project_id
        ]
        return sorted(bots, key=lambda b: (b.open_needs_you() > 0, b.last_activity, b.created_at), reverse=True)

    def get(self, bot_id: str) -> TranslationBot:
        bot = self._bots.get(bot_id)
        if bot is None:
            raise KeyError(f"no bot {bot_id}")
        return bot

    def for_conversation(self, conversation_id: str) -> Optional[TranslationBot]:
        for bot in self._bots.values():
            if bot.home_conversation_id == conversation_id:
                return bot
        return None

    def ensure_home_chat(self, bot: TranslationBot) -> str:
        if bot.home_conversation_id:
            try:
                self.service.store.get(bot.home_conversation_id)
                return bot.home_conversation_id
            except KeyError:
                pass
        conversation = self.service.store.create("assistant", bot.settings.model, bot.project_id)
        conversation.title = "Home Chat"
        self.service.store.save(conversation)
        bot.home_conversation_id = conversation.id
        self._save()
        return conversation.id

    def create(self, body: BotBody) -> TranslationBot:
        now = time.time()
        name = body.name.strip() or "Chapter Translator"
        bot = TranslationBot(
            name=name,
            enabled=body.enabled,
            project_id=body.project_id or None,
            avatar=body.avatar,
            schedule=body.schedule,
            settings=body.settings,
            next_run=body.schedule.next_after(now) if body.enabled else None,
            last_activity=now,
            created_at=now,
        )
        self._bots[bot.id] = bot
        self.ensure_home_chat(bot)
        self._save()
        return bot

    def update(self, bot_id: str, body: BotBody) -> TranslationBot:
        bot = self.get(bot_id)
        now = time.time()
        schedule_changed = body.schedule != bot.schedule or body.enabled != bot.enabled
        bot.name = body.name.strip() or bot.name
        bot.enabled = body.enabled
        bot.project_id = body.project_id or None
        bot.avatar = body.avatar
        bot.schedule = body.schedule
        bot.settings = body.settings
        if schedule_changed:
            bot.next_run = bot.schedule.next_after(now) if bot.enabled else None
        bot.last_activity = now
        self.ensure_home_chat(bot)
        self._save()
        return bot

    def delete(self, bot_id: str) -> None:
        bot = self.get(bot_id)
        self.stop(bot_id)
        self._bots.pop(bot_id, None)
        if bot.home_conversation_id:
            self.service.turns.stop(bot.home_conversation_id)
            self.service.store.delete(bot.home_conversation_id)
        self._save()

    def reset_progress(self, bot_id: str) -> TranslationBot:
        bot = self.get(bot_id)
        bot.completed_chapters.clear()
        bot.last_activity = time.time()
        self._save()
        return bot

    def touch(self, bot_id: str) -> None:
        bot = self._bots.get(bot_id)
        if bot is not None:
            bot.last_activity = time.time()
            self._save()

    def add_needs_you(
        self,
        bot: TranslationBot,
        title: str,
        detail: str = "",
        kind: Literal["review", "error", "decision"] = "review",
        project_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        page_id: Optional[str] = None,
    ) -> NeedsYouItem:
        item = NeedsYouItem(
            title=title,
            detail=detail,
            kind=kind,
            project_id=project_id,
            chapter_id=chapter_id,
            page_id=page_id,
        )
        bot.needs_you.insert(0, item)
        bot.needs_you = bot.needs_you[:MAX_NEEDS_YOU]
        bot.last_activity = time.time()
        self._save()
        return item

    def resolve_needs_you(self, bot_id: str, item_id: str, dismiss: bool = False) -> TranslationBot:
        bot = self.get(bot_id)
        if dismiss:
            bot.needs_you = [item for item in bot.needs_you if item.id != item_id]
        else:
            found = False
            for item in bot.needs_you:
                if item.id == item_id:
                    item.resolved = True
                    found = True
                    break
            if not found:
                raise KeyError(f"no needs_you item {item_id}")
        bot.last_activity = time.time()
        self._save()
        return bot

    # -- custom avatars --------------------------------------------------------------------------

    def _avatar_path(self, image_id: str) -> Path:
        if not image_id or not image_id.isalnum():
            raise KeyError(f"no avatar {image_id}")
        return self.avatars_dir / f"{image_id}.png"

    def save_avatar_image(self, image: Image.Image) -> str:
        raw = _square_png(image)
        image_id = hashlib.sha256(raw).hexdigest()[:20]
        path = self._avatar_path(image_id)
        if not path.exists():
            self.avatars_dir.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(raw)
            temporary.replace(path)
        return image_id

    def save_avatar_data_url(self, data_url: str) -> str:
        return self.save_avatar_image(decode_image_data_url(data_url))

    def get_avatar(self, image_id: str) -> tuple[bytes, str]:
        path = self._avatar_path(image_id)
        if not path.exists():
            raise KeyError(f"no avatar {image_id}")
        return path.read_bytes(), "image/png"

    async def generate_avatar(self, prompt: str, bg: str = "#bae6fd") -> str:
        """Generates a stylized kawaii mascot avatar using the configured image model."""
        subject = prompt.strip()
        if not subject:
            raise ValueError("describe the mascot you want to generate")
        editor = await self.service.image_editor()
        if (
            editor is None
            and self.service.models._listing is None
            and any(spec.id == "antigravity" for spec in self.service.models.cli.installed())
        ):
            await self.service.models.list()
            editor = await self.service.image_editor()
        if editor is None:
            raise ValueError(
                "no image model is available; sign in with ChatGPT, sign in with Antigravity (agy), "
                "or enable image generation on your Urakatsu Cloud key"
            )
        styled = (
            f"Draw a cute stylized kawaii chibi mascot portrait of {subject}, centered and filling most of the square frame. "
            "Use thick uniform warm dark-brown outlines, clean flat soft cel-shaded vector sticker style, glossy dark round "
            "eyes with tiny white highlights, and a sweet friendly expression. Keep the background completely flat solid "
            f"color {bg} with no text, no watermark, and no border."
        )
        generated = await editor.generate(styled, (1024, 1024), quality="medium", bg=bg)
        return await asyncio.to_thread(self.save_avatar_image, generated)

    # -- scheduler & execution -------------------------------------------------------------------

    def start(self) -> None:
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._scheduler_loop(), name="bot-scheduler")

    async def close(self) -> None:
        if self._loop_task is not None and not self._loop_task.done():
            self._loop_task.cancel()
        tasks = [task for task in self._tasks.values() if not task.done()]
        for task in tasks:
            task.cancel()
        to_await = [*tasks, *([self._loop_task] if self._loop_task is not None else [])]
        if to_await:
            await asyncio.gather(*to_await, return_exceptions=True)
        self._tasks.clear()
        self._loop_task = None

    async def _scheduler_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(TICK_SECONDS)
                now = time.time()
                for bot in list(self._bots.values()):
                    if not bot.enabled or bot.status == "running" or bot.schedule.frequency == "manual":
                        continue
                    if bot.next_run is None:
                        bot.next_run = bot.schedule.next_after(now)
                        self._save()
                        continue
                    if bot.next_run <= now:
                        try:
                            self.run_now(bot.id, trigger="schedule")
                        except Exception as error:
                            log.warning("scheduled run for bot %s failed to start: %s", bot.id, error)
        except asyncio.CancelledError:
            return

    def running(self, bot_id: str) -> bool:
        task = self._tasks.get(bot_id)
        return task is not None and not task.done()

    def stop(self, bot_id: str) -> None:
        task = self._tasks.get(bot_id)
        if task is not None and not task.done():
            task.cancel()
        bot = self._bots.get(bot_id)
        if bot is not None and bot.home_conversation_id:
            self.service.turns.stop(bot.home_conversation_id)

    def run_now(
        self,
        bot_id: str,
        project_id: Optional[str] = None,
        trigger: Literal["schedule", "manual"] = "manual",
    ) -> TranslationBot:
        bot = self.get(bot_id)
        if self.running(bot_id):
            raise ValueError(f"{bot.name} is already running")
        target_project = bot.project_id or project_id
        bot.status = "running"
        bot.status_text = "Starting…"
        bot.last_activity = time.time()
        self._save()
        task = asyncio.create_task(self._execute(bot, target_project, trigger), name=f"bot-run-{bot.id}")
        self._tasks[bot.id] = task
        return bot

    def _select_chapters(self, bot: TranslationBot, project_id: Optional[str]) -> list[tuple[str, str, str, list[str]]]:
        """Returns ``(project_id, chapter_id, chapter_name, page_ids)`` for pending chapters."""
        workspace = self.service.workspace
        project_ids = [project_id] if project_id else [p.id for p in workspace.list_projects()]
        done = set(bot.completed_chapters)
        selected: list[tuple[str, str, str, list[str]]] = []
        limit = bot.settings.max_chapters_per_run
        for pid in project_ids:
            try:
                view = workspace.project_view(pid)
            except KeyError:
                continue
            for chapter in view.chapters:
                key = f"{pid}:{chapter.id}"
                if key in done or chapter.id in done or not chapter.page_ids:
                    continue
                selected.append((pid, chapter.id, chapter.name, list(chapter.page_ids)))
                if limit is not None and len(selected) >= limit:
                    return selected
        return selected

    def _append_home_note(self, bot: TranslationBot, text: str) -> None:
        chat_id = self.ensure_home_chat(bot)
        conversation = self.service.store.get(chat_id)
        conversation.messages.append(Message("assistant", text, model=f"bot:{bot.id}"))
        self.service.store.save(conversation)

    def _stages_operation(self, bot: TranslationBot) -> Operation:
        parsed: list[Stage] = []
        for raw in bot.settings.stages:
            try:
                parsed.append(Stage.parse(raw))
            except ValueError:
                continue
        return Operation.select(parsed) if parsed else Operation.full()

    def _review_prompt(self, bot: TranslationBot, chapters: list[tuple[str, str, str, list[str]]], ran_pipeline: bool) -> str:
        chapter_list = ", ".join(f"{name} ({len(pages)} pages, id {cid})" for _, cid, name, pages in chapters)
        lines = [
            f"You are running an automated translation job for bot '{bot.name}'.",
            f"Target chapters: {chapter_list}.",
        ]
        if ran_pipeline:
            lines.append("The pipeline stages have already run on these chapters. Review the resulting translations for consistency, tone, and accuracy, and fix any issues you find.")
        else:
            lines.append("Translate these chapters using your tools (read each page, run any needed pipeline stages, or edit translations directly).")
        if bot.settings.auto_glossary:
            lines.append("Update the project's knowledge base (save_knowledge) with any new character names, places, or recurring terms.")
        if bot.settings.vision_qa:
            lines.append("If view_page is available, inspect rendered pages where balloons look tight or lettering might have been missed.")
        if bot.settings.instructions.strip():
            lines.append(f"Bot instructions:\n{bot.settings.instructions.strip()}")
        lines.append("Finish with a short summary of what you translated or fixed, and clearly list anything that needs the user's review.")
        return "\n\n".join(lines)

    async def _execute(
        self,
        bot: TranslationBot,
        project_id: Optional[str],
        trigger: Literal["schedule", "manual"],
    ) -> None:
        run = BotRun(trigger=trigger)
        bot.runs.insert(0, run)
        bot.runs = bot.runs[:MAX_RUNS]
        self._save()
        try:
            chapters = self._select_chapters(bot, project_id)
            if not chapters:
                run.status = "completed"
                run.finished_at = time.time()
                run.summary = "No untranslated chapters waiting."
                bot.status = "idle"
                bot.status_text = ""
                bot.last_run = run.finished_at
                bot.next_run = bot.schedule.next_after(run.finished_at) if bot.enabled else None
                bot.last_activity = run.finished_at
                if trigger == "manual":
                    self._append_home_note(bot, "Checked for new chapters — everything is already translated.")
                self._save()
                return

            ran_pipeline = False
            errors: list[str] = []
            completed_names: list[str] = []
            total_pages = 0

            if bot.settings.mode in ("pipeline", "pipeline_and_review"):
                operation = self._stages_operation(bot)
                for pid, cid, cname, page_ids in chapters:
                    bot.status_text = f"Translating {cname}…"
                    self._save()
                    job = await self.service.workspace.start_run(pid, operation, page_ids)
                    async for _ in self.service.workspace.events(job.id):
                        pass
                    if job.status == "failed":
                        errors.append(f"{cname}: {job.error or 'pipeline failed'}")
                    elif job.status == "stopped":
                        raise asyncio.CancelledError()
                    else:
                        ran_pipeline = True
                        completed_names.append(cname)
                        total_pages += len(page_ids)
                        key = f"{pid}:{cid}"
                        if key not in bot.completed_chapters:
                            bot.completed_chapters.append(key)

            # Run an AI agent turn in Home Chat when configured and a model is set.
            agent_ran = False
            if bot.settings.mode in ("agent", "pipeline_and_review") and bot.settings.model:
                first_pid, _, _, first_pages = chapters[0]
                chat_id = self.ensure_home_chat(bot)
                bot.status_text = "Reviewing with AI…" if ran_pipeline else "Translating with AI…"
                self._save()
                prompt = self._review_prompt(bot, chapters, ran_pipeline)
                try:
                    await self.service.send(
                        chat_id,
                        prompt,
                        bot.settings.model,
                        project_id=first_pid,
                        page_id=first_pages[0] if first_pages else None,
                        access=bot.settings.access,
                    )
                    async for event in self.service.turns.events(chat_id):
                        if event.get("type") == "error":
                            errors.append(str(event.get("message") or "agent step failed"))
                    agent_ran = True
                    if bot.settings.mode == "agent" and not errors:
                        for pid, cid, cname, page_ids in chapters:
                            completed_names.append(cname)
                            total_pages += len(page_ids)
                            key = f"{pid}:{cid}"
                            if key not in bot.completed_chapters:
                                bot.completed_chapters.append(key)
                except Exception as error:
                    errors.append(f"AI review: {error}")

            now = time.time()
            run.chapters = completed_names or [c[2] for c in chapters]
            run.pages = total_pages
            run.finished_at = now
            if errors:
                run.status = "failed"
                run.error = "; ".join(errors)
                run.summary = f"Finished with issues: {run.error}"
                bot.status = "error"
                bot.status_text = "Needs attention"
            else:
                run.status = "completed"
                chapter_summary = ", ".join(run.chapters)
                run.summary = f"Translated {len(run.chapters)} chapter(s) ({total_pages} pages): {chapter_summary}."
                bot.status = "idle"
                bot.status_text = ""

            if not agent_ran:
                self._append_home_note(bot, run.summary)

            if bot.settings.review_gate == "always" or (bot.settings.review_gate == "on_errors" and errors):
                first_pid, first_cid, first_cname, first_pages = chapters[0]
                self.add_needs_you(
                    bot,
                    title=f"Issues in {first_cname}" if errors else f"Review {first_cname}" if len(run.chapters) == 1 else f"Review {len(run.chapters)} chapters",
                    detail=run.summary,
                    kind="error" if errors else "review",
                    project_id=first_pid,
                    chapter_id=first_cid,
                    page_id=first_pages[0] if first_pages else None,
                )

            bot.last_run = now
            bot.next_run = bot.schedule.next_after(now) if bot.enabled else None
            bot.last_activity = now
            self._save()
        except asyncio.CancelledError:
            now = time.time()
            run.status = "stopped"
            run.finished_at = now
            run.summary = "Stopped by user."
            bot.status = "idle"
            bot.status_text = ""
            bot.last_activity = now
            self._save()
        except Exception as error:
            log.warning("bot %s run failed: %s", bot.id, error, exc_info=True)
            now = time.time()
            run.status = "failed"
            run.finished_at = now
            run.error = str(error) or type(error).__name__
            run.summary = f"Run failed: {run.error}"
            bot.status = "error"
            bot.status_text = "Run failed"
            bot.last_run = now
            bot.next_run = bot.schedule.next_after(now) if bot.enabled else None
            bot.last_activity = now
            self.add_needs_you(bot, title=f"{bot.name} failed", detail=run.summary, kind="error", project_id=project_id)
            self._append_home_note(bot, run.summary)
            self._save()
        finally:
            self._tasks.pop(bot.id, None)
