"""The agents' process-wide owner: sign-in, models, conversations and running turns."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Optional

from .agent import agent_classes, get_agent
from .bots import BotManager
from .chatgpt import ChatGptAuth
from .commands import COMMANDS, parse as parse_command
from .image_edit import AntigravityImageEditor, ChatGptImageEditor, ImageEditor, UrakatsuCloudImageEditor
from .messages import MessageImage
from .models import ModelDirectory
from .session import ConversationStore, Turns
from .tools import DEFAULT_ACCESS, ToolContext, access_rank

if TYPE_CHECKING:  # pragma: no cover
    from urakatsu.service.workspace import Workspace

MAX_USER_IMAGES = 8


class AgentService:
    def __init__(self, workspace: "Workspace", chatgpt: Optional[ChatGptAuth] = None, store: Optional[ConversationStore] = None):
        self.workspace = workspace
        self.chatgpt = chatgpt or ChatGptAuth()
        self.models = ModelDirectory(workspace, self.chatgpt)
        self.store = store or ConversationStore()
        self.turns = Turns(self.store)
        self.bots = BotManager(self, root=store.root if store is not None else None)

    def agents(self) -> list[dict[str, Any]]:
        return [{"id": cls.id, "name": cls.name, "description": cls.description} for cls in agent_classes()]

    def conversation(self, conversation_id: str) -> dict[str, Any]:
        conversation = self.store.get(conversation_id)
        return {**conversation.to_json(), "running": self.turns.running(conversation_id)}

    async def send(
        self,
        conversation_id: Optional[str],
        text: str,
        model: str,
        agent: str = "assistant",
        project_id: Optional[str] = None,
        page_id: Optional[str] = None,
        selection: Optional[list[str]] = None,
        access: str = DEFAULT_ACCESS,
        images: Optional[list[str]] = None,
    ) -> str:
        """Starts a turn (creating the conversation when ``conversation_id`` is empty); returns its id.

        A message that starts with ``/`` is a slash command: it runs without the model, on the
        open page and the text blocks ``selection`` names. ``access`` is what the user lets the
        agent do in this turn (``tools.ACCESS``). ``images`` are base64 data URLs attached to the
        user message."""
        text = text.strip()
        raw_images = [img for img in (images or []) if img]
        if not text and not raw_images:
            raise ValueError("the message is empty")
        if len(raw_images) > MAX_USER_IMAGES:
            raise ValueError(f"at most {MAX_USER_IMAGES} images can be attached to one message")
        access_rank(access)
        parsed = parse_command(text) if text else None
        command = None
        if parsed is not None:
            if raw_images:
                raise ValueError("slash commands do not take attached images")
            backend = None
            vision = False
        else:
            backend = await self.models.backend(model)
            vision = bool(backend.vision)
            if raw_images and not vision:
                raise ValueError(f"{model} does not support vision; switch to a vision-capable model to send images")
        bot = self.bots.for_conversation(conversation_id) if conversation_id else None
        context = ToolContext(
            self.workspace,
            project_id=project_id,
            page_id=page_id,
            image_editor=await self.image_editor(),
            access=access,
            vision=vision,
            save_image=self.store.save_image,
            bot_name=bot.name if bot is not None else None,
            bot_instructions=bot.settings.instructions if bot is not None else None,
        )
        if parsed is not None:
            command = (parsed[0], parsed[0].build(context, parsed[1], list(selection or [])))
        attached: list[MessageImage] = []
        for index, raw in enumerate(raw_images, start=1):
            label = f"Attachment {index}" if len(raw_images) > 1 else "Attached image"
            attached.append(await asyncio.to_thread(self.store.save_image_data_url, raw, label))
        if conversation_id:
            conversation = self.store.get(conversation_id)
            conversation.project_id = conversation.project_id or project_id
        else:
            conversation = self.store.create(agent, model, project_id)
        if bot is not None:
            self.bots.touch(bot.id)
        self.turns.start(conversation, text, get_agent(conversation.agent), backend, context, command, images=attached)
        return conversation.id

    def _antigravity_ready(self) -> bool:
        """Whether Antigravity CLI is installed and has listed models (signed in)."""
        if not any(spec.id == "antigravity" for spec in self.models.cli.installed()):
            return False
        if self.models.cli.status.get("antigravity"):
            return False
        listing = self.models._listing
        return listing is not None and any(m.get("provider") == "antigravity" for m in listing.get("models") or ())

    async def image_editor(self) -> Optional[ImageEditor]:
        """The image model edit_image and bot avatar generation use, whichever model chats:
        the signed-in ChatGPT account, else Nano Banana on Urakatsu Cloud when the key may
        generate images, else the signed-in Antigravity CLI subscription; ``None`` hides the tool."""
        if self.chatgpt.signed_in():
            return ChatGptImageEditor(self.chatgpt)
        from urakatsu.remote import cloud

        if (await asyncio.to_thread(cloud.image_access)).ok:
            return UrakatsuCloudImageEditor()
        if self._antigravity_ready():
            return AntigravityImageEditor()
        return None

    def commands(self) -> list[dict[str, str]]:
        return [command.describe() for command in COMMANDS.values()]

    async def close(self) -> None:
        self.chatgpt.cancel_login()
        await self.bots.close()
        await self.turns.close()
        await self.models.cli.close()
