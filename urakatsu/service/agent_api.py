"""JSON routes for agents under ``/api/v1/agent``.

``/agent/models`` lists what can run an agent, ``/agent/auth/chatgpt*`` signs in with
ChatGPT, and ``/agent/conversations*`` holds the chats. Sending a message starts a turn
in the background; ``.../events`` streams its events as server-sent events, replaying
the turn so far, so the panel can re-attach after it was closed.
"""

from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from urakatsu.agents import AgentService
from urakatsu.agents.backends.base import AgentError
from urakatsu.agents.bots import AVATAR_COLORS, AVATAR_PRESETS, BotBody
from urakatsu.agents.tools import DEFAULT_ACCESS


class MessageBody(BaseModel):
    text: str = ""
    model: str
    agent: str = "assistant"
    conversation_id: Optional[str] = None
    project_id: Optional[str] = None
    page_id: Optional[str] = None
    selection: list[str] = []
    access: str = DEFAULT_ACCESS
    images: list[str] = []


class AvatarUploadBody(BaseModel):
    data_url: str


class AvatarGenerateBody(BaseModel):
    prompt: str
    bg: str = "#bae6fd"


def _guard(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except HTTPException:
        raise
    except KeyError as error:
        raise HTTPException(404, str(error.args[0]) if error.args else "not found") from error
    except (ValueError, AgentError) as error:
        raise HTTPException(400, str(error)) from error


def agent_router(agents: AgentService) -> APIRouter:
    router = APIRouter(prefix="/agent", tags=["agent"])

    @router.get("/agents")
    def list_agents():
        return agents.agents()

    @router.get("/commands")
    def list_commands():
        """The slash commands the message box offers."""
        return agents.commands()

    @router.get("/models")
    async def list_models(refresh: bool = False):
        """Answers from the saved listing at once; ``stale`` asks the caller to refresh in the background."""
        models, stale = await agents.models.list(refresh)
        return {"models": [m.model_dump() for m in models], "stale": stale}

    @router.get("/subscriptions")
    def list_subscriptions():
        """The coding-agent CLIs an agent can run on (Claude, OpenCode, GitHub Copilot, Antigravity, Muse Code):
        whether each is installed, how to sign in, and why the last listing found no models."""
        from urakatsu.agents.cli_agents import CLI_AGENTS, resolve_command

        cli = agents.models.cli
        return [
            {
                "id": spec.id,
                "name": spec.name,
                "installed": resolve_command(spec) is not None,
                "login": spec.login,
                "error": cli.status.get(spec.id),
            }
            for spec in CLI_AGENTS.values()
        ]

    @router.get("/auth/chatgpt")
    def chatgpt_status():
        return agents.chatgpt.status()

    @router.post("/auth/chatgpt/login")
    def chatgpt_login():
        url = _guard(agents.chatgpt.start_login)
        return {"url": url}

    @router.post("/auth/chatgpt/cancel", status_code=204)
    def chatgpt_cancel():
        agents.chatgpt.cancel_login()

    @router.post("/auth/chatgpt/logout", status_code=204)
    def chatgpt_logout():
        agents.chatgpt.logout()

    @router.get("/conversations")
    def list_conversations(project_id: Optional[str] = Query(None)):
        return agents.store.list(project_id)

    @router.get("/conversations/{conversation_id}")
    def get_conversation(conversation_id: str):
        return _guard(agents.conversation, conversation_id)

    @router.delete("/conversations/{conversation_id}", status_code=204)
    def delete_conversation(conversation_id: str):
        agents.turns.stop(conversation_id)
        _guard(agents.store.delete, conversation_id)

    @router.post("/messages")
    async def send_message(body: MessageBody):
        try:
            conversation_id = await agents.send(
                body.conversation_id,
                body.text,
                body.model,
                body.agent,
                body.project_id,
                body.page_id,
                body.selection,
                body.access,
                body.images,
            )
        except KeyError as error:
            raise HTTPException(404, str(error.args[0]) if error.args else "not found") from error
        except (ValueError, AgentError) as error:
            raise HTTPException(400, str(error)) from error
        return {"conversation_id": conversation_id}

    @router.get("/images/{image_id}")
    def get_image(image_id: str):
        data, media_type = _guard(agents.store.get_image, image_id)
        return Response(content=data, media_type=media_type, headers={"Cache-Control": "public, max-age=31536000, immutable"})

    # -- translation bots ------------------------------------------------------------------------

    @router.get("/bots")
    async def list_bots(project_id: Optional[str] = Query(None)):
        can_generate = (await agents.image_editor()) is not None
        return {
            "bots": [bot.to_json() for bot in agents.bots.list(project_id)],
            "presets": list(AVATAR_PRESETS),
            "colors": list(AVATAR_COLORS),
            "can_generate_avatar": can_generate,
        }

    @router.post("/bots")
    def create_bot(body: BotBody):
        return _guard(agents.bots.create, body).to_json()

    @router.get("/bots/avatars/{image_id}")
    def get_bot_avatar(image_id: str):
        data, media_type = _guard(agents.bots.get_avatar, image_id)
        return Response(content=data, media_type=media_type, headers={"Cache-Control": "public, max-age=31536000, immutable"})

    @router.post("/bots/avatar/upload")
    def upload_bot_avatar(body: AvatarUploadBody):
        image_id = _guard(agents.bots.save_avatar_data_url, body.data_url)
        return {"image_id": image_id, "url": f"/api/v1/agent/bots/avatars/{image_id}"}

    @router.post("/bots/avatar/generate")
    async def generate_bot_avatar(body: AvatarGenerateBody):
        try:
            image_id = await agents.bots.generate_avatar(body.prompt, body.bg)
        except (ValueError, AgentError) as error:
            raise HTTPException(400, str(error)) from error
        return {"image_id": image_id, "url": f"/api/v1/agent/bots/avatars/{image_id}"}

    @router.get("/bots/{bot_id}")
    def get_bot(bot_id: str):
        return _guard(agents.bots.get, bot_id).to_json()

    @router.put("/bots/{bot_id}")
    def update_bot(bot_id: str, body: BotBody):
        return _guard(agents.bots.update, bot_id, body).to_json()

    @router.delete("/bots/{bot_id}", status_code=204)
    def delete_bot(bot_id: str):
        _guard(agents.bots.delete, bot_id)

    @router.post("/bots/{bot_id}/run")
    async def run_bot(bot_id: str, project_id: Optional[str] = Query(None)):
        return _guard(agents.bots.run_now, bot_id, project_id).to_json()

    @router.post("/bots/{bot_id}/stop")
    def stop_bot(bot_id: str):
        agents.bots.stop(bot_id)
        return _guard(agents.bots.get, bot_id).to_json()

    @router.post("/bots/{bot_id}/reset")
    def reset_bot(bot_id: str):
        return _guard(agents.bots.reset_progress, bot_id).to_json()

    @router.post("/bots/{bot_id}/needs-you/{item_id}/resolve")
    def resolve_needs_you(bot_id: str, item_id: str, dismiss: bool = False):
        return _guard(agents.bots.resolve_needs_you, bot_id, item_id, dismiss).to_json()

    @router.post("/conversations/{conversation_id}/stop", status_code=204)
    def stop(conversation_id: str):
        agents.turns.stop(conversation_id)

    @router.get("/conversations/{conversation_id}/events")
    async def events(conversation_id: str):
        async def stream():
            async for event in agents.turns.events(conversation_id):
                yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    return router
