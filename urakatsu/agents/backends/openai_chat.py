"""OpenAI Chat Completions with function tools, streamed.

Most hosted LLM providers and llama.cpp's ``llama-server`` speak this format, so it
backs OpenAI, OpenRouter, DeepSeek, xAI, MiniMax, Gemini (its OpenAI endpoint), LM
Studio, any OpenAI-compatible server, and the loaded local model.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Optional

from ..messages import BackendEvent, Message, MessageImage, ReasoningDelta, TextDelta, ToolCallRequest, ToolSpec
from .base import ChatBackend, sse_events

_OMITTED_IMAGE_NOTE = "[Attached image omitted: the selected model does not support vision.]"


def _tool_image_parts(images: list[MessageImage]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for image in images:
        if not image.data_url:
            continue
        if image.label:
            parts.append({"type": "text", "text": f"[Image from tool: {image.label}]"})
        parts.append({"type": "image_url", "image_url": {"url": image.data_url}})
    return parts


def wire_messages(system: str, messages: list[Message], vision: bool = True) -> list[dict[str, Any]]:
    """OpenAI Chat Completions messages.

    ``role: "tool"`` only carries text across OpenAI, xAI Grok, OpenRouter, Gemini's OpenAI
    endpoint and llama.cpp, so any images returned by a batch of tool calls follow right after
    the batch in a ``role: "user"`` message (or fold into the next user message if one
    immediately follows, keeping role alternation intact).
    """
    wire: list[dict[str, Any]] = [{"role": "system", "content": system}]
    pending_tool_images: list[MessageImage] = []

    def flush_tool_images() -> None:
        if not pending_tool_images:
            return
        if vision:
            parts = _tool_image_parts(pending_tool_images)
            if parts:
                wire.append({"role": "user", "content": parts})
        pending_tool_images.clear()

    for message in messages:
        if message.role == "user":
            parts: list[dict[str, Any]] = []
            if pending_tool_images:
                if vision:
                    parts.extend(_tool_image_parts(pending_tool_images))
                pending_tool_images.clear()
            if vision and any(img.data_url for img in message.images):
                if message.content:
                    parts.append({"type": "text", "text": message.content})
                for img in message.images:
                    if img.data_url:
                        parts.append({"type": "image_url", "image_url": {"url": img.data_url}})
                wire.append({"role": "user", "content": parts})
            elif parts:
                if message.content:
                    parts.append({"type": "text", "text": message.content})
                wire.append({"role": "user", "content": parts})
            else:
                text = message.content
                if not vision and message.images:
                    text = f"{text}\n\n{_OMITTED_IMAGE_NOTE}" if text else _OMITTED_IMAGE_NOTE
                wire.append({"role": "user", "content": text})
        elif message.role == "assistant":
            flush_tool_images()
            entry: dict[str, Any] = {"role": "assistant", "content": message.content or None}
            if message.tool_calls:
                entry["tool_calls"] = [
                    {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments_json()}}
                    for call in message.tool_calls
                ]
            wire.append(entry)
        else:
            wire.append({"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content})
            if message.images:
                pending_tool_images.extend(message.images)
    flush_tool_images()
    return wire


def wire_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}} for t in tools]


class OpenAiChatBackend(ChatBackend):
    def __init__(
        self,
        provider: str,
        url: str,
        model: str,
        api_key: Optional[str] = None,
        ref: str = "",
        extra: Optional[dict[str, Any]] = None,
        vision: bool = False,
    ):
        self.provider = provider
        self.url = url
        self.model = model
        self.api_key = api_key
        self.ref = ref or f"{provider}:{model}"
        self.extra = extra or {}
        self.vision = vision

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    async def stream(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> AsyncIterator[BackendEvent]:
        body: dict[str, Any] = {"model": self.model, "messages": wire_messages(system, messages, vision=self.vision), "stream": True, **self.extra}
        if tools:
            body["tools"] = wire_tools(tools)
        calls: dict[int, dict[str, str]] = {}
        async for _, chunk in sse_events(self.provider, self.url, headers=self.headers(), body=body, transport=self.transport):
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(reasoning, str) and reasoning:
                    yield ReasoningDelta(reasoning)
                if delta.get("content"):
                    yield TextDelta(delta["content"])
                for part in delta.get("tool_calls") or []:
                    slot = calls.setdefault(int(part.get("index", len(calls))), {"id": "", "name": "", "arguments": ""})
                    slot["id"] = part.get("id") or slot["id"]
                    function = part.get("function") or {}
                    slot["name"] += function.get("name") or ""
                    slot["arguments"] += function.get("arguments") or ""
        for index in sorted(calls):
            slot = calls[index]
            yield ToolCallRequest(slot["id"] or f"call_{index}", slot["name"], slot["arguments"])
