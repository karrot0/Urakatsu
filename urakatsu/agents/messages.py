"""Provider-neutral conversation records and the events a chat backend streams.

A conversation is a list of ``Message``: user text, assistant text with the tool calls it
asked for, and one tool message per call carrying the tool's JSON result. Each backend
translates this list to its own wire format, so a conversation can switch models
between turns.
"""

from __future__ import annotations

import base64
import io
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional, Union

from PIL import Image

MAX_VISION_SIDE = 1536
VISION_JPEG_QUALITY = 88
MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def flatten_rgb(image: Image.Image) -> Image.Image:
    """Converts ``image`` to RGB, compositing any alpha channel over white."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        flat = Image.new("RGB", rgba.size, (255, 255, 255))
        flat.paste(rgba, mask=rgba.getchannel("A"))
        return flat
    return image.convert("RGB")


def encode_vision_image(image: Image.Image, max_side: int = MAX_VISION_SIDE) -> tuple[bytes, int, int]:
    """Scales ``image`` to at most ``max_side`` on its longest side and encodes it as JPEG."""
    rgb = flatten_rgb(image)
    width, height = rgb.size
    longest = max(width, height)
    if longest > max_side:
        width = max(round(width * max_side / longest), 1)
        height = max(round(height * max_side / longest), 1)
        rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=VISION_JPEG_QUALITY)
    return buffer.getvalue(), rgb.width, rgb.height


def data_url_from_bytes(data: bytes, media_type: str = "image/jpeg") -> str:
    return f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}"


def decode_image_data_url(data_url: str) -> Image.Image:
    """Decodes a ``data:image/...;base64,...`` attachment into a loaded PIL image."""
    if not isinstance(data_url, str) or not data_url.startswith("data:image/") or ";base64," not in data_url:
        raise ValueError("attached images must be base64 data URLs (data:image/...;base64,...)")
    _, encoded = data_url.split(",", 1)
    if len(encoded) > MAX_ATTACHMENT_BYTES * 4 // 3 + 16:
        raise ValueError("attached image is too large (limit 25 MB)")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except ValueError as error:
        raise ValueError("attached image is not valid base64") from error
    if len(raw) > MAX_ATTACHMENT_BYTES:
        raise ValueError("attached image is too large (limit 25 MB)")
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except Exception as error:
        raise ValueError(f"could not read attached image: {error}") from error
    return image


@dataclass
class MessageImage:
    """An image attached to a user or tool message.

    ``id`` names the saved JPEG in ``ConversationStore``'s ``images`` directory (served at
    ``/api/v1/agent/images/{id}``). ``data_url`` is populated in memory right before sending to a
    backend and omitted from JSON on disk so saved transcripts stay small.
    """

    id: str = ""
    media_type: str = "image/jpeg"
    width: int = 0
    height: int = 0
    label: str = ""
    data_url: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "media_type": self.media_type,
            "width": self.width,
            "height": self.height,
            "label": self.label,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "MessageImage":
        return cls(
            id=str(data.get("id") or ""),
            media_type=str(data.get("media_type") or "image/jpeg"),
            width=int(data.get("width") or 0),
            height=int(data.get("height") or 0),
            label=str(data.get("label") or ""),
            data_url=str(data.get("data_url") or ""),
        )


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def arguments_json(self) -> str:
        return json.dumps(self.arguments, ensure_ascii=False)


@dataclass
class Message:
    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Tool messages: the call they answer.
    tool_call_id: Optional[str] = None
    name: Optional[str] = None
    # Assistant messages: the model that wrote them (``provider:model``).
    model: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    images: list[MessageImage] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["images"] = [image.to_json() for image in self.images]
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Message":
        calls = [ToolCall(**call) for call in data.get("tool_calls") or []]
        images = [MessageImage.from_json(img) for img in data.get("images") or []]
        return cls(**{**data, "tool_calls": calls, "images": images})


@dataclass
class ToolSpec:
    """A tool as the model sees it: a name, what it does, and a JSON schema for its arguments."""

    name: str
    description: str
    parameters: dict[str, Any]


# -- backend stream events -------------------------------------------------------------------------


@dataclass
class TextDelta:
    text: str


@dataclass
class ReasoningDelta:
    text: str


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: str  # JSON text, as the model wrote it


BackendEvent = Union[TextDelta, ReasoningDelta, ToolCallRequest]


def parse_arguments(text: str) -> dict[str, Any]:
    """A tool call's arguments; an empty string is no arguments, and malformed JSON is an error."""
    if not text.strip():
        return {}
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("tool arguments must be a JSON object")
    return value
