"""The models an agent can run on, and the backend for each.

Four sources, none of them a hand-written model list:
- ChatGPT: the signed-in account's models (``chatgpt.py``).
- Coding-agent subscriptions: Claude, OpenCode, GitHub Copilot, Antigravity and Muse Code, through their
  own signed-in CLIs (``cli_agents.py``); each lists the models its account offers.
- Translation providers that are LLMs: whatever their listing returns with the keys and
  endpoints set under Settings, Providers. Services that only translate (DeepL, Google
  Cloud, Caiyun) are left out, and so is a provider whose key is only in the environment
  (``configured``).
- The local translation model: the GGUF model the translation stage runs, on its own
  ``llama-server`` (loaded on first use). It shares that server with translation, so it
  has the translator's context window (``local.N_CTX`` tokens).

A model is addressed as ``provider:model``.

Listing asks every provider over the network (one to several seconds), so the last
listing is saved to ``~/.urakatsu/agents/models.json`` and answered at once. It is marked
stale after ``LISTING_TTL`` seconds, or as soon as the provider settings or the ChatGPT
sign-in change; the UI then asks for a fresh listing in the background.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel

from urakatsu.core.config import home
from urakatsu.core.stage import Stage
from urakatsu.providers.translation.remote import lm_studio, openai_compatible
from urakatsu.providers.translation.remote.base import credentials, key_ring
from urakatsu.providers.translation.remote.claude import ENV_KEY as CLAUDE_ENV
from urakatsu.providers.translation.remote.deepseek import ENV_KEY as DEEPSEEK_ENV, URL as DEEPSEEK_URL
from urakatsu.providers.translation.remote.gemini import ENV_KEY as GEMINI_ENV
from urakatsu.providers.translation.remote.grok import ENV_KEY as XAI_ENV
from urakatsu.providers.translation.remote.minimax import ENV_KEY as MINIMAX_ENV, URL as MINIMAX_URL
from urakatsu.providers.translation.remote.openai import URL as OPENAI_URL
from urakatsu.providers.translation.remote.openrouter import CHAT_URL as OPENROUTER_URL, ENV_KEY as OPENROUTER_ENV

from .backends.anthropic import AnthropicBackend
from .backends.base import AgentError, ChatBackend
from .backends.openai_chat import OpenAiChatBackend
from .cli_agents import CLI_AGENTS, CliAgentBackend, CliAgents

if TYPE_CHECKING:  # pragma: no cover
    from urakatsu.service.workspace import Workspace

    from .chatgpt import ChatGptAuth

XAI_CHAT_URL = "https://api.x.ai/v1/chat/completions"
GEMINI_CHAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
LISTING_TTL = 300.0

log = logging.getLogger(__name__)

# Chat-capable translation providers: (environment variable for the key, key required).
CHAT_PROVIDERS: dict[str, tuple[str, bool]] = {
    "openai": ("OPENAI_API_KEY", True),
    "openrouter": (OPENROUTER_ENV, True),
    "deepseek": (DEEPSEEK_ENV, True),
    "grok": (XAI_ENV, True),
    "minimax": (MINIMAX_ENV, True),
    "gemini": (GEMINI_ENV, True),
    "claude": (CLAUDE_ENV, True),
    "lm-studio": (lm_studio.ENV_KEY, False),
    "openai-compatible": (openai_compatible.ENV_KEY, False),
}

# Providers whose chat API does not accept image inputs.
_TEXT_ONLY_PROVIDERS = frozenset({"deepseek", "minimax"})


class AgentModel(BaseModel):
    id: str  # provider:model
    provider: str
    provider_name: str
    model: str
    name: str
    source: str  # chatgpt | subscription | provider | local
    vision: bool = False


def split_ref(ref: str) -> tuple[str, str]:
    provider, sep, model = ref.partition(":")
    if not sep or not provider or not model:
        raise ValueError(f"model {ref!r} is not provider:model")
    return provider, model


class ModelDirectory:
    def __init__(self, workspace: "Workspace", chatgpt: "ChatGptAuth", path: Optional[Path] = None):
        self.workspace = workspace
        self.chatgpt = chatgpt
        self.path = path or home() / "agents" / "models.json"
        self._listing: Optional[dict[str, Any]] = self._read()
        self._fetching: Optional[asyncio.Future] = None
        self.cli = CliAgents()

    async def list(self, refresh: bool = False) -> tuple[list[AgentModel], bool]:
        """The models and whether they are stale. Only a refresh, or the first listing ever, waits for the network."""
        listing = self._listing
        if refresh or listing is None:
            return await self._refresh(), False
        stale = (
            time.time() - listing["at"] > LISTING_TTL
            or listing["key"] != self._key()
            or any("vision" not in m for m in listing["models"])
        )
        return [AgentModel(**m) for m in listing["models"] if self.configured(m["provider"])], stale

    def configured(self, provider: str) -> bool:
        """Whether the picker may offer ``provider``: a provider that needs a key has one under Settings, Providers.

        A key only in the environment (``OPENROUTER_API_KEY``, ...) is left out: Settings shows that
        provider as not configured, and the picker follows Settings. Translation still reads it.
        """
        if provider in CLI_AGENTS:
            return provider in {spec.id for spec in self.cli.installed()}
        if provider not in CHAT_PROVIDERS or not CHAT_PROVIDERS[provider][1]:
            return True
        return bool(credentials(self.workspace.config.providers.get(provider, {}), "api_key", ""))

    def _key(self) -> str:
        """What the listing depends on: provider settings, the translation model, the ChatGPT sign-in."""
        config = self.workspace.config
        facts = [
            config.providers,
            config.translation.model.model_dump(mode="json"),
            self.chatgpt.signed_in(),
            sorted(spec.id for spec in self.cli.installed()),
        ]
        return hashlib.sha256(json.dumps(facts, sort_keys=True, default=str).encode()).hexdigest()

    async def _refresh(self) -> list[AgentModel]:
        # Concurrent callers share one listing.
        if self._fetching is None or self._fetching.done():
            self._fetching = asyncio.ensure_future(self._fetch())
        return await asyncio.shield(self._fetching)

    async def _fetch(self) -> list[AgentModel]:
        key = self._key()

        async def chatgpt() -> list[AgentModel]:
            if not self.chatgpt.signed_in():
                return []
            try:
                return await self.chatgpt.models()
            except Exception as error:  # a failed listing hides only ChatGPT
                self.chatgpt.last_error = str(error)
                return []

        async def subscription(provider: str) -> list[AgentModel]:
            spec = CLI_AGENTS[provider]
            try:
                listed = await self.cli.list_models(provider)
            except Exception as error:  # a CLI that is signed out or broken hides only its own models
                log.info("%s listed no models: %s", spec.name, error)
                self.cli.status[provider] = f"{error}. {spec.login}".strip()
                return []
            self.cli.status.pop(provider, None)
            return [
                AgentModel(
                    id=f"{provider}:{model}",
                    provider=provider,
                    provider_name=spec.name,
                    model=model,
                    name=name,
                    source="subscription",
                    vision=True,
                )
                for model, name in listed
            ]

        found, translation, *subscriptions = await asyncio.gather(
            chatgpt(),
            asyncio.to_thread(self.workspace.translation_models),
            *(subscription(spec.id) for spec in self.cli.installed()),
        )
        for models in subscriptions:
            found.extend(models)
        for model in translation:
            if model["provider"] in CHAT_PROVIDERS and model.get("model") and self.configured(model["provider"]):
                found.append(
                    AgentModel(
                        id=f"{model['provider']}:{model['model']}",
                        provider=model["provider"],
                        provider_name=model["provider_name"],
                        model=model["model"],
                        name=model["name"],
                        source="provider",
                        vision=bool(model.get("vision", False)),
                    )
                )
        local = self.local_model()
        if local is not None:
            found.append(local)
        self._listing = {"at": time.time(), "key": key, "models": [m.model_dump() for m in found]}
        self._write()
        return found

    def _read(self) -> Optional[dict[str, Any]]:
        try:
            listing = json.loads(self.path.read_text(encoding="utf-8"))
            return listing if {"at", "key", "models"} <= listing.keys() else None
        except (OSError, ValueError, AttributeError):
            return None

    def _write(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self._listing), encoding="utf-8")
            temporary.replace(self.path)
        except OSError as error:
            log.warning("could not save the agent model list: %s", error)

    def local_model(self) -> Optional[AgentModel]:
        selection = self.workspace.config.translation.model
        if selection.provider != "local" or not selection.model:
            return None
        from urakatsu.providers.translation.local import descriptor_for

        try:
            descriptor = descriptor_for(selection.model)
        except ValueError:
            return None
        return AgentModel(
            id=f"local:{selection.model}",
            provider="local",
            provider_name="Local",
            model=selection.model,
            name=descriptor.name,
            source="local",
            vision=descriptor.projector is not None,
        )

    def _vision_for(self, provider: str, model: str) -> bool:
        """Whether ``provider:model`` accepts images, from the last listing or the provider's default."""
        if self._listing is not None:
            for entry in self._listing.get("models") or ():
                if entry.get("provider") == provider and entry.get("model") == model and "vision" in entry:
                    return bool(entry["vision"])
        return provider not in _TEXT_ONLY_PROVIDERS

    async def backend(self, ref: str) -> ChatBackend:
        provider, model = split_ref(ref)
        if provider == "chatgpt":
            return await self.chatgpt.backend(model)
        if provider == "local":
            return await self._local(model, ref)
        if provider in CLI_AGENTS:
            if not self.configured(provider):
                spec = CLI_AGENTS[provider]
                raise ValueError(f"{spec.name} is not installed. {spec.login}")
            return CliAgentBackend(self.cli, provider, model, ref, vision=self._vision_for(provider, model))
        if provider not in CHAT_PROVIDERS:
            raise ValueError(f"{provider} cannot run an agent; choose a chat model")
        settings = self.workspace.config.providers.get(provider, {})
        env, required = CHAT_PROVIDERS[provider]
        keys = credentials(settings, "api_key", env)
        if not keys and required:
            raise ValueError(f"{provider} has no API key; add one under Settings, Providers")
        # Same rotation turn as translation: the next ready key.
        key = key_ring(provider).order(keys)[0] if keys else None
        vision = self._vision_for(provider, model)
        if provider == "claude":
            return AnthropicBackend(model, key or "", ref, vision=vision)
        url = {
            "openai": OPENAI_URL,
            "openrouter": OPENROUTER_URL,
            "deepseek": DEEPSEEK_URL,
            "grok": XAI_CHAT_URL,
            "minimax": MINIMAX_URL,
            "gemini": GEMINI_CHAT_URL,
        }.get(provider)
        if provider == "lm-studio":
            url = lm_studio.endpoint(settings.get("base_url"), "v1/chat/completions")
        elif provider == "openai-compatible":
            url = openai_compatible.endpoint(settings.get("base_url"), "chat/completions")
        assert url is not None
        return OpenAiChatBackend(provider, url, model, key, ref, vision=vision)

    async def _local(self, model: str, ref: str) -> ChatBackend:
        selection = self.workspace.config.translation.model
        if selection.provider != "local" or selection.model != model:
            raise ValueError("only the local model the translation stage uses can run the agent; select it under Settings, Translation")
        provider: Any = self.workspace.pipeline.provider(Stage.TRANSLATION)
        await provider.load()
        self.workspace.pipeline.touch()  # an agent turn uses the model too; idle unload reloads it next turn
        server = getattr(provider, "_server", None)
        if server is None:
            raise AgentError("the local model did not start")
        from urakatsu.providers.translation.local import N_CTX, descriptor_for

        vision = False
        try:
            vision = descriptor_for(model).projector is not None
        except ValueError:
            pass
        backend = OpenAiChatBackend("local", f"{server.process.base_url}/v1/chat/completions", model, None, ref, vision=vision)
        backend.context_window = N_CTX
        backend.keep_loaded = self.workspace.pipeline.in_use
        return backend


def describe(models: list[AgentModel]) -> list[dict[str, Any]]:
    return [m.model_dump() for m in models]
