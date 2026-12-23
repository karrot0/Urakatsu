"""Agents that run on the user's own coding-agent subscription: Claude, OpenCode, GitHub Copilot, Antigravity,
Muse Code.

Each vendor's CLI is started as a subprocess speaking the Agent Client Protocol (ACP,
agentclientprotocol.com: JSON-RPC 2.0, one message per line over stdio), the same way Orca
runs them. The CLI signs in with its own account (``claude`` /login, ``opencode auth login``,
``copilot`` /login, ``agy`` with Google, ``muse login``), so requests are billed to that subscription and no
key is stored here.

- Claude Code has no ACP mode of its own; it runs through ``@agentclientprotocol/claude-agent-acp``
  (``claude-agent-acp`` on PATH, else ``npx -y``), which drives the signed-in ``claude``.
- OpenCode ``opencode acp``, Copilot ``copilot --acp``, Antigravity ``agy acp``, Muse Code ``muse acp``.

Models come from the CLI itself: ``session/new`` answers with ``models.availableModels`` (set
with ``session/set_model``) or a ``configOptions`` entry of category ``model`` (set with
``session/set_config_option``).

The CLI runs its own model loop, so Urakatsu's tools reach it as an MCP server (``McpServer``):
a loopback HTTP endpoint per ACP session, or for a CLI without HTTP MCP the stdio bridge in
``mcp_stdio.py``. ``CliAgentBackend`` turns each MCP ``tools/call`` into a ``ToolCallRequest``
and ends the model step there; ``session.run_turn`` runs the tool like any other, and the next
step hands the result back to the waiting MCP request and goes on reading the CLI's stream. So
transcripts, access levels, tool events and the UI behave as for the API-key backends.

The CLI's own tools (shell, file edits) are refused: every ``session/request_permission`` is
answered with a reject option, Claude's session is put in ``default`` (ask) mode, OpenCode is
told to ask for shell and edits, Muse is started with no tools but Urakatsu's, and the working
directory is an empty scratch folder.

An ACP session is kept per conversation while its messages only grow, so a follow-up sends
just the new user message; otherwise (another model, a compacted history, a restart) a new
session gets the transcript so far.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import logging
import os
import secrets
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from urakatsu.core.config import home

from .backends.base import AgentError, ChatBackend
from .messages import BackendEvent, Message, ReasoningDelta, TextDelta, ToolCallRequest, ToolSpec

log = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
REQUEST_TIMEOUT = 90.0  # initialize / session/new; a CLI may refresh its sign-in or fetch models first
LIST_TIMEOUT = 45.0
MCP_SERVER_NAME = "urakatsu"
# Where Antigravity caches the tools of each MCP server it loads (one ``<tool>.json`` per tool).
ANTIGRAVITY_MCP_CACHE = (Path.home() / ".gemini" / "antigravity-cli" / "mcp", Path.home() / ".gemini" / "antigravity" / "mcp")


def foreign_mcp_tool_names() -> set[str]:
    """Tool names of the other MCP servers Antigravity loads from the user's global config."""
    names: set[str] = set()
    for root in ANTIGRAVITY_MCP_CACHE:
        try:
            servers = [d for d in root.iterdir() if d.is_dir() and d.name != MCP_SERVER_NAME]
        except OSError:
            continue
        for server in servers:
            names.update(f.stem for f in server.glob("*.json"))
    return names
TRANSCRIPT_TOOL_LIMIT = 4000
# How long ``tools/call`` waits for the turn to run the tool before answering with an error.
TOOL_WAIT = 30 * 60.0


@dataclass(frozen=True)
class CliAgentSpec:
    id: str  # the provider half of ``provider:model``
    name: str  # shown as the picker group
    command: tuple[str, ...]
    # Tried when ``command[0]`` is not on PATH (Claude's ACP adapter through npx).
    fallback: tuple[str, ...] = ()
    # A binary that must exist for the agent to be offered (the CLI the adapter drives).
    requires: Optional[str] = None
    login: str = ""
    env: dict[str, str] = field(default_factory=dict)
    # Model ids that only alias another listed model.
    hidden_models: frozenset[str] = frozenset()
    # The permission mode a session is put in, when the CLI offers it. Claude's ``default`` asks
    # before its own tools, which are then refused.
    mode: str = "default"


CLI_AGENTS: dict[str, CliAgentSpec] = {
    spec.id: spec
    for spec in (
        CliAgentSpec(
            "claude-code",
            "Claude (subscription)",
            ("claude-agent-acp",),
            fallback=("npx", "-y", "@agentclientprotocol/claude-agent-acp"),
            requires="claude",
            login="Run `claude` in a terminal and sign in with /login.",
            hidden_models=frozenset({"default"}),
        ),
        CliAgentSpec(
            "opencode",
            "OpenCode",
            ("opencode", "acp"),
            login="Run `opencode auth login` in a terminal.",
            # Ask (and so be refused) before shell commands and edits; reading stays allowed.
            env={"OPENCODE_PERMISSION": json.dumps({"bash": "ask", "edit": "ask", "webfetch": "allow"})},
        ),
        CliAgentSpec(
            "copilot",
            "GitHub Copilot",
            ("copilot", "--acp"),
            login="Install the GitHub Copilot CLI, run `copilot` and sign in with /login.",
        ),
        CliAgentSpec(
            "antigravity",
            "Antigravity",
            ("agy", "acp"),
            login="Run `agy` in a terminal and sign in with Google.",
        ),
        CliAgentSpec(
            "muse",
            "Muse Code",
            (
                "muse",
                "acp",
                "--disable-shell",
                "--disable-write",
                "--disable-request-user-input",
                # Muse starts a session's MCP servers only in a trusted workspace; this one is the empty scratch folder.
                "--trust-workspace",
                "-c",
                f'run.toolset=["mcp__{MCP_SERVER_NAME}__*"]',
            ),
            login="Install Meta's Muse Code CLI and run `muse login` in a terminal.",
            # The toolset leaves Muse only Urakatsu's tools, which run under the turn's access level. In the
            # asking modes Muse's own reviewer model judges each call and can refuse it without asking here.
            mode="allowAll",
        ),
    )
}


def resolve_command(spec: CliAgentSpec) -> Optional[list[str]]:
    """The command line to start ``spec``, or ``None`` when its CLI is not installed."""
    if spec.requires and shutil.which(spec.requires) is None:
        return None
    if shutil.which(spec.command[0]):
        return list(spec.command)
    if spec.fallback and shutil.which(spec.fallback[0]):
        return list(spec.fallback)
    return None


def scratch_dir() -> Path:
    """The empty folder the CLIs run in, so their own file tools find nothing to change."""
    path = home() / "agents" / "cli-workspace"
    path.mkdir(parents=True, exist_ok=True)
    return path


# -- ACP connection -----------------------------------------------------------------------------


class AcpError(AgentError):
    def __init__(self, message: str, code: Optional[int] = None, transient: bool = False):
        super().__init__(message, transient=transient)
        self.code = code


class AcpConnection:
    """One running CLI in ACP mode: requests out, responses, notifications and its own requests in."""

    def __init__(self, spec: CliAgentSpec, command: list[str]):
        self.spec = spec
        self.command = command
        self.process: Optional[asyncio.subprocess.Process] = None
        self.capabilities: dict[str, Any] = {}
        self._ids = itertools.count(1)
        self._pending: dict[int, asyncio.Future] = {}
        self._sessions: dict[str, "AcpSession"] = {}
        self._reader: Optional[asyncio.Task] = None
        self._stderr: Optional[asyncio.Task] = None
        self._stderr_tail: list[str] = []
        self._write_lock = asyncio.Lock()

    @property
    def alive(self) -> bool:
        return self.process is not None and self.process.returncode is None

    async def start(self) -> None:
        env = {**os.environ, **self.spec.env}
        try:
            self.process = await asyncio.create_subprocess_exec(
                *self.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(scratch_dir()),
                env=env,
                limit=64 * 1024 * 1024,
            )
        except OSError as error:
            raise AcpError(f"{self.spec.name} could not start: {error}") from error
        self._reader = asyncio.ensure_future(self._read())
        self._stderr = asyncio.ensure_future(self._drain_stderr())
        result = await self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False},
                "clientInfo": {"name": "urakatsu", "title": "Urakatsu"},
            },
            timeout=REQUEST_TIMEOUT,
        )
        self.capabilities = result.get("agentCapabilities") or {}

    def supports_http_mcp(self) -> bool:
        return bool((self.capabilities.get("mcpCapabilities") or {}).get("http"))

    def supports_images(self) -> bool:
        return bool((self.capabilities.get("promptCapabilities") or {}).get("image"))

    def can_close_sessions(self) -> bool:
        return "close" in (self.capabilities.get("sessionCapabilities") or {})

    async def request(self, method: str, params: dict[str, Any], timeout: Optional[float] = None) -> dict[str, Any]:
        if not self.alive:
            raise AcpError(f"{self.spec.name} is not running{self._stderr_hint()}", transient=True)
        request_id = next(self._ids)
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            await self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
            return await asyncio.wait_for(future, timeout) if timeout else await future
        except asyncio.TimeoutError as error:
            raise AcpError(f"{self.spec.name} did not answer {method} in {timeout:.0f} seconds", transient=True) from error
        finally:
            self._pending.pop(request_id, None)

    async def notify(self, method: str, params: dict[str, Any]) -> None:
        if self.alive:
            await self._send({"jsonrpc": "2.0", "method": method, "params": params})

    async def _send(self, message: dict[str, Any]) -> None:
        assert self.process is not None and self.process.stdin is not None
        data = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            try:
                self.process.stdin.write(data)
                await self.process.stdin.drain()
            except (ConnectionError, RuntimeError) as error:
                raise AcpError(f"{self.spec.name} stopped{self._stderr_hint()}", transient=True) from error

    def attach(self, session: "AcpSession") -> None:
        self._sessions[session.id] = session

    def detach(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    async def _read(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        try:
            while True:
                line = await self.process.stdout.readline()
                if not line:
                    break
                try:
                    message = json.loads(line)
                except ValueError:
                    continue  # a CLI's stray log line
                if not isinstance(message, dict):
                    continue
                if "method" in message:
                    if "id" in message:
                        asyncio.ensure_future(self._answer(message))
                    else:
                        self._notification(message)
                elif "id" in message:
                    future = self._pending.get(message["id"])
                    if future is None or future.done():
                        continue
                    if "error" in message:
                        error = message["error"] or {}
                        detail = error.get("message") or "request failed"
                        data = error.get("data")
                        if isinstance(data, (str, dict)) and data:
                            detail = f"{detail}: {data if isinstance(data, str) else json.dumps(data)[:300]}"
                        future.set_exception(AcpError(f"{self.spec.name}: {detail}", code=error.get("code")))
                    else:
                        future.set_result(message.get("result") or {})
        finally:
            failure = AcpError(f"{self.spec.name} stopped{self._stderr_hint()}", transient=True)
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(failure)
            for session in list(self._sessions.values()):
                session.fail(failure)

    async def _drain_stderr(self) -> None:
        assert self.process is not None and self.process.stderr is not None
        while True:
            line = await self.process.stderr.readline()
            if not line:
                return
            self._stderr_tail = (self._stderr_tail + [line.decode("utf-8", "replace").rstrip()])[-20:]

    def _stderr_hint(self) -> str:
        tail = [line for line in self._stderr_tail if line.strip()]
        return f" ({tail[-1][:300]})" if tail else ""

    def _notification(self, message: dict[str, Any]) -> None:
        if message.get("method") != "session/update":
            return
        params = message.get("params") or {}
        session = self._sessions.get(params.get("sessionId", ""))
        if session is not None:
            session.update(params.get("update") or {})

    async def _answer(self, message: dict[str, Any]) -> None:
        """The CLI's own requests. A permission to call one of Urakatsu's tools is given once (the tool
        then runs under the turn's access level); every other permission is refused, and this client
        offers no files or terminals."""
        method = message.get("method")
        params = message.get("params") or {}
        if method == "session/request_permission":
            options = params.get("options") or []
            tool_call = params.get("toolCall") or {}
            session = self._sessions.get(params.get("sessionId", ""))
            own = session is not None and session.owns(tool_call)
            prefix = "allow" if own else "reject"
            choice = next((o for o in options if o.get("kind") == f"{prefix}_once"), None) or next(
                (o for o in options if str(o.get("kind", "")).startswith(prefix)), None
            )
            outcome = {"outcome": "selected", "optionId": choice["optionId"]} if choice else {"outcome": "cancelled"}
            if session is not None and not own:
                log.info("refused ACP permission: %s", json.dumps(tool_call, default=str)[:2000])
                session.update({"sessionUpdate": "_refused", "title": tool_call.get("title") or "a tool"})
            reply: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"], "result": {"outcome": outcome}}
        else:
            reply = {"jsonrpc": "2.0", "id": message["id"], "error": {"code": -32601, "message": f"{method} is not offered by Urakatsu"}}
        try:
            await self._send(reply)
        except AcpError:
            pass

    async def close(self) -> None:
        process = self.process
        if process is None:
            return
        if process.returncode is None:
            try:
                process.terminate()
                await asyncio.wait_for(process.wait(), 5)
            except (ProcessLookupError, asyncio.TimeoutError):
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
        for task in (self._reader, self._stderr):
            if task is not None:
                task.cancel()


# -- MCP server ---------------------------------------------------------------------------------


@dataclass
class PendingCall:
    id: str
    name: str
    arguments: dict[str, Any]
    future: asyncio.Future


class McpServer:
    """A loopback MCP server (streamable HTTP, JSON responses only) for the ACP sessions' tools.

    Each session has its own path, ``/mcp/<token>``; the token is random, so another local
    program cannot call into a conversation it does not know."""

    def __init__(self) -> None:
        self._server: Optional[asyncio.AbstractServer] = None
        self.port = 0
        self._sessions: dict[str, "AcpSession"] = {}

    async def start(self) -> None:
        if self._server is not None:
            return
        self._server = await asyncio.start_server(self._client, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]

    def register(self, session: "AcpSession") -> str:
        token = secrets.token_urlsafe(24)
        self._sessions[token] = session
        return f"http://127.0.0.1:{self.port}/mcp/{token}"

    def unregister(self, session: "AcpSession") -> None:
        for token, known in list(self._sessions.items()):
            if known is session:
                del self._sessions[token]

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server = None

    async def _client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                request_line = await reader.readline()
                if not request_line:
                    return
                method, path, *_ = request_line.decode("latin-1").split(" ") + ["", ""]
                headers: dict[str, str] = {}
                while True:
                    line = await reader.readline()
                    if line in (b"\r\n", b"\n", b""):
                        break
                    name, _, value = line.decode("latin-1").partition(":")
                    headers[name.strip().lower()] = value.strip()
                length = int(headers.get("content-length") or 0)
                body = await reader.readexactly(length) if length else b""
                status, payload = await self._handle(method, path, body)
                data = json.dumps(payload).encode("utf-8") if payload is not None else b""
                head = [f"HTTP/1.1 {status}", f"Content-Length: {len(data)}", "Connection: keep-alive"]
                if payload is not None:
                    head.append("Content-Type: application/json")
                writer.write(("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + data)
                await writer.drain()
                if headers.get("connection", "").lower() == "close":
                    return
        except (ConnectionError, asyncio.IncompleteReadError, ValueError):
            return
        finally:
            writer.close()

    async def _handle(self, method: str, path: str, body: bytes) -> tuple[str, Any]:
        token = path.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
        session = self._sessions.get(token) if path.startswith("/mcp/") else None
        if session is None:
            return "404 Not Found", {"error": "unknown session"}
        if method == "DELETE":
            return "200 OK", None
        if method != "POST":
            return "405 Method Not Allowed", None  # no server-initiated stream
        try:
            message = json.loads(body or b"null")
        except ValueError:
            return "400 Bad Request", {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        if isinstance(message, list):
            replies = [r for r in [await session.mcp(m) for m in message] if r is not None]
            return ("200 OK", replies) if replies else ("202 Accepted", None)
        reply = await session.mcp(message)
        return ("200 OK", reply) if reply is not None else ("202 Accepted", None)


# -- sessions -----------------------------------------------------------------------------------


def _fingerprint(messages: list[Message]) -> str:
    digest = hashlib.sha256()
    for message in messages:
        digest.update(f"{message.role}\x00{message.created_at}\x00{message.content}\x00{message.tool_call_id}\x01".encode())
    return digest.hexdigest()


def _transcript(messages: list[Message]) -> str:
    lines: list[str] = []
    for message in messages:
        if message.role == "user":
            lines.append(f"User: {message.content}")
        elif message.role == "assistant":
            if message.content:
                lines.append(f"Assistant: {message.content}")
            for call in message.tool_calls:
                lines.append(f"Assistant called {call.name}({call.arguments_json()})")
        else:
            result = message.content
            if len(result) > TRANSCRIPT_TOOL_LIMIT:
                result = result[:TRANSCRIPT_TOOL_LIMIT] + "…"
            lines.append(f"Result of {message.name}: {result}")
    return "\n\n".join(lines)


def _image_block(data_url: str) -> Optional[dict[str, Any]]:
    if not data_url.startswith("data:") or ";base64," not in data_url:
        return None
    head, data = data_url.split(",", 1)
    return {"type": "image", "mimeType": head[5:].split(";", 1)[0], "data": data}


class AcpSession:
    """One ACP session: the prompt in flight, its event queue, and the MCP calls it waits on."""

    def __init__(self, connection: AcpConnection, session_id: str, model: str, tools_server: McpServer):
        self.connection = connection
        self.id = session_id
        self.model = model
        self.server = tools_server
        self.tools: list[ToolSpec] = []
        self.queue: asyncio.Queue = asyncio.Queue()
        self.prompt_task: Optional[asyncio.Task] = None
        self.waiting: dict[str, PendingCall] = {}
        self.fingerprint = ""  # of the messages the CLI has seen when the last turn ended
        self.closed = False
        self._call_ids = itertools.count(1)

    @property
    def busy(self) -> bool:
        return self.prompt_task is not None and not self.prompt_task.done()

    def update(self, update: dict[str, Any]) -> None:
        kind = update.get("sessionUpdate")
        content = update.get("content") or {}
        if kind == "agent_message_chunk" and content.get("type") == "text":
            self.queue.put_nowait(("text", content.get("text", "")))
        elif kind == "agent_thought_chunk" and content.get("type") == "text":
            self.queue.put_nowait(("thought", content.get("text", "")))
        elif kind == "_refused":
            self.queue.put_nowait(("thought", f"\n(Urakatsu refused the agent's own tool: {update.get('title')})\n"))

    def owns(self, tool_call: dict[str, Any]) -> bool:
        """Whether a permission request is for one of this session's Urakatsu tools.

        Claude names them ``mcp__urakatsu__<tool>`` (and says the server in ``_meta``), Antigravity
        ``Run mcp_urakatsu_<tool>`` or, without the server, ``MCP Tool <tool>``; others
        ``urakatsu: <tool>``. Antigravity also loads the user's global MCP servers, so a bare
        ``MCP Tool`` title counts only when no other server has a tool of that name."""
        names = {spec.name for spec in self.tools}
        server = (((tool_call.get("_meta") or {}).get("claudeCode") or {}).get("mcpServer") or {}).get("name")
        candidates = [str(tool_call.get("name") or ""), str(tool_call.get("title") or "")]
        for text in candidates:
            for prefix in (
                f"mcp__{MCP_SERVER_NAME}__",
                f"mcp_{MCP_SERVER_NAME}_",
                f"{MCP_SERVER_NAME}: ",
                f"Run mcp_{MCP_SERVER_NAME}_",
            ):
                if text.startswith(prefix) and text[len(prefix):].strip() in names:
                    return True
            bare = text[len("MCP Tool "):].strip() if text.startswith("MCP Tool ") else ""
            if bare in names and bare not in foreign_mcp_tool_names():
                return True
        return server == MCP_SERVER_NAME and any(text.rsplit("__", 1)[-1] in names for text in candidates)

    def fail(self, error: BaseException) -> None:
        self.closed = True
        self.queue.put_nowait(("error", error))
        for call in self.waiting.values():
            if not call.future.done():
                call.future.set_exception(error)

    async def mcp(self, message: Any) -> Optional[dict[str, Any]]:
        """One MCP JSON-RPC message from the CLI; ``None`` for notifications."""
        if not isinstance(message, dict) or "method" not in message:
            return None
        method = message["method"]
        request_id = message.get("id")
        if request_id is None:
            return None
        params = message.get("params") or {}
        if method == "initialize":
            result: dict[str, Any] = {
                "protocolVersion": params.get("protocolVersion") or "2025-06-18",
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": MCP_SERVER_NAME, "title": "Urakatsu", "version": "1"},
                "instructions": "Urakatsu's tools for the open project: pages, text blocks, pipeline stages.",
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {
                "tools": [
                    {"name": spec.name, "description": spec.description, "inputSchema": spec.parameters or {"type": "object"}}
                    for spec in self.tools
                ]
            }
        elif method == "tools/call":
            result = await self._call(str(params.get("name") or ""), params.get("arguments") or {})
        else:
            return {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": f"{method} is not supported"}}
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    async def _call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not any(spec.name == name for spec in self.tools):
            return {"content": [{"type": "text", "text": f"unknown tool {name}"}], "isError": True}
        call = PendingCall(f"acp_{self.id[-8:]}_{next(self._call_ids)}", name, arguments, asyncio.get_running_loop().create_future())
        self.waiting[call.id] = call
        self.queue.put_nowait(("tool", call))
        try:
            content = await asyncio.wait_for(asyncio.shield(call.future), TOOL_WAIT)
        except asyncio.TimeoutError:
            content = {"content": [{"type": "text", "text": "the tool did not run (the turn ended)"}], "isError": True}
        except Exception as error:
            content = {"content": [{"type": "text", "text": f"the tool did not run: {error}"}], "isError": True}
        finally:
            self.waiting.pop(call.id, None)
        return content

    def answer(self, message: Message) -> bool:
        """Hands a tool message's result to the MCP request waiting for it."""
        call = self.waiting.get(message.tool_call_id or "")
        if call is None or call.future.done():
            return False
        blocks: list[dict[str, Any]] = [{"type": "text", "text": message.content}]
        for image in message.images:
            block = _image_block(image.data_url)
            if block is not None:
                blocks.append(block)
        error = False
        try:
            error = isinstance(json.loads(message.content), dict) and "error" in json.loads(message.content)
        except ValueError:
            pass
        call.future.set_result({"content": blocks, "isError": error})
        return True

    def cancel_waiting(self, reason: str) -> None:
        for call in list(self.waiting.values()):
            if not call.future.done():
                call.future.set_result({"content": [{"type": "text", "text": reason}], "isError": True})

    def prompt(self, blocks: list[dict[str, Any]]) -> None:
        # Leftovers of an earlier turn do not belong to this one.
        while not self.queue.empty():
            self.queue.get_nowait()

        async def run() -> None:
            try:
                result = await self.connection.request("session/prompt", {"sessionId": self.id, "prompt": blocks})
                self.queue.put_nowait(("done", result.get("stopReason") or "end_turn"))
            except asyncio.CancelledError:
                raise
            except Exception as error:  # reaches the turn as the step's failure
                self.queue.put_nowait(("error", error))

        self.prompt_task = asyncio.ensure_future(run())

    async def cancel(self) -> None:
        self.cancel_waiting("stopped by the user")
        try:
            await self.connection.notify("session/cancel", {"sessionId": self.id})
        except AcpError:
            pass

    async def close(self) -> None:
        self.closed = True
        self.server.unregister(self)
        self.connection.detach(self.id)
        if self.connection.can_close_sessions():
            try:
                await self.connection.request("session/close", {"sessionId": self.id}, timeout=10)
            except AgentError:
                pass


def _model_option(result: dict[str, Any]) -> Optional[dict[str, Any]]:
    for option in result.get("configOptions") or ():
        if option.get("category") == "model" or option.get("id") == "model":
            return option
    return None


def listed_models(result: dict[str, Any]) -> list[tuple[str, str]]:
    """``(id, name)`` of the models a ``session/new`` answer offers."""
    models = result.get("models") or {}
    found = [(m["modelId"], m.get("name") or m["modelId"]) for m in models.get("availableModels") or () if m.get("modelId")]
    if found:
        return found
    option = _model_option(result)
    if option is None:
        return []
    choices: list[dict[str, Any]] = []
    for entry in option.get("options") or ():
        choices.extend(entry.get("options") or () if "options" in entry and "value" not in entry else [entry])
    return [(c["value"], c.get("name") or c["value"]) for c in choices if c.get("value")]


class CliAgents:
    """The running CLIs (one process per vendor, started on first use) and their sessions."""

    def __init__(self) -> None:
        self._connections: dict[str, AcpConnection] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._sessions: dict[str, AcpSession] = {}  # conversation fingerprint key -> session
        self.server = McpServer()
        self.status: dict[str, str] = {}  # provider -> why it lists no models

    def installed(self) -> list[CliAgentSpec]:
        return [spec for spec in CLI_AGENTS.values() if resolve_command(spec) is not None]

    async def connection(self, provider: str) -> AcpConnection:
        spec = CLI_AGENTS[provider]
        lock = self._locks.setdefault(provider, asyncio.Lock())
        async with lock:
            known = self._connections.get(provider)
            if known is not None and known.alive:
                return known
            command = resolve_command(spec)
            if command is None:
                raise AgentError(f"{spec.name} is not installed. {spec.login}")
            connection = AcpConnection(spec, command)
            try:
                await connection.start()
            except BaseException:
                await connection.close()
                raise
            self._connections[provider] = connection
            return connection

    async def _new_session(
        self, connection: AcpConnection, mcp: bool, tools: Optional[list[ToolSpec]] = None
    ) -> tuple[dict[str, Any], Optional[AcpSession]]:
        params: dict[str, Any] = {"cwd": str(scratch_dir()), "mcpServers": []}
        session: Optional[AcpSession] = None
        if not mcp:
            result = await connection.request("session/new", params, timeout=LIST_TIMEOUT)
            return result, None
        await self.server.start()
        # The session id is only known after session/new, so the URL is registered on a placeholder first.
        session = AcpSession(connection, "", "", self.server)
        # The CLI lists the tools while it starts the session, so they must be in place first.
        session.tools = list(tools or [])
        url = self.server.register(session)
        if connection.supports_http_mcp():
            params["mcpServers"] = [{"type": "http", "name": MCP_SERVER_NAME, "url": url, "headers": []}]
        else:
            bridge = [sys.executable, "-m", "urakatsu.agents.mcp_stdio", url]
            params["mcpServers"] = [{"name": MCP_SERVER_NAME, "command": bridge[0], "args": bridge[1:], "env": []}]
        try:
            result = await connection.request("session/new", params, timeout=REQUEST_TIMEOUT)
        except BaseException:
            self.server.unregister(session)
            raise
        session.id = result.get("sessionId") or ""
        connection.attach(session)
        return result, session

    async def list_models(self, provider: str) -> list[tuple[str, str]]:
        """The models the signed-in CLI offers; raises when it is missing or signed out."""
        connection = await self.connection(provider)
        result, _ = await self._new_session(connection, mcp=False)
        session_id = result.get("sessionId")
        if session_id and connection.can_close_sessions():
            try:
                await connection.request("session/close", {"sessionId": session_id}, timeout=10)
            except AgentError:
                pass
        hidden = CLI_AGENTS[provider].hidden_models
        return [(model, name) for model, name in listed_models(result) if model not in hidden]

    async def session(self, provider: str, model: str, key: str, tools: list[ToolSpec]) -> tuple[AcpSession, bool]:
        """The conversation's session on ``provider:model`` and whether it is new.

        A CLI reads the tool list once, so a turn with other tools (another access level) gets a new session."""
        known = self._sessions.get(key)
        if (
            known is not None
            and not known.closed
            and known.connection.alive
            and known.model == f"{provider}:{model}"
            and [t.name for t in known.tools] == [t.name for t in tools]
        ):
            return known, False
        if known is not None:
            self._sessions.pop(key, None)
            await known.close()
        connection = await self.connection(provider)
        result, session = await self._new_session(connection, mcp=True, tools=tools)
        assert session is not None
        session.model = f"{provider}:{model}"
        option = _model_option(result)
        if result.get("models"):
            await connection.request("session/set_model", {"sessionId": session.id, "modelId": model}, timeout=REQUEST_TIMEOUT)
        elif option is not None:
            await connection.request(
                "session/set_config_option",
                {"sessionId": session.id, "configId": option.get("id", "model"), "value": model},
                timeout=REQUEST_TIMEOUT,
            )
        modes = [m.get("id") for m in (result.get("modes") or {}).get("availableModes") or ()]
        mode = CLI_AGENTS[provider].mode
        if mode in modes:
            try:
                await connection.request("session/set_mode", {"sessionId": session.id, "modeId": mode}, timeout=REQUEST_TIMEOUT)
            except AgentError as error:
                log.info("%s kept its permission mode: %s", provider, error)
        self._sessions[key] = session
        return session, True

    async def close(self) -> None:
        for session in list(self._sessions.values()):
            session.closed = True
        self._sessions.clear()
        for connection in list(self._connections.values()):
            await connection.close()
        self._connections.clear()
        await self.server.close()


INSTRUCTIONS_PREAMBLE = (
    "You are running inside Urakatsu, a manga translation app, as its assistant. Work only through "
    f"the tools of the `{MCP_SERVER_NAME}` MCP server: this session has no files, shell or web of "
    "its own to use, and requests for them are refused. Follow these instructions from Urakatsu:"
)


class CliAgentBackend(ChatBackend):
    """A model step on a CLI agent: its text until it calls one of Urakatsu's tools or ends the turn."""

    def __init__(self, agents: CliAgents, provider: str, model: str, ref: str, vision: bool = True):
        self.agents = agents
        self.provider = provider
        self.model = model
        self.ref = ref
        self.vision = vision
        self._session: Optional[AcpSession] = None

    async def stream(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> AsyncIterator[BackendEvent]:
        session = self._session
        if session is not None and session.busy and session.waiting:
            # A step after tool calls: hand their results back to the CLI, which goes on.
            session.tools = tools
            for message in messages:
                if message.role == "tool":
                    session.answer(message)
            session.cancel_waiting("the tool was not run")
        else:
            await self._start(system, messages, tools)
            session = self._session
        assert session is not None
        try:
            async for event in self._events(session, messages):
                yield event
        except asyncio.CancelledError:
            await session.cancel()
            raise

    async def _start(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> None:
        last_user = max((i for i, m in enumerate(messages) if m.role == "user"), default=None)
        if last_user is None:
            raise AgentError("there is no user message to send")
        key = f"{self.provider}:{messages[0].created_at}:{messages[0].content[:200]}"
        session, new = await self.agents.session(self.provider, self.model, key, tools)
        if session.busy:  # a turn that ended while the CLI was still working
            await session.cancel()
            await asyncio.wait([session.prompt_task], timeout=10)  # type: ignore[list-item]
        self._session = session
        session.tools = tools
        earlier, user = messages[:last_user], messages[last_user]
        seen = earlier[:-1] if earlier and earlier[-1].role == "assistant" else earlier
        if new or session.fingerprint != _fingerprint(seen):
            text = f"{INSTRUCTIONS_PREAMBLE}\n\n<instructions>\n{system}\n</instructions>\n\n"
            if earlier:
                text += f"<conversation_so_far>\n{_transcript(earlier)}\n</conversation_so_far>\n\n"
            text += f"User: {user.content}"
        else:
            text = user.content
        blocks: list[dict[str, Any]] = [{"type": "text", "text": text}]
        if session.connection.supports_images():
            for image in user.images:
                block = _image_block(image.data_url)
                if block is not None:
                    blocks.append(block)
        session.fingerprint = ""
        session.prompt(blocks)

    async def _events(self, session: AcpSession, messages: list[Message]) -> AsyncIterator[BackendEvent]:
        while True:
            kind, value = await session.queue.get()
            if kind == "text":
                yield TextDelta(value)
            elif kind == "thought":
                yield ReasoningDelta(value)
            elif kind == "tool":
                yield ToolCallRequest(value.id, value.name, json.dumps(value.arguments, ensure_ascii=False))
                # Calls the CLI made at the same time join this step.
                await asyncio.sleep(0.05)
                while not session.queue.empty() and session.queue._queue[0][0] == "tool":  # type: ignore[attr-defined]
                    _, call = session.queue.get_nowait()
                    yield ToolCallRequest(call.id, call.name, json.dumps(call.arguments, ensure_ascii=False))
                return
            elif kind == "done":
                if value == "refusal":
                    raise AgentError(f"{CLI_AGENTS[self.provider].name} refused to answer")
                # What the CLI has seen; the loop appends its final reply, which the next turn leaves out.
                session.fingerprint = _fingerprint(messages)
                return
            elif kind == "error":
                raise value if isinstance(value, BaseException) else AgentError(str(value))
