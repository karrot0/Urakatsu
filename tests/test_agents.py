"""Agents: the tool loop, Urakatsu's tools, the wire formats, ChatGPT sign-in, and the routes."""

import asyncio
import base64
import io
import json
import time
import types
from contextlib import contextmanager

import httpx
import pytest
from PIL import Image

from urakatsu.agents import AgentService, get_agent
from urakatsu.agents.backends.anthropic import AnthropicBackend
from urakatsu.agents.backends.base import AgentError, ChatBackend, failure_kind
from urakatsu.agents.backends.openai_chat import OpenAiChatBackend
from urakatsu.agents.chatgpt import CLIENT_ID, ChatGptAuth, ChatGptBackend, authorize_url, jwt_claims, pkce_pair
from urakatsu.agents.image_edit import Box, ChatGptImageEditor, ImageEditor, edit_region, pad_to, plan_window
from urakatsu.agents.commands import parse as parse_command
from urakatsu.agents.compaction import DEFAULT_CONTEXT_WINDOW, OMITTED, ContextBudget, estimate_tokens, fit
from urakatsu.agents.messages import Message, TextDelta, ToolCall, ToolCallRequest, ToolSpec
from urakatsu.agents.models import ModelDirectory
from urakatsu.agents.session import ConversationStore, Turns
from urakatsu.agents.tools import ToolContext
from urakatsu.core.registry import registry
from urakatsu.pipeline import Pipeline
from urakatsu.providers.translation.errors import ApiError, QuotaExceeded
from urakatsu.runtimes import RuntimeManager
from urakatsu.service.app import build_app
from urakatsu.service.servicer import UrakatsuServicer
from urakatsu.service.workspace import Workspace

from fakes import FakeDetector, FakeInpainter, FakeOcr, FakeTranslator, fake_config, fake_processors, page_png


@pytest.fixture
def workspace(isolated_home):
    fakes = (FakeDetector, FakeOcr, FakeTranslator, FakeInpainter)
    registry.discover()
    for cls in fakes:
        registry.add(cls)
    ws = Workspace(device="cpu")
    config = fake_config()
    ws.pipeline = Pipeline(config, RuntimeManager("cpu"), registry, fake_processors())
    ws.set_config(config)
    yield ws
    for cls in fakes:
        registry.remove(cls.stage, cls.id)


@pytest.fixture
def project(workspace):
    project = workspace.create_project("chat").id
    page = workspace.add_page(project, "p.png", page_png()).id
    for bounds in ({"x": 10, "y": 10, "width": 40, "height": 20}, {"x": 60, "y": 60, "width": 40, "height": 20}):
        workspace.create_text_block(project, page, bounds)
    return project, page


class ScriptedBackend(ChatBackend):
    """Plays back one list of events per model step and records what it was sent."""

    def __init__(self, steps, ref="test:model"):
        self.steps = list(steps)
        self.ref = ref
        self.seen = []

    async def stream(self, system, messages, tools):
        self.seen.append((system, [m.to_json() for m in messages], [t.name for t in tools]))
        step = self.steps.pop(0)
        if callable(step):
            step = await step()
        for event in step:
            yield event


def call(name, arguments, id="c1"):
    return ToolCallRequest(id, name, json.dumps(arguments))


async def run(agents, text, backend, project=None, page=None, conversation=None):
    async def resolve(ref):
        return backend

    agents.models.backend = resolve
    conversation_id = await agents.send(conversation, text, backend.ref, project_id=project, page_id=page)
    events = [event async for event in agents.turns.events(conversation_id)]
    return conversation_id, events


# -- loop and tools -------------------------------------------------------------------------------


async def test_turn_reads_then_edits_then_answers(workspace, project):
    project_id, page_id = project
    agents = AgentService(workspace)
    first = workspace.page(project_id, page_id).blocks[0].layer_id
    backend = ScriptedBackend(
        [
            [TextDelta("Looking. "), call("get_page", {})],
            [call("edit_text_blocks", {"edits": [{"layer_id": first, "translation": "Hello!"}]}, "c2")],
            [TextDelta("Done.")],
        ]
    )
    conversation_id, events = await run(agents, "Translate the first bubble", backend, project_id, page_id)

    assert [e["type"] for e in events if e["type"] in ("tool_call", "tool_result", "done")] == [
        "tool_call", "tool_result", "tool_call", "tool_result", "done"
    ]  # fmt: skip
    results = [e for e in events if e["type"] == "tool_result"]
    assert results[0]["ok"] and json.loads(results[0]["result"])["blocks"][0]["layer_id"] == first
    assert results[1]["changed"] == ["project"]
    assert events[-1] == {"type": "done", "status": "done"}

    block = workspace.page(project_id, page_id).blocks[0]
    assert block.translation == "Hello!" and block.translation_origin == "user"

    saved = agents.conversation(conversation_id)
    assert saved["title"] == "Translate the first bubble" and not saved["running"]
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert saved["messages"][-1]["content"] == "Done." and saved["messages"][-1]["model"] == "test:model"
    # The instructions name the open project and page.
    assert page_id in backend.seen[0][0] and "edit_text_blocks" in backend.seen[0][2]


async def test_a_turn_keeps_its_local_model_loaded_to_the_end(workspace, project):
    project_id, page_id = project
    agents = AgentService(workspace)
    order = []

    @contextmanager
    def keep_loaded():
        order.append("held")
        yield
        order.append("let go")

    async def step():
        order.append("model step")
        return [TextDelta("Hi.")]

    backend = ScriptedBackend([step])
    backend.keep_loaded = keep_loaded
    await run(agents, "hello", backend, project_id, page_id)
    assert order == ["held", "model step", "let go"]


async def test_tool_errors_go_back_to_the_model(workspace, project):
    project_id, page_id = project
    agents = AgentService(workspace)
    backend = ScriptedBackend([[call("get_page", {"page_id": "nope"}), call("no_such_tool", {}, "c2")], [TextDelta("Sorry.")]])
    conversation_id, events = await run(agents, "hi", backend, project_id, page_id)
    results = [e for e in events if e["type"] == "tool_result"]
    assert [r["ok"] for r in results] == [False, False]
    assert "unknown tool" in json.loads(results[1]["result"])["error"]
    assert events[-1]["status"] == "done"


async def test_malformed_arguments_are_reported(workspace, project):
    project_id, page_id = project
    agents = AgentService(workspace)
    backend = ScriptedBackend([[ToolCallRequest("c1", "get_page", "{oops")], [TextDelta("ok")]])
    _, events = await run(agents, "hi", backend, project_id, page_id)
    [result] = [e for e in events if e["type"] == "tool_result"]
    assert not result["ok"] and "not valid JSON" in result["result"]


async def test_run_pipeline_tool_waits_and_streams_progress(workspace, project):
    project_id, page_id = project
    agents = AgentService(workspace)
    backend = ScriptedBackend([[call("run_pipeline", {"mode": "full", "scope": "page"})], [TextDelta("Ran it.")]])
    _, events = await run(agents, "run it", backend, project_id, page_id)
    [result] = [e for e in events if e["type"] == "tool_result"]
    assert json.loads(result["result"])["status"] == "completed"
    assert any(e["type"] == "progress" for e in events)


async def test_stop_keeps_the_transcript_valid(workspace, project):
    project_id, page_id = project
    agents = AgentService(workspace)
    gate = asyncio.Event()

    async def hang():
        await gate.wait()
        return []

    backend = ScriptedBackend([[call("get_page", {})], hang])

    async def resolve(ref):
        return backend

    agents.models.backend = resolve
    conversation_id = await agents.send(None, "hi", backend.ref, project_id=project_id, page_id=page_id)
    for _ in range(100):
        if len(backend.seen) == 2:
            break
        await asyncio.sleep(0.01)
    agents.turns.stop(conversation_id)
    events = [event async for event in agents.turns.events(conversation_id)]
    assert events[-1] == {"type": "done", "status": "stopped"}
    messages = agents.conversation(conversation_id)["messages"]
    calls = {c["id"] for m in messages for c in m["tool_calls"]}
    answered = {m["tool_call_id"] for m in messages if m["role"] == "tool"}
    assert calls == answered


async def test_follow_up_continues_the_conversation(workspace, project):
    project_id, page_id = project
    agents = AgentService(workspace)
    conversation_id, _ = await run(agents, "one", ScriptedBackend([[TextDelta("a")]]), project_id, page_id)
    second = ScriptedBackend([[TextDelta("b")]], ref="other:model")
    await run(agents, "two", second, project_id, page_id, conversation_id)
    assert [m["role"] for m in second.seen[0][1]] == ["user", "assistant", "user"]
    assert agents.conversation(conversation_id)["model"] == "other:model"
    assert [c["id"] for c in agents.store.list(project_id)] == [conversation_id]


def test_app_tools_edit_like_the_ui(workspace, project):
    project_id, page_id = project
    tools = get_agent("assistant").toolset()
    context = ToolContext(workspace, project_id, page_id)
    first, second = [b.layer_id for b in workspace.page(project_id, page_id).blocks]

    async def go(name, args):
        ok, text = await tools.call(context, name, args)
        assert ok, text
        return json.loads(text)

    async def scenario():
        await go("set_typography", {"layer_ids": [first], "font": "Test Sans", "size": 14, "color": "#ff0000"})
        typography = workspace.page(project_id, page_id).blocks[0].typography
        assert (typography.preferred_font, typography.size, typography.auto_fit, typography.color) == ("Test Sans", 14, False, "#ff0000ff")

        await go("edit_text_blocks", {"edits": [{"layer_id": second, "translation": "Kept", "source_text": "元"}]})
        hits = await go("search_text", {"query": "kept"})
        assert [h["layer_id"] for h in hits["hits"]] == [second]

        created = await go("create_text_block", {"x": 5, "y": 5, "width": 30, "height": 30, "translation": "New"})
        assert workspace.page(project_id, page_id).blocks[-1].translation == "New"
        await go("delete_text_blocks", {"layer_ids": [created["layer_id"]]})
        await go("undo", {})
        assert len(workspace.page(project_id, page_id).blocks) == 3

        overview = await go("get_project", {})
        assert overview["chapters"][0]["pages"][0]["open"] is True

        settings = await go("configure_translation", {"target_language": "fr-FR", "instructions": "Keep honorifics."})
        assert settings["target_language"] == "fr-FR" and workspace.config.translation.instructions == "Keep honorifics."
        assert "config" in context.changed

        events = []
        context.emit = events.append
        await go("open_page", {"page_id": page_id})
        assert events == [{"type": "ui", "action": "open_page", "page_id": page_id}]

    asyncio.run(scenario())


# -- context budget and retries -------------------------------------------------------------------


def turn(n, result_size, calls=1):
    """One turn: the user asks, the model calls ``get_page`` ``calls`` times, then answers."""
    messages = [Message("user", f"question {n}")]
    for i in range(calls):
        messages.append(Message("assistant", "", [ToolCall(f"c{n}{i}", "get_page", {})]))
        messages.append(Message("tool", "x" * result_size, tool_call_id=f"c{n}{i}", name="get_page"))
    messages.append(Message("assistant", f"answer {n}"))
    return messages


def test_fit_leaves_a_conversation_that_fits_alone():
    messages = turn(1, 300)
    assert fit(messages, 10_000) is messages


def test_fit_shortens_older_results_first_and_spares_the_newest_step():
    messages = turn(1, 30_000) + [Message("user", "again"), Message("assistant", "", [ToolCall("n", "get_page", {})])]
    messages.append(Message("tool", "y" * 3_000, tool_call_id="n", name="get_page"))
    fitted = fit(messages, 3_000)
    old, newest = fitted[2].content, fitted[-1].content
    assert len(old) < 1_000 and "call get_page again" in old and old.startswith("xxx")
    assert newest == "y" * 3_000
    assert messages[2].content == "x" * 30_000  # the saved conversation is untouched


def test_fit_splits_what_is_left_between_the_newest_results():
    messages = [Message("user", "go"), Message("assistant", "", [ToolCall("a", "get_page", {}), ToolCall("b", "search_text", {})])]
    messages += [Message("tool", "a" * 30_000, tool_call_id="a", name="get_page"), Message("tool", "b" * 30_000, tool_call_id="b", name="search_text")]
    fitted = fit(messages, 4_000)
    assert sum(estimate_tokens(m.content) for m in fitted) <= 4_000
    assert all(1_000 < estimate_tokens(m.content) <= 2_000 for m in fitted[2:])
    assert "call search_text again" in fitted[3].content


def test_fit_leaves_out_whole_old_turns_but_keeps_the_last():
    messages = turn(1, 20_000) + turn(2, 20_000) + [Message("user", "z" * 9_000)]
    fitted = fit(messages, 3_000)
    assert fitted[0].role == "user" and fitted[0].content.startswith(OMITTED) and fitted[-1].content.endswith("z" * 9_000)
    assert not any(m.content.startswith("question 1") for m in fitted)
    # Every tool call that is kept still has its result.
    calls = {c.id for m in fitted for c in m.tool_calls}
    assert calls == {m.tool_call_id for m in fitted if m.role == "tool"}


def test_budget_reserves_the_reply_and_halves_on_overflow():
    budget = ContextBudget(8192)
    assert budget.for_messages("", []) == 8192 - 2048
    budget.shrink()
    assert budget.window == 4096
    assert ContextBudget(None).window == DEFAULT_CONTEXT_WINDOW


def test_failure_kinds():
    assert failure_kind(ApiError("p", 503, "busy")) == "transient"
    assert failure_kind(ApiError("p", 500, "oops")) == "transient"
    assert failure_kind(ApiError("p", 401, "bad key")) is None
    assert failure_kind(ApiError("p", 400, "bad request")) is None
    assert failure_kind(ApiError("p", 400, '{"code": "context_length_exceeded"}')) == "overflow"
    assert failure_kind(ApiError("p", 400, "prompt is too long: 300000 tokens > 200000 maximum")) == "overflow"
    assert failure_kind(QuotaExceeded("p", 429, "rate limit exceeded, slow down")) == "transient"
    assert failure_kind(QuotaExceeded("p", 429, '{"code": "insufficient_quota"}')) is None
    assert failure_kind(QuotaExceeded("p")) is None
    assert failure_kind(AgentError("x", transient=True)) == "transient"
    assert failure_kind(ValueError("x")) is None


def failing(error, *before):
    """A model step that streams ``before`` and then fails with ``error``."""

    def events():
        yield from before
        raise error

    return events()


@pytest.fixture
def no_waits(monkeypatch):
    from urakatsu.agents import session

    monkeypatch.setattr(session, "RETRY_DELAYS", (0.0, 0.0, 0.0))


async def test_transient_failure_is_sent_again(workspace, project, no_waits):
    project_id, page_id = project
    agents = AgentService(workspace)
    backend = ScriptedBackend([failing(ApiError("test", 503, "busy"), TextDelta("Hal")), [TextDelta("Hello.")]])
    conversation_id, events = await run(agents, "hi", backend, project_id, page_id)
    assert [e["type"] for e in events if e["type"] in ("text", "retry", "done")] == ["text", "retry", "text", "done"]
    [retry] = [e for e in events if e["type"] == "retry"]
    assert retry["reason"] == "transient" and "HTTP 503" in retry["message"]
    assert events[-1]["status"] == "done"
    assert [m["content"] for m in agents.conversation(conversation_id)["messages"]] == ["hi", "Hello."]


async def test_retries_run_out_and_spent_quotas_are_not_retried(workspace, project, no_waits):
    project_id, page_id = project
    agents = AgentService(workspace)
    busy = ScriptedBackend([failing(ApiError("test", 502, "bad gateway")) for _ in range(4)])
    _, events = await run(agents, "hi", busy, project_id, page_id)
    assert len(busy.seen) == 4 and events[-1]["status"] == "failed"

    spent = ScriptedBackend([failing(QuotaExceeded("test", 429, "insufficient_quota"))])
    _, events = await run(agents, "hi", spent, project_id, page_id)
    assert len(spent.seen) == 1 and events[-1]["status"] == "failed"
    assert not any(e["type"] == "retry" for e in events)


async def test_steps_are_fitted_to_the_window_and_shrink_on_overflow(workspace, project, no_waits):
    project_id, page_id = project
    agents = AgentService(workspace)
    conversation = agents.store.create("assistant", "test:model", project_id)
    conversation.messages = turn(1, 120_000)
    agents.store.save(conversation)

    small = ScriptedBackend([[TextDelta("ok")]])
    small.context_window = 8192
    await run(agents, "next", small, project_id, page_id, conversation.id)
    sent = small.seen[0][1]
    assert len(sent[2]["content"]) < 1_000 and "shortened" in sent[2]["content"]
    assert len(agents.conversation(conversation.id)["messages"][2]["content"]) == 120_000

    overflow = ApiError("test", 400, "This model's maximum context length is 20000 tokens")
    large = ScriptedBackend([failing(overflow), failing(overflow), [TextDelta("ok")]])
    _, events = await run(agents, "again", large, project_id, page_id, conversation.id)
    assert [e["reason"] for e in events if e["type"] == "retry"] == ["overflow", "overflow"]
    assert len(large.seen[0][1][2]["content"]) == 120_000  # 40k tokens fit the assumed 128k window
    assert len(large.seen[2][1][2]["content"]) < 1_000  # but not a quarter of it
    assert events[-1]["status"] == "done"


async def test_connection_errors_and_overload_events_are_transient():
    def refuse(request):
        raise httpx.ConnectError("refused")

    backend = OpenAiChatBackend("openai", "https://api.test/chat", "m", "key")
    backend.transport = httpx.MockTransport(refuse)
    with pytest.raises(AgentError) as caught:
        await collect(backend)
    assert failure_kind(caught.value) == "transient"

    claude = AnthropicBackend("claude-x", "key")
    claude.transport = httpx.MockTransport(lambda r: sse(("error", {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})))
    with pytest.raises(AgentError) as caught:
        await collect(claude)
    assert failure_kind(caught.value) == "transient"


def test_chatgpt_backend_budgets_the_listed_window(tmp_path):
    backend = ChatGptBackend(ChatGptAuth(tmp_path / "auth.json"), "m", {"context_window": 272_000, "effective_context_window_percent": 95})
    assert backend.context_window == 258_400
    assert ChatGptBackend(ChatGptAuth(tmp_path / "auth.json"), "m").context_window is None


# -- wire formats ---------------------------------------------------------------------------------


def sse(*events):
    lines = []
    for event in events:
        if isinstance(event, tuple):
            lines.append(f"event: {event[0]}\ndata: {json.dumps(event[1])}\n")
        else:
            lines.append(f"data: {event if isinstance(event, str) else json.dumps(event)}\n")
    return httpx.Response(200, text="\n".join(lines) + "\n", headers={"content-type": "text/event-stream"})


TOOLS = [ToolSpec("get_page", "page", {"type": "object", "properties": {}})]
HISTORY = [
    Message("user", "hi"),
    Message("assistant", "", [ToolCall("c1", "get_page", {"page_id": "p"})]),
    Message("tool", '{"ok": 1}', tool_call_id="c1", name="get_page"),
]


async def collect(backend, history=HISTORY):
    return [event async for event in backend.stream("system", history, TOOLS)]


async def test_openai_chat_wire_and_stream():
    seen = []

    def handler(request):
        seen.append(request)
        return sse(
            {"choices": [{"delta": {"reasoning_content": "hmm"}}]},
            {"choices": [{"delta": {"content": "Hi"}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "x1", "function": {"name": "get_", "arguments": '{"pa'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "page", "arguments": 'ge_id": "p"}'}}]}}]},
            "[DONE]",
        )

    backend = OpenAiChatBackend("openai", "https://api.test/chat", "m", "key")
    backend.transport = httpx.MockTransport(handler)
    events = await collect(backend)
    assert [type(e).__name__ for e in events] == ["ReasoningDelta", "TextDelta", "ToolCallRequest"]
    assert (events[2].id, events[2].name, json.loads(events[2].arguments)) == ("x1", "get_page", {"page_id": "p"})
    body = json.loads(seen[0].content)
    assert seen[0].headers["authorization"] == "Bearer key"
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "tool"]
    assert body["messages"][2]["tool_calls"][0]["function"] == {"name": "get_page", "arguments": '{"page_id": "p"}'}
    assert body["tools"][0]["function"]["name"] == "get_page" and body["stream"] is True


async def test_openai_chat_quota_is_reported():
    backend = OpenAiChatBackend("openai", "https://api.test/chat", "m", "key")
    backend.transport = httpx.MockTransport(lambda r: httpx.Response(429, text="slow down"))
    from urakatsu.providers.translation.errors import QuotaExceeded

    with pytest.raises(QuotaExceeded):
        await collect(backend)


async def test_anthropic_wire_and_stream():
    seen = []

    def handler(request):
        seen.append(request)
        return sse(
            ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text"}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}}),
            ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "t1", "name": "get_page"}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{}"}}),
            ("message_stop", {"type": "message_stop"}),
        )

    backend = AnthropicBackend("claude-x", "key")
    backend.transport = httpx.MockTransport(handler)
    events = await collect(backend)
    assert [type(e).__name__ for e in events] == ["TextDelta", "ToolCallRequest"]
    body = json.loads(seen[0].content)
    assert body["system"] == "system" and body["tools"][0]["input_schema"] == TOOLS[0].parameters
    assert body["messages"][1]["content"][0] == {"type": "tool_use", "id": "c1", "name": "get_page", "input": {"page_id": "p"}}
    assert body["messages"][2] == {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": '{"ok": 1}'}]}


# -- ChatGPT --------------------------------------------------------------------------------------


def jwt(claims):
    encode = lambda data: base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()  # noqa: E731
    return f"{encode({'alg': 'none'})}.{encode(claims)}.sig"


ID_TOKEN = jwt({"email": "a@b.c", "https://api.openai.com/auth": {"chatgpt_account_id": "acct", "chatgpt_plan_type": "plus"}})


def signed_in(tmp_path, transport=None, expires_in=3600):
    auth = ChatGptAuth(tmp_path / "chatgpt.json", transport=transport)
    auth._store({"id_token": ID_TOKEN, "access_token": jwt({"exp": time.time() + expires_in}), "refresh_token": "r1"})
    return auth


def test_authorize_url_and_pkce():
    verifier, challenge = pkce_pair()
    assert len(verifier) == 86 and "=" not in challenge
    url = httpx.URL(authorize_url("http://127.0.0.1:1455/auth/callback", challenge, "st"))
    params = dict(url.params)
    assert url.host == "auth.openai.com" and url.path == "/oauth/authorize"
    assert params["client_id"] == CLIENT_ID and params["code_challenge_method"] == "S256"
    assert params["codex_cli_simplified_flow"] == "true" and "offline_access" in params["scope"]


def test_exchange_stores_account(tmp_path):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"id_token": ID_TOKEN, "access_token": "a1", "refresh_token": "r1"})

    auth = ChatGptAuth(tmp_path / "chatgpt.json", transport=httpx.MockTransport(handler))
    auth.exchange("code", "http://127.0.0.1:1455/auth/callback", "verifier")
    form = dict(httpx.QueryParams(seen[0].content.decode()))
    assert form["grant_type"] == "authorization_code" and form["code_verifier"] == "verifier"
    status = auth.status()
    assert (status["signed_in"], status["email"], status["plan"]) == (True, "a@b.c", "plus")
    assert jwt_claims(ID_TOKEN)["email"] == "a@b.c"
    auth.logout()
    assert not auth.signed_in()


def test_refresh_when_about_to_expire(tmp_path):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"access_token": jwt({"exp": time.time() + 3600}), "refresh_token": "r2"})

    auth = signed_in(tmp_path, httpx.MockTransport(handler), expires_in=60)
    headers = auth.headers()
    assert seen == [{"grant_type": "refresh_token", "client_id": CLIENT_ID, "refresh_token": "r1"}]
    assert headers["ChatGPT-Account-ID"] == "acct" and headers["originator"] == "codex_cli_rs"
    auth.headers()
    assert len(seen) == 1  # fresh now


def test_expired_refresh_signs_out(tmp_path):
    auth = signed_in(tmp_path, httpx.MockTransport(lambda r: httpx.Response(400, json={"error": "invalid_grant"})), expires_in=0)
    with pytest.raises(Exception, match="sign in again"):
        auth.headers()
    assert not auth.signed_in()


async def test_chatgpt_models_and_lite_stream(tmp_path):
    seen = []

    def handler(request):
        seen.append(request)
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"slug": "b", "display_name": "B", "visibility": "list", "priority": 2, "use_responses_lite": False},
                        {"slug": "hidden", "visibility": "hide", "priority": 0},
                        {"slug": "a", "display_name": "A", "visibility": "list", "priority": 1, "use_responses_lite": True, "default_reasoning_level": "low", "supports_reasoning_summary_parameter": True},
                    ]
                },
            )
        return sse(
            {"type": "response.created"},
            {"type": "response.output_text.delta", "delta": "Hi"},
            {"type": "response.output_item.done", "item": {"type": "function_call", "call_id": "f1", "name": "get_page", "arguments": "{}", "namespace": "functions"}},
            {"type": "response.completed", "response": {}},
        )

    auth = signed_in(tmp_path, httpx.MockTransport(handler))
    auth._client_version = "1.0.0"
    models = await auth.models()
    assert [m.id for m in models] == ["chatgpt:a", "chatgpt:b"]
    assert seen[0].url.params["client_version"] == "1.0.0"

    backend = await auth.backend("a")
    assert isinstance(backend, ChatGptBackend) and backend.lite
    backend.transport = httpx.MockTransport(handler)
    events = await collect(backend)
    assert [type(e).__name__ for e in events] == ["TextDelta", "ToolCallRequest"]
    request = seen[-1]
    body = json.loads(request.content)
    assert request.url == "https://chatgpt.com/backend-api/codex/responses"
    assert request.headers["x-openai-internal-codex-responses-lite"] == "true"
    assert request.headers["chatgpt-account-id"] == "acct"
    assert "tools" not in body and body["store"] is False
    # Responses Lite rejects a request whose reasoning context is not all_turns.
    assert body["reasoning"] == {"effort": "low", "summary": "auto", "context": "all_turns"}
    assert body["input"][0]["type"] == "additional_tools" and body["input"][0]["tools"][0]["name"] == "functions"
    assert body["input"][1] == {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "system"}]}
    assert body["input"][3] == {"type": "function_call", "call_id": "c1", "name": "get_page", "arguments": '{"page_id": "p"}', "namespace": "functions"}
    assert body["input"][4] == {"type": "function_call_output", "call_id": "c1", "output": '{"ok": 1}'}

    plain = await auth.backend("b")
    body = plain.body("s", HISTORY, TOOLS)
    assert "tools" in body and not plain.lite and body["reasoning"] is None


# -- models and routes ----------------------------------------------------------------------------


async def test_model_directory_resolves_provider_backends(workspace, tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LM_STUDIO_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    directory = ModelDirectory(workspace, ChatGptAuth(tmp_path / "none.json"))
    with pytest.raises(ValueError, match="no API key"):
        await directory.backend("openai:gpt-x")
    with pytest.raises(ValueError, match="cannot run an agent"):
        await directory.backend("deepl:x")
    with pytest.raises(ValueError, match="sign in"):
        await directory.backend("chatgpt:x")
    workspace.config.providers = {"claude": {"api_key": "k"}, "lm-studio": {"base_url": "http://box:1"}}
    claude = await directory.backend("claude:opus")
    assert isinstance(claude, AnthropicBackend) and claude.api_key == "k"
    studio = await directory.backend("lm-studio:qwen")
    assert studio.url == "http://box:1/v1/chat/completions" and studio.api_key is None


async def test_routes(workspace, project):
    project_id, page_id = project
    app = build_app(workspace, UrakatsuServicer(workspace), serve_ui=False)
    agents = app.state.agents
    backend = ScriptedBackend([[TextDelta("Hello")]])

    async def resolve(ref):
        return backend

    agents.models.backend = resolve
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/api/v1/agent/agents")).json()[0]["id"] == "assistant"
        assert (await client.get("/api/v1/agent/auth/chatgpt")).json()["signed_in"] is False
        response = await client.post("/api/v1/agent/messages", json={"text": "hi", "model": "test:model", "project_id": project_id, "page_id": page_id})
        conversation_id = response.json()["conversation_id"]
        stream = await client.get(f"/api/v1/agent/conversations/{conversation_id}/events")
        events = [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: ")]
        assert events[0] == {"type": "user", "content": "hi"} and events[-1]["type"] == "done"
        assert (await client.get(f"/api/v1/agent/conversations?project_id={project_id}")).json()[0]["id"] == conversation_id
        assert (await client.post("/api/v1/agent/messages", json={"text": " ", "model": "test:model"})).status_code == 400
        assert (await client.delete(f"/api/v1/agent/conversations/{conversation_id}")).status_code == 204
        assert (await client.get(f"/api/v1/agent/conversations/{conversation_id}")).status_code == 404


def test_store_rejects_odd_ids(tmp_path):
    store = ConversationStore(tmp_path)
    with pytest.raises(KeyError):
        store.get("../secrets")
    assert Turns(store).running("x") is False


async def test_model_list_is_saved_and_marked_stale(workspace, tmp_path, monkeypatch):
    calls = []

    def listing():
        calls.append(1)
        return [
            {"provider": "deepseek", "provider_name": "DeepSeek", "model": "chat", "name": "Chat"},
            {"provider": "openrouter", "provider_name": "OpenRouter", "model": "x/y", "name": "Y"},
            {"provider": "deepl", "provider_name": "DeepL", "model": None, "name": "DeepL"},
        ]

    monkeypatch.setattr(workspace, "translation_models", listing)
    # OpenRouter's key is only in the environment: Settings calls it not configured, so the picker leaves it out.
    monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")
    workspace.config.providers = {"deepseek": {"api_key": "k"}}
    path = tmp_path / "models.json"
    directory = ModelDirectory(workspace, ChatGptAuth(tmp_path / "none.json"), path)
    models, stale = await directory.list()
    assert [m.id for m in models] == ["deepseek:chat"] and not stale and len(calls) == 1

    # A new process answers from the saved listing without listing again.
    again = ModelDirectory(workspace, ChatGptAuth(tmp_path / "none.json"), path)
    models, stale = await again.list()
    assert [m.id for m in models] == ["deepseek:chat"] and not stale and len(calls) == 1

    # Changing provider settings marks it stale; a refresh lists again.
    workspace.config.providers = {"deepseek": {"api_key": "k"}, "openrouter": {"api_key": "k2"}}
    assert (await again.list())[1] is True
    models, stale = await again.list(refresh=True)
    assert [m.id for m in models] == ["deepseek:chat", "openrouter:x/y"] and not stale and len(calls) == 2

    # Removing a key hides that provider even from the saved listing, before any refresh.
    workspace.config.providers = {"openrouter": {"api_key": "k2"}}
    assert [m.id for m in (await again.list())[0]] == ["openrouter:x/y"]


async def test_concurrent_refreshes_share_one_listing(workspace, tmp_path, monkeypatch):
    calls = []

    def listing():
        calls.append(1)
        time.sleep(0.05)
        return []

    monkeypatch.setattr(workspace, "translation_models", listing)
    directory = ModelDirectory(workspace, ChatGptAuth(tmp_path / "none.json"), tmp_path / "models.json")
    await asyncio.gather(directory.list(refresh=True), directory.list(refresh=True))
    assert len(calls) == 1


def test_listing_a_local_server_connects_with_a_short_timeout(monkeypatch):
    from urakatsu.providers.translation.remote import base

    seen = []

    class Client:
        def __init__(self, transport=None, timeout=None):
            seen.append(timeout)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def request(self, *args, **kwargs):
            return httpx.Response(200, json={})

    monkeypatch.setattr(base.httpx, "Client", Client)
    base.send_json_sync("x", "GET", "http://localhost:1234/v1/models")
    base.send_json_sync("x", "GET", "https://api.example.com/v1/models")
    assert seen[0].connect == base.LOOPBACK_CONNECT_TIMEOUT and seen[1].connect == base.LISTING_TIMEOUT


# -- image edits ----------------------------------------------------------------------------------


def png_b64(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def test_window_adds_context_and_takes_the_output_shape():
    region = Box(500, 800, 600, 860)
    window, size = plan_window(region, (1200, 1800))
    assert size == (1536, 1024)
    assert window.left <= 500 and window.top <= 800 and window.right >= 600 and window.bottom >= 860
    assert abs(window.width / window.height - 1.5) < 0.01
    # At the page edge the window stays on the page and padding makes up the shape.
    window, size = plan_window(Box(0, 0, 80, 1700), (100, 1800))
    assert (window.left, window.right) == (0, 100) and size == (1024, 1536)
    padded, offset = pad_to(Image.new("RGB", (window.width, window.height)), size)
    assert abs(padded.width / padded.height - 1024 / 1536) < 0.01 and offset[1] == 0
    # The whole page is sent without a margin.
    assert plan_window(Box(0, 0, 1000, 1500), (1000, 1500), margin=False) == (Box(0, 0, 1000, 1500), (1024, 1536))


class SolidEditor(ImageEditor):
    """Answers every edit with a solid colour at the asked size, and records the requests."""

    def __init__(self, colour=(255, 0, 0)):
        self.colour = colour
        self.requests = []

    async def edit(self, image, prompt, size, quality="auto"):
        self.requests.append((image.size, prompt, size, quality))
        return Image.new("RGB", size, self.colour)


async def test_edit_region_keeps_only_the_region():
    art = Image.new("RGB", (400, 300), (255, 255, 255))
    layer, window, size = await edit_region(SolidEditor(), art, Box(150, 100, 250, 160), "make it red")
    assert layer.size == (400, 300) and layer.mode == "RGBA"
    assert layer.getpixel((200, 130)) == (255, 0, 0, 255)  # inside
    assert layer.getpixel((152, 102))[3] == 255  # still inside, near the edge
    assert layer.getpixel((5, 5))[3] == 0 and layer.getpixel((window.right - 1, window.bottom - 1))[3] == 0
    page, _, _ = await edit_region(SolidEditor(), art, None, "all of it")
    assert page.getpixel((0, 0)) == (255, 0, 0, 255) and page.getpixel((399, 299)) == (255, 0, 0, 255)


async def test_chatgpt_image_editor_request_refresh_and_retries(tmp_path, monkeypatch):
    from urakatsu.agents import image_edit

    monkeypatch.setattr(image_edit, "RETRY_DELAY", 0.0)
    seen, answers = [], []

    def handler(request):
        seen.append(request)
        return answers.pop(0)

    ok = httpx.Response(200, json={"created": 1, "data": [{"b64_json": png_b64(Image.new("RGB", (1024, 1024), "blue"))}]})
    answers += [httpx.Response(401, text="expired"), httpx.Response(503, text="busy"), ok]
    auth = signed_in(tmp_path)
    monkeypatch.setattr(auth, "headers", lambda force_refresh=False: {"Authorization": "Bearer t", "forced": str(force_refresh)})
    editor = ChatGptImageEditor(auth, transport=httpx.MockTransport(handler))
    result = await editor.edit(Image.new("RGB", (300, 300), "white"), "translate", (1024, 1024), "high")
    assert result.size == (1024, 1024) and result.getpixel((0, 0)) == (0, 0, 255)
    assert str(seen[0].url).endswith("/backend-api/codex/images/edits")
    body = json.loads(seen[0].content)
    assert (body["model"], body["size"], body["quality"], body["prompt"]) == ("gpt-image-2", "1024x1024", "high", "translate")
    assert body["images"][0]["image_url"].startswith("data:image/png;base64,")
    assert [r.headers["forced"] for r in seen] == ["False", "True", "True"]

    answers[:] = [httpx.Response(429, text='{"error": {"type": "usage_limit_reached"}}')]
    with pytest.raises(QuotaExceeded):
        await editor.edit(Image.new("RGB", (8, 8)), "x", (1024, 1024))
    assert not answers  # a spent image limit is not retried


async def test_edit_image_tool_adds_an_undoable_edit_layer(workspace, project):
    project_id, page_id = project
    first, second = [b.layer_id for b in workspace.page(project_id, page_id).blocks]
    editor = SolidEditor()
    tools = get_agent("assistant").toolset()
    context = ToolContext(workspace, project_id, page_id, image_editor=editor)

    ok, text = await tools.call(context, "edit_image", {"instruction": "Translate the SFX into English.", "layer_ids": [second]})
    assert ok, text
    result = json.loads(text)
    assert result["hidden_text_layers"] == [second] and result["region"] == {"x": 60, "y": 60, "width": 40, "height": 20}
    assert "crop of a manga page" in editor.requests[0][1] and "Translate the SFX" in editor.requests[0][1]
    page = workspace.page(project_id, page_id)
    [raster] = [r for r in page.raster_layers if r.id == result["layer_id"]]
    assert raster.kind == "edit" and raster.name.startswith("Edit: Translate")
    assert [b.visible for b in page.blocks] == [True, False]
    data, _, _, _ = workspace.asset(project_id, page_id, f"layer:{raster.id}")
    layer = Image.open(io.BytesIO(data))
    assert layer.getpixel((80, 70)) == (255, 0, 0, 255) and layer.getpixel((300, 250))[3] == 0
    # The render shows the edit; one undo removes it and shows the text block again.
    render = Image.open(io.BytesIO(workspace.render(project_id, page_id))).convert("RGB")
    assert render.getpixel((80, 70)) == (255, 0, 0)
    workspace.undo(project_id)
    page = workspace.page(project_id, page_id)
    assert not any(r.kind == "edit" for r in page.raster_layers) and all(b.visible for b in page.blocks)

    ok, text = await tools.call(context, "edit_image", {"instruction": "Translate the page into English.", "mode": "page", "quality": "high"})
    assert ok, text
    assert json.loads(text)["hidden_text_layers"] == [first, second] and editor.requests[-1][2:] == ((1536, 1024), "high")

    ok, text = await tools.call(context, "edit_image", {"instruction": "x", "region": {"x": 900, "y": 900, "width": 10, "height": 10}})
    assert not ok and "outside the page" in text


class DeletingEditor(SolidEditor):
    """Deletes a text block while the image model works, as a re-run in the meantime would."""

    def __init__(self, workspace, project_id, page_id, layer_id):
        super().__init__()
        self.target = (workspace, project_id, page_id, layer_id)

    async def edit(self, image, prompt, size, quality="auto"):
        workspace, project_id, page_id, layer_id = self.target
        workspace.delete_text_block(project_id, page_id, layer_id)
        return await super().edit(image, prompt, size, quality)


async def test_edit_image_hides_the_text_layers_there_are_when_it_commits(workspace, project):
    project_id, page_id = project
    first, second = [b.layer_id for b in workspace.page(project_id, page_id).blocks]
    tools = get_agent("assistant").toolset()

    context = ToolContext(workspace, project_id, page_id, image_editor=DeletingEditor(workspace, project_id, page_id, second))
    ok, text = await tools.call(context, "edit_image", {"instruction": "x", "layer_ids": [second]})
    assert ok, text
    assert json.loads(text)["hidden_text_layers"] == []

    created = workspace.create_text_block(project_id, page_id, {"x": 200, "y": 200, "width": 30, "height": 30}).blocks[-1].layer_id
    context = ToolContext(workspace, project_id, page_id, image_editor=DeletingEditor(workspace, project_id, page_id, first))
    ok, text = await tools.call(context, "edit_image", {"instruction": "x", "mode": "page"})
    assert ok, text
    assert json.loads(text)["hidden_text_layers"] == [created]


def test_command_parsing():
    command, rest = parse_command("/translate-sfx make it louder")
    assert (command.name, command.tool, rest) == ("translate-sfx", "edit_image", "make it louder")
    assert parse_command("/edit-image")[1] == "" and parse_command("hello /edit-image") is None
    with pytest.raises(ValueError, match="unknown command /nope"):
        parse_command("/nope")


async def test_slash_command_runs_the_tool_without_a_model(workspace, project, monkeypatch):
    from urakatsu.agents import service as agent_service

    project_id, page_id = project
    first, second = [b.layer_id for b in workspace.page(project_id, page_id).blocks]
    editor = SolidEditor()
    agents = AgentService(workspace)

    async def image_editor():
        return editor

    monkeypatch.setattr(agents, "image_editor", image_editor)

    async def no_model(ref):
        raise AssertionError("a command needs no model")

    agents.models.backend = no_model
    with pytest.raises(ValueError, match="select the sound effect"):
        await agents.send(None, "/translate-sfx", "test:model", project_id=project_id, page_id=page_id)
    assert agents.store.list(project_id) == []  # nothing was created

    conversation_id = await agents.send(None, "/translate-sfx keep it red", "test:model", project_id=project_id, page_id=page_id, selection=[second])
    events = [event async for event in agents.turns.events(conversation_id)]
    assert [e["type"] for e in events] == ["user", "tool_call", "tool_result", "text", "done"]
    assert events[1]["arguments"]["layer_ids"] == [second] and events[2]["ok"] and events[-1]["status"] == "done"
    prompt = editor.requests[0][1]
    assert "into English" in prompt and "Also: keep it red" in prompt
    messages = agents.conversation(conversation_id)["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant"]
    assert messages[0]["content"] == "/translate-sfx keep it red" and "image edit layer" in messages[-1]["content"]
    assert [b.visible for b in workspace.page(project_id, page_id).blocks] == [True, False]



async def test_a_stream_of_only_keep_alives_fails_as_transient(monkeypatch):
    from urakatsu.agents.backends import base

    ticks = iter(range(0, 10_000, 200))
    monkeypatch.setattr(base, "time", types.SimpleNamespace(monotonic=lambda: next(ticks)))
    stalled = httpx.Response(200, text=": ping\n\n: ping\n\n", headers={"content-type": "text/event-stream"})
    backend = OpenAiChatBackend("openai", "https://api.test/chat", "m", "key")
    backend.transport = httpx.MockTransport(lambda request: stalled)
    with pytest.raises(AgentError, match="keep-alives") as caught:
        await collect(backend)
    assert failure_kind(caught.value) == "transient"


# ---- edit_image on Urakatsu Cloud ---------------------------------------------------------------


def test_edit_image_is_offered_only_with_an_image_model(workspace):
    from urakatsu.agents.agent import Assistant

    toolset = Assistant().toolset()
    without = [spec.name for spec in toolset.specs(ToolContext(workspace))]
    with_editor = [spec.name for spec in toolset.specs(ToolContext(workspace, image_editor=SolidEditor()))]
    assert "edit_image" not in without and "edit_image" in with_editor
    assert "edit_image" in [spec.name for spec in toolset.specs()]  # no context: every tool
    instructions = Assistant().instructions(ToolContext(workspace))
    assert "allow image generation on their Urakatsu Cloud key" in instructions


async def test_the_image_model_is_chatgpt_then_urakatsu_cloud_then_none(workspace, monkeypatch):
    from urakatsu.agents.image_edit import UrakatsuCloudImageEditor
    from urakatsu.core.types import Availability
    from urakatsu.remote import cloud

    agents = AgentService(workspace)
    access = {"value": Availability.no("this API key cannot generate images")}
    monkeypatch.setattr(cloud, "image_access", lambda: access["value"])
    monkeypatch.setattr(agents.chatgpt, "signed_in", lambda: False)
    assert await agents.image_editor() is None
    access["value"] = Availability.yes()
    assert isinstance(await agents.image_editor(), UrakatsuCloudImageEditor)
    monkeypatch.setattr(agents.chatgpt, "signed_in", lambda: True)
    assert isinstance(await agents.image_editor(), ChatGptImageEditor)


def test_image_access_asks_the_cloud_and_reuses_the_answer(monkeypatch):
    from urakatsu.remote import cloud

    cloud.reset()
    monkeypatch.setenv(cloud.KEY_ENV, "uk_live_test")
    asked = []

    def get(url, headers, timeout):
        asked.append((url, headers["Authorization"]))
        body = {"plan": "free", "imageGeneration": {"allowed": False, "available": False, "reason": "this API key cannot generate images"}}
        return httpx.Response(200, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(cloud.httpx, "get", get)
    first = cloud.image_access()
    assert not first.ok and first.reason == "this API key cannot generate images"
    assert cloud.image_access() == first and len(asked) == 1  # cached
    assert asked[0] == (f"{cloud.url()}/v1/account", "Bearer uk_live_test")
    cloud.reset()


async def test_the_cloud_editor_sends_one_1k_image_with_everything_editable(monkeypatch):
    from urakatsu.agents.image_edit import CLOUD_SIDE, UrakatsuCloudImageEditor
    from urakatsu.remote import cloud
    from urakatsu.remote.client import RemoteModel

    monkeypatch.setenv(cloud.KEY_ENV, "uk_live_test")
    monkeypatch.setattr(cloud, "hosted", lambda: frozenset({"nano-banana-2.1"}))

    sent = []
    monkeypatch.setattr(RemoteModel, "load", lambda self: None)
    monkeypatch.setattr(RemoteModel, "unload", lambda self: None)

    def fill(self, image, mask, prompt):
        sent.append((image.size, mask.min(), prompt))
        return Image.new("RGB", image.size, (0, 0, 255))

    monkeypatch.setattr(RemoteModel, "fill", fill)
    result = await UrakatsuCloudImageEditor().edit(Image.new("RGB", (1536, 1024), "white"), "translate it", (1536, 1024))
    (size, lowest, prompt), = sent
    assert max(size) == CLOUD_SIDE and size == (1024, 683) and lowest == 255 and prompt == "translate it"
    assert result.size == (1536, 1024) and result.getpixel((10, 10)) == (0, 0, 255)


# -- access levels and the stage tools ------------------------------------------------------------


def test_access_levels_narrow_the_tools_and_refuse_calls_above_them(workspace, project):
    from urakatsu.agents.agent import Assistant

    project_id, page_id = project
    toolset = Assistant().toolset()

    def offered(access):
        return {spec.name for spec in toolset.specs(ToolContext(workspace, project_id, page_id, access=access))}

    read, edit, full = offered("read"), offered("edit"), offered("full")
    assert {"get_page", "get_pipeline", "search_models"} <= read and not {"edit_text_blocks", "configure_stage"} & read
    assert {"edit_text_blocks", "run_pipeline"} <= edit and not {"configure_stage", "install_model", "configure_translation"} & edit
    assert {"configure_stage", "install_model", "unload_models", "configure_translation"} <= full
    assert ToolContext(workspace).access == "full"
    assert "read-only access" in Assistant().instructions(ToolContext(workspace, access="read"))

    async def refused():
        context = ToolContext(workspace, project_id, page_id, access="edit")
        ok, text = await toolset.call(context, "configure_stage", {"stage": "ocr", "mode": "off"})
        assert not ok and "needs full access" in json.loads(text)["error"]
        block = workspace.page(project_id, page_id).blocks[0].layer_id
        ok, text = await toolset.call(ToolContext(workspace, project_id, page_id, access="read"), "edit_text_blocks", {"edits": [{"layer_id": block, "translation": "x"}]})
        assert not ok and "Edit project" in json.loads(text)["error"]
        assert workspace.page(project_id, page_id).blocks[0].translation != "x"

    asyncio.run(refused())
    with pytest.raises(ValueError):
        ToolContext(workspace, access="admin").allows("read")


async def test_a_turn_offers_only_the_tools_its_access_allows(workspace, project):
    project_id, page_id = project
    agents = AgentService(workspace)
    backend = ScriptedBackend([[TextDelta("ok")]])

    async def resolve(ref):
        return backend

    agents.models.backend = resolve
    conversation_id = await agents.send(None, "hi", backend.ref, project_id=project_id, page_id=page_id, access="read")
    [event async for event in agents.turns.events(conversation_id)]
    tools = backend.seen[0][2]
    assert "get_page" in tools and "edit_text_blocks" not in tools and "configure_stage" not in tools
    with pytest.raises(ValueError):
        await agents.send(None, "hi", backend.ref, access="root")


def test_stage_tools_read_and_change_the_pipeline(workspace, project, monkeypatch):
    from urakatsu.agents import stage_tools

    project_id, page_id = project
    tools = get_agent("assistant").toolset()
    context = ToolContext(workspace, project_id, page_id)

    class FakeCatalog:
        installed = [
            {"id": "acme/det:Q4", "runtime": "onnx", "size": 10, "complete": True, "variant": "Q4", "files": [], "compatibility": {"status": "supported"},
             "usable_by": [{"stage": "detection", "provider": "fake-detector", "runtime": "onnx", "name": "Fake detector"}]},
            {"id": "acme/llm:Q8", "runtime": "llama", "size": 20, "complete": True, "variant": "Q8_0", "files": [{"role": "projector"}],
             "usable_by": [{"stage": "translation", "provider": "fake-translator", "runtime": "llama", "name": "Fake"}]},
        ]
        started = []

        def list_installed(self):
            return self.installed

        def install(self, runtime, repo, variant):
            self.started.append((runtime, repo, variant))
            return {"id": "dl1", "status": "queued", "position": 0, "done": 0, "total": 5, "model": {"id": f"{repo}:{variant}", "usable_by": []}}

        def list_downloads(self):
            return []

    fake = FakeCatalog()
    monkeypatch.setattr(stage_tools, "_catalog", lambda: fake)
    monkeypatch.setattr(registry.get("detection", "fake-detector"), "uses_catalog", classmethod(lambda cls: True))

    async def go(name, args, ok=True):
        done, text = await tools.call(context, name, args)
        assert done is ok, text
        return json.loads(text)

    async def scenario():
        pipeline = await go("get_pipeline", {})
        rows = {row["stage"]: row for row in pipeline["stages"]}
        assert rows["detection"]["provider"] == "fake-detector" and rows["watermarks"]["mode"] == "off" and "fill" in rows

        listed = await go("list_stage_providers", {"stage": "detection"})
        mine = next(p for p in listed["providers"] if p["id"] == "fake-detector")
        assert mine["selected"] and mine["installed_models"][0]["id"] == "acme/det:Q4"

        changed = await go("configure_stage", {"stage": "detection", "model": "acme/det:Q4", "runtime": "onnx"})
        assert set(changed["changed"]) == {"model", "runtime"} and changed["model"] == "acme/det:Q4"
        assert workspace.config.processor["fake-detector"]["model"] == "acme/det:Q4" and workspace.config.runtimes["fake-detector"] == "onnx"
        assert "config" in context.changed

        await go("configure_stage", {"stage": "watermarks", "mode": "remove"})
        assert workspace.config.watermarks.mode == "remove"
        await go("configure_stage", {"stage": "translation", "model": "acme/llm:Q8"})
        selection = workspace.config.translation.model
        assert (selection.provider, selection.model, selection.quantization, selection.vision) == ("fake-translator", "acme/llm:Q8", "Q8_0", True)

        assert "cannot run on" in (await go("configure_stage", {"stage": "detection", "runtime": "llama"}, ok=False))["error"]
        assert "no ocr provider" in (await go("configure_stage", {"stage": "ocr", "provider": "nope"}, ok=False))["error"]
        assert "has no modes" in (await go("configure_stage", {"stage": "ocr", "mode": "on"}, ok=False))["error"]
        assert "no installed model" in (await go("configure_stage", {"stage": "detection", "model": "acme/missing"}, ok=False))["error"]
        assert "nothing to change" in (await go("configure_stage", {"stage": "ocr"}, ok=False))["error"]

        download = await go("install_model", {"runtime": "onnx", "repo": "acme/new", "variant": "snapshot"})
        assert download["status"] == "queued" and fake.started == [("onnx", "acme/new", "snapshot")]
        installed = await go("list_installed_models", {})
        assert installed[0]["usable_by"] == ["detection/fake-detector"]

    asyncio.run(scenario())


def test_fill_region_runs_the_fill_model_on_a_mask_of_the_area(workspace, project, monkeypatch):
    from fakes import FakeInpaintingStage

    project_id, page_id = project
    tools = get_agent("assistant").toolset()
    context = ToolContext(workspace, project_id, page_id)
    seen = []
    original = FakeInpaintingStage.process

    async def capture(self, input, provider):
        seen.append(input.inpainting_mask)
        return await original(self, input, provider)

    monkeypatch.setattr(FakeInpaintingStage, "process", capture)
    monkeypatch.setattr(FakeInpaintingStage, "skip", lambda self, input, provider: False)
    monkeypatch.setattr(registry.get("inpainting", "fake-inpainter"), "prompted", True, raising=False)
    first = workspace.page(project_id, page_id).blocks[0]

    async def scenario():
        ok, text = await tools.call(context, "fill_region", {"layer_ids": [first.layer_id], "prompt": "Replace it with BOOM"})
        assert ok, text
        result = json.loads(text)
        assert result["status"] == "completed" and result["hidden_text_layers"] == [first.layer_id]
        assert result["area"] == {"x": 10, "y": 10, "width": 40, "height": 20}
        assert result["fill_model"]["provider"] == "fake-inpainter" and "note" not in result
        mask = seen[-1]
        assert mask.generative and mask.prompt == "Replace it with BOOM" and mask.page == page_id
        pixels = Image.open(io.BytesIO(mask.png)).convert("L")
        assert pixels.size == (workspace.page(project_id, page_id).width, workspace.page(project_id, page_id).height)
        assert pixels.getpixel((10, 10)) == 255 and pixels.getpixel((49, 29)) == 255 and pixels.getpixel((50, 30)) == 0
        assert not workspace.page(project_id, page_id).blocks[0].visible

        ok, text = await tools.call(context, "fill_region", {"polygon": [{"x": 0, "y": 0}, {"x": 30, "y": 0}, {"x": 0, "y": 30}]})
        assert ok, text
        assert json.loads(text)["hidden_text_layers"] == []
        assert seen[-1].generative and seen[-1].prompt is None  # an empty prompt removes
        monkeypatch.setattr(registry.get("inpainting", "fake-inpainter"), "prompted", False)
        ok, text = await tools.call(context, "fill_region", {"region": {"x": 0, "y": 0, "width": 20, "height": 20}, "prompt": "sky"})
        assert ok, text
        assert "note" in json.loads(text) and seen[-1].prompt is None  # like LaMa: the prompt is dropped, not refused
        ok, text = await tools.call(context, "fill_region", {"region": {"x": 5000, "y": 5000, "width": 10, "height": 10}})
        assert not ok and "outside the page" in json.loads(text)["error"]
        ok, text = await tools.call(context, "fill_region", {})
        assert not ok

    asyncio.run(scenario())
    assert "fill_region repaints part of a page" in get_agent("assistant").instructions(ToolContext(workspace))


# -- vision ---------------------------------------------------------------------------------------


def _png_data_url(width: int = 32, height: int = 24, color=(200, 120, 40)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def test_view_page_tool_and_instructions(workspace, project, tmp_path):
    project_id, page_id = project
    store = ConversationStore(tmp_path)
    agent = get_agent("assistant")
    tools = agent.toolset()

    # Non-vision model: view_page is hidden and instructions explain why.
    blind = ToolContext(workspace, project_id, page_id, vision=False)
    assert "view_page" not in [s.name for s in tools.specs(blind)]
    assert "view_page is unavailable" in agent.instructions(blind)

    # Vision model: view_page is offered and instructions tell the model it can see pages.
    sighted = ToolContext(workspace, project_id, page_id, vision=True, save_image=store.save_image)
    assert "view_page" in [s.name for s in tools.specs(sighted)]
    assert "call view_page to inspect" in agent.instructions(sighted)

    first = workspace.page(project_id, page_id).blocks[0].layer_id

    async def scenario():
        for view in ("rendered", "source", "cleaned"):
            ok, text, images = await tools.execute(sighted, "view_page", {"view": view})
            assert ok, text
            data = json.loads(text)
            assert data["page_id"] == page_id and data["view"] == view and data["image_id"]
            assert len(images) == 1 and images[0].data_url.startswith("data:image/jpeg;base64,")
            raw, media = store.get_image(data["image_id"])
            assert media == "image/jpeg" and len(raw) > 0

        # Cropping by layer_ids adds context margin around the block.
        ok, text, images = await tools.execute(sighted, "view_page", {"layer_ids": [first]})
        assert ok, text
        crop = json.loads(text)
        assert crop["region"]["width"] > 40 and crop["region"]["height"] > 20 and len(images) == 1

        # Explicit region is respected verbatim (clamped to page bounds).
        ok, text, images = await tools.execute(sighted, "view_page", {"region": {"x": 5, "y": 5, "width": 30, "height": 20}})
        assert ok, text
        assert json.loads(text)["region"] == {"x": 5, "y": 5, "width": 30, "height": 20} and len(images) == 1

        # Out-of-bounds region fails cleanly.
        ok, text, images = await tools.execute(sighted, "view_page", {"region": {"x": 5000, "y": 5000, "width": 10, "height": 10}})
        assert not ok and "outside the page" in json.loads(text)["error"] and not images

    asyncio.run(scenario())


async def test_vision_turn_hydrates_images_and_keeps_saved_json_small(workspace, project):
    from urakatsu.agents.backends.openai_chat import wire_messages as openai_wire

    project_id, page_id = project
    agents = AgentService(workspace)

    class VisionBackend(ChatBackend):
        vision = True

        def __init__(self, steps, ref="grok:grok-4.7"):
            self.steps = list(steps)
            self.ref = ref
            self.seen_messages = []
            self.wire_payloads = []

        async def stream(self, system, messages, tools):
            self.seen_messages.append(messages)
            self.wire_payloads.append(openai_wire(system, messages, vision=self.vision))
            for event in self.steps.pop(0):
                yield event

    backend = VisionBackend([[call("view_page", {"view": "rendered"})], [TextDelta("The balloon fits.")]])

    async def resolve(ref):
        return backend

    agents.models.backend = resolve
    attachment = _png_data_url()
    conversation_id = await agents.send(None, "Check this page", "grok:grok-4.7", project_id=project_id, page_id=page_id, images=[attachment])
    events = [event async for event in agents.turns.events(conversation_id)]
    assert events[-1] == {"type": "done", "status": "done"}
    assert events[0]["type"] == "user" and len(events[0]["images"]) == 1

    # Step 1 received the user's attached image; step 2 also received the view_page image after the tool result.
    step1_user = backend.wire_payloads[0][1]
    assert step1_user["role"] == "user" and any(part["type"] == "image_url" for part in step1_user["content"])
    step2 = backend.wire_payloads[1]
    assert [m["role"] for m in step2] == ["system", "user", "assistant", "tool", "user"]
    assert any(part["type"] == "image_url" for part in step2[-1]["content"])

    # Saved conversation JSON stores only image metadata (id, dimensions), never base64 data URLs.
    raw_saved = agents.store._path(conversation_id).read_text(encoding="utf-8")
    assert "data:image/" not in raw_saved
    saved = agents.conversation(conversation_id)
    assert len(saved["messages"][0]["images"]) == 1 and len(saved["messages"][2]["images"]) == 1


async def test_vision_routes_and_non_vision_rejection(workspace, project):
    project_id, page_id = project
    app = build_app(workspace, UrakatsuServicer(workspace), serve_ui=False)
    agents = app.state.agents
    vision_backend = ScriptedBackend([[TextDelta("Looks good.")]], ref="grok:grok-4.7")
    vision_backend.vision = True
    text_backend = ScriptedBackend([[TextDelta("No eyes.")]], ref="deepseek:deepseek-chat")
    text_backend.vision = False

    async def resolve(ref):
        return vision_backend if ref.startswith("grok:") else text_backend

    agents.models.backend = resolve
    attachment = _png_data_url()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        # Non-vision model rejects attached images with HTTP 400.
        bad = await client.post("/api/v1/agent/messages", json={"text": "look", "model": "deepseek:deepseek-chat", "images": [attachment]})
        assert bad.status_code == 400 and "does not support vision" in bad.json()["detail"]

        # Vision model accepts an image-only message (no text) and serves the stored image.
        ok = await client.post(
            "/api/v1/agent/messages",
            json={"text": "", "model": "grok:grok-4.7", "project_id": project_id, "page_id": page_id, "images": [attachment]},
        )
        assert ok.status_code == 200
        chat_id = ok.json()["conversation_id"]
        async with client.stream("GET", f"/api/v1/agent/conversations/{chat_id}/events") as stream:
            _ = await stream.aread()
        chat = (await client.get(f"/api/v1/agent/conversations/{chat_id}")).json()
        assert chat["title"] == "Image"
        image_id = chat["messages"][0]["images"][0]["id"]
        fetched = await client.get(f"/api/v1/agent/images/{image_id}")
        assert fetched.status_code == 200 and fetched.headers["content-type"] == "image/jpeg"
        assert len(fetched.content) > 0


def test_wire_formats_encode_images_and_degrade_without_vision():
    from urakatsu.agents.backends.anthropic import wire_messages as claude_wire
    from urakatsu.agents.backends.openai_chat import wire_messages as openai_wire
    from urakatsu.agents.chatgpt import wire_input as chatgpt_wire
    from urakatsu.agents.messages import MessageImage

    img = MessageImage(id="abc123", media_type="image/jpeg", width=10, height=10, label="Page 1 (rendered)", data_url="data:image/jpeg;base64,AAAA")
    history = [
        Message("user", "Look", images=[img]),
        Message("assistant", "", [ToolCall("c1", "view_page", {})]),
        Message("tool", '{"view": "rendered"}', tool_call_id="c1", name="view_page", images=[img]),
    ]

    # OpenAI / Grok: user image inline, tool image in a following user message.
    oa_on = openai_wire("sys", history, vision=True)
    assert [m["role"] for m in oa_on] == ["system", "user", "assistant", "tool", "user"]
    assert oa_on[1]["content"][1] == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}
    assert oa_on[4]["content"][1] == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}
    oa_off = openai_wire("sys", history, vision=False)
    assert [m["role"] for m in oa_off] == ["system", "user", "assistant", "tool"]
    assert "does not support vision" in oa_off[1]["content"]

    # Anthropic / Claude: image blocks in user message and inside tool_result.
    cl_on = claude_wire(history, vision=True)
    assert cl_on[0]["content"][1] == {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"}}
    assert cl_on[2]["content"][0]["content"][1]["type"] == "image"
    cl_off = claude_wire(history, vision=False)
    assert all(b["type"] != "image" for b in cl_off[0]["content"])
    assert isinstance(cl_off[2]["content"][0]["content"], str)

    # ChatGPT / Responses API: input_image in user message and function_call_output.
    cg_on = chatgpt_wire("sys", history, [], lite=False, vision=True)
    assert cg_on[1]["content"][1] == {"type": "input_image", "image_url": "data:image/jpeg;base64,AAAA"}
    assert cg_on[3]["output"][1] == {"type": "input_image", "image_url": "data:image/jpeg;base64,AAAA"}
    cg_off = chatgpt_wire("sys", history, [], lite=False, vision=False)
    assert all(b["type"] != "input_image" for b in cg_off[1]["content"])
    assert isinstance(cg_off[3]["output"], str)


async def test_model_directory_propagates_vision_and_refreshes_legacy_cache(workspace, tmp_path, monkeypatch):
    monkeypatch.setattr(
        workspace,
        "translation_models",
        lambda: [
            {"provider": "grok", "provider_name": "Grok", "model": "grok-4.7", "name": "Grok 4.7", "vision": True},
            {"provider": "deepseek", "provider_name": "DeepSeek", "model": "deepseek-chat", "name": "DeepSeek Chat", "vision": False},
        ],
    )
    workspace.config.providers = {"grok": {"api_key": "xai-k"}, "deepseek": {"api_key": "ds-k"}}
    path = tmp_path / "models.json"
    directory = ModelDirectory(workspace, ChatGptAuth(tmp_path / "none.json"), path)
    models, stale = await directory.list()
    by_id = {m.id: m for m in models}
    assert not stale and by_id["grok:grok-4.7"].vision is True and by_id["deepseek:deepseek-chat"].vision is False

    grok = await directory.backend("grok:grok-4.7")
    deepseek = await directory.backend("deepseek:deepseek-chat")
    assert grok.vision is True and deepseek.vision is False

    # A pre-upgrade cache missing the ``vision`` field is marked stale so the UI refreshes it.
    saved = json.loads(path.read_text(encoding="utf-8"))
    for entry in saved["models"]:
        entry.pop("vision", None)
    path.write_text(json.dumps(saved), encoding="utf-8")
    reloaded = ModelDirectory(workspace, ChatGptAuth(tmp_path / "none.json"), path)
    _, stale = await reloaded.list()
    assert stale is True


def test_compaction_drops_older_images_before_dropping_turns():
    from urakatsu.agents.compaction import IMAGE_TOKENS, MAX_IMAGES
    from urakatsu.agents.messages import MessageImage

    img = MessageImage(id="i1", media_type="image/jpeg", width=100, height=100, label="p")
    # Exceeding MAX_IMAGES drops older tool images while keeping the newest ones.
    history: list[Message] = [Message("user", "Inspect all pages")]
    for i in range(MAX_IMAGES + 3):
        history.append(Message("assistant", "", [ToolCall(f"c{i}", "view_page", {})]))
        history.append(Message("tool", f'{{"page": {i}}}', tool_call_id=f"c{i}", name="view_page", images=[img]))
    fitted = fit(history, budget=100_000)
    assert sum(len(m.images) for m in fitted) <= MAX_IMAGES
    assert fitted[-1].images == [img]  # newest tool image stays
    assert fitted[2].images == [] and "view_page" in fitted[2].content  # oldest tool image was dropped with a note
    assert history[2].images == [img]  # saved conversation untouched

    # Tight budget also drops older tool images first while keeping the newest tool image.
    tight = fit(
        [
            Message("user", "Check"),
            Message("assistant", "", [ToolCall("c1", "view_page", {})]),
            Message("tool", "old", tool_call_id="c1", name="view_page", images=[img]),
            Message("assistant", "", [ToolCall("c2", "view_page", {})]),
            Message("tool", "new", tool_call_id="c2", name="view_page", images=[img]),
        ],
        budget=IMAGE_TOKENS + 200,
    )
    assert tight[2].images == [] and tight[4].images == [img]


# -- translation bots -----------------------------------------------------------------------------


def test_bot_schedule_next_after():
    from urakatsu.agents.bots import BotSchedule

    now = 1_700_000_000.0
    assert BotSchedule(frequency="manual").next_after(now) is None
    assert BotSchedule(frequency="interval", interval_minutes=30).next_after(now) == now + 1800.0
    daily = BotSchedule(frequency="daily", time="01:00").next_after(now)
    assert daily is not None and daily > now
    weekly = BotSchedule(frequency="weekly", time="02:30", days=[0, 3]).next_after(now)
    assert weekly is not None and weekly > now


async def test_bot_runs_pipeline_logs_home_chat_and_raises_needs_you(workspace, project):
    from urakatsu.agents.bots import BotAvatar, BotBody, BotSchedule, BotSettings

    project_id, page_id = project
    agents = AgentService(workspace)
    backend = ScriptedBackend([[TextDelta("Reviewed Chapter 1 — all bubbles fit.")]], ref="grok:grok-4.7")
    backend.vision = True

    async def resolve(ref):
        return backend

    agents.models.backend = resolve

    bot = agents.bots.create(
        BotBody(
            name="Chapter Translator",
            project_id=project_id,
            avatar=BotAvatar(kind="preset", preset="octopus", bg="#bae6fd"),
            schedule=BotSchedule(frequency="interval", interval_minutes=60),
            settings=BotSettings(
                mode="pipeline_and_review",
                model="grok:grok-4.7",
                review_gate="always",
                instructions="Keep honorifics intact.",
            ),
        )
    )
    assert bot.home_conversation_id is not None
    assert agents.conversation(bot.home_conversation_id)["title"] == "Home Chat"

    agents.bots.run_now(bot.id, project_id)
    task = agents.bots._tasks.get(bot.id)
    if task is not None:
        await task

    updated = agents.bots.get(bot.id)
    assert updated.status == "idle"
    assert len(updated.completed_chapters) == 1
    assert updated.runs and updated.runs[0].status == "completed" and updated.runs[0].pages == 1
    assert updated.open_needs_you() == 1
    # Bot persona and custom instructions were injected into the Home Chat agent step.
    assert "Chapter Translator" in backend.seen[0][0] and "Keep honorifics intact." in backend.seen[0][0]

    # Resolving the Needs You item clears the badge; resetting clears completed chapters.
    item_id = updated.needs_you[0].id
    assert agents.bots.resolve_needs_you(bot.id, item_id).open_needs_you() == 0
    assert agents.bots.reset_progress(bot.id).completed_chapters == []
    await agents.close()


async def test_bot_routes_crud_and_avatar_upload_and_generate(workspace, project):
    project_id, _ = project
    app = build_app(workspace, UrakatsuServicer(workspace), serve_ui=False)
    agents = app.state.agents

    class FakeEditor(ImageEditor):
        name = "Fake"

        def __init__(self):
            self.prompts = []

        async def edit(self, image, prompt, size, quality="auto"):
            self.prompts.append(prompt)
            return Image.new("RGB", size, (240, 150, 140))

    editor = FakeEditor()

    async def get_editor():
        return editor

    agents.image_editor = get_editor

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        listed = (await client.get("/api/v1/agent/bots", params={"project_id": project_id})).json()
        assert listed["bots"] == [] and "octopus" in listed["presets"] and listed["can_generate_avatar"] is True

        # Upload custom avatar
        up = (await client.post("/api/v1/agent/bots/avatar/upload", json={"data_url": _png_data_url(48, 32)})).json()
        fetched = await client.get(up["url"])
        assert fetched.status_code == 200 and fetched.headers["content-type"] == "image/png"

        # Generate stylized avatar via image editor
        gen = (await client.post("/api/v1/agent/bots/avatar/generate", json={"prompt": "sleepy fox with manga pen", "bg": "#ddd6fe"})).json()
        assert gen["image_id"] and "kawaii chibi mascot" in editor.prompts[0]
        assert (await client.get(gen["url"])).status_code == 200

        # Create, update, and delete bot
        created = (
            await client.post(
                "/api/v1/agent/bots",
                json={
                    "name": "Night Owl",
                    "enabled": True,
                    "project_id": project_id,
                    "avatar": {"kind": "custom", "preset": "octopus", "bg": "#ddd6fe", "image_id": gen["image_id"]},
                    "schedule": {"frequency": "daily", "interval_minutes": 120, "time": "02:00", "days": [0, 1, 2, 3, 4, 5, 6]},
                    "settings": {"mode": "pipeline", "stages": ["detection", "ocr", "translation", "inpainting"]},
                },
            )
        ).json()
        assert created["name"] == "Night Owl" and created["home_conversation_id"]
        bot_id = created["id"]

        updated = (
            await client.put(
                f"/api/v1/agent/bots/{bot_id}",
                json={
                    "name": "Night Owl v2",
                    "enabled": False,
                    "project_id": project_id,
                    "avatar": created["avatar"],
                    "schedule": created["schedule"],
                    "settings": created["settings"],
                },
            )
        ).json()
        assert updated["name"] == "Night Owl v2" and updated["enabled"] is False and updated["next_run"] is None

        deleted = await client.delete(f"/api/v1/agent/bots/{bot_id}")
        assert deleted.status_code == 204
    await agents.close()


async def test_antigravity_image_editor_generate_edit_and_fallback(workspace, tmp_path, monkeypatch):
    import sys
    from urakatsu.agents.cli_agents import CliAgentSpec
    from urakatsu.agents.image_edit import AntigravityImageEditor, UrakatsuCloudImageEditor
    from urakatsu.core.types import Availability
    from urakatsu.remote import cloud

    brain = tmp_path / "brain"
    conv_dir = brain / "conv-1"
    conv_dir.mkdir(parents=True)
    generated_file = conv_dir / "mascot.jpg"
    Image.new("RGB", (512, 512), (240, 140, 120)).save(generated_file, format="JPEG")

    # Fake agy CLI script that emits stream-json events like real ``agy --output-format stream-json``.
    fake_agy = tmp_path / "fake_agy.py"
    fake_agy.write_text(
        f"""import json, sys
args = sys.argv[1:]
prompt = next((a.split("=", 1)[1] for a in args if a.startswith("--print=")), "")
if "FAIL_NOW" in prompt:
    print(json.dumps({{"event": "result", "result": {{"conversation_id": "conv-1", "status": "FAILED", "error": "quota"}}}}))
    sys.exit(1)
if "BRAIN_FALLBACK" in prompt:
    print(json.dumps({{"event": "result", "result": {{"conversation_id": "conv-1", "status": "SUCCESS", "response": "Done!"}}}}))
else:
    print(json.dumps({{"event": "init", "conversation_id": "conv-1"}}))
    print(json.dumps({{"event": "result", "result": {{"conversation_id": "conv-1", "status": "SUCCESS", "response": {str(generated_file)!r}}}}}))
""",
        encoding="utf-8",
    )

    editor = AntigravityImageEditor(command=(sys.executable, str(fake_agy)), brain_root=brain)
    # Text-to-image generate()
    out = await editor.generate("cute octopus", (1024, 1024))
    assert out.size == (1024, 1024) and out.mode == "RGB"
    # Brain-folder fallback when response omits the path
    out2 = await editor.generate("BRAIN_FALLBACK", (1024, 1024))
    assert out2.size == (1024, 1024)
    # Image edit writes and cleans up its temporary reference PNG
    out3 = await editor.edit(Image.new("RGB", (64, 64), "white"), "translate SFX", (1024, 1536))
    assert out3.size == (1024, 1536)
    # Failures surface cleanly as AgentError
    with pytest.raises(AgentError, match="quota"):
        await editor.generate("FAIL_NOW", (1024, 1024))

    # AgentService.image_editor() falls back to Antigravity when installed & listed, below Cloud and ChatGPT.
    agents = AgentService(workspace)
    monkeypatch.setattr(agents.chatgpt, "signed_in", lambda: False)
    monkeypatch.setattr(cloud, "image_access", lambda: Availability.no("no cloud"))
    monkeypatch.setattr(agents.models.cli, "installed", lambda: [CliAgentSpec("antigravity", "Antigravity", ("agy", "acp"))])
    agents.models._listing = None
    assert await agents.image_editor() is None
    agents.models._listing = {"at": time.time(), "key": "k", "models": [{"id": "antigravity:gemini", "provider": "antigravity", "model": "gemini", "name": "Gemini", "provider_name": "Antigravity", "source": "subscription", "vision": True}]}
    assert isinstance(await agents.image_editor(), AntigravityImageEditor)
    # Signed-out/errored status disables Antigravity fallback
    agents.models.cli.status["antigravity"] = "not signed in"
    assert await agents.image_editor() is None
    agents.models.cli.status.clear()
    monkeypatch.setattr(cloud, "image_access", lambda: Availability.yes())
    assert isinstance(await agents.image_editor(), UrakatsuCloudImageEditor)
    monkeypatch.setattr(agents.chatgpt, "signed_in", lambda: True)
    assert isinstance(await agents.image_editor(), ChatGptImageEditor)
    await agents.close()
