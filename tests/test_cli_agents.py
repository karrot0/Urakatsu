"""Coding-agent subscriptions over ACP: model listing, MCP tool calls through the turn, permissions."""

import json
import sys
from pathlib import Path

import pytest

from urakatsu.agents import cli_agents
from urakatsu.agents.cli_agents import CliAgentBackend, CliAgents, CliAgentSpec, listed_models
from urakatsu.agents.messages import Message, ReasoningDelta, TextDelta, ToolCallRequest, ToolSpec

MUSE = cli_agents.CLI_AGENTS["muse"]  # read here: conftest empties the table for each test
FAKE = Path(__file__).parent / "agents_fixtures" / "fake_acp_agent.py"
TOOLS = [ToolSpec("get_page_count", "How many pages.", {"type": "object", "properties": {}})]


@pytest.fixture
def fake_agent(monkeypatch, isolated_home):
    spec = CliAgentSpec("fake", "Fake CLI", (sys.executable, str(FAKE)))
    monkeypatch.setitem(cli_agents.CLI_AGENTS, "fake", spec)
    return spec


async def run_turn(backend, messages):
    """What ``session.run_turn`` does with a backend: steps until no tool calls, running each tool."""
    thoughts = []
    for _ in range(5):
        text, calls = [], []
        async for event in backend.stream("Be brief.", messages, TOOLS):
            if isinstance(event, TextDelta):
                text.append(event.text)
            elif isinstance(event, ReasoningDelta):
                thoughts.append(event.text)
            elif isinstance(event, ToolCallRequest):
                calls.append(event)
        messages.append(Message("assistant", "".join(text)))
        if not calls:
            return "".join(text), thoughts
        for call in calls:
            assert call.name == "get_page_count"
            messages.append(Message("tool", json.dumps({"count": 37}), tool_call_id=call.id, name=call.name))
    raise AssertionError("the turn did not end")


async def test_lists_models_from_config_options(fake_agent):
    agents = CliAgents()
    try:
        assert await agents.list_models("fake") == [("fake/large", "Fake / Large"), ("fake/small", "Fake / Small")]
    finally:
        await agents.close()


async def test_tool_call_goes_through_the_turn_and_permissions_are_sorted(fake_agent):
    agents = CliAgents()
    try:
        backend = CliAgentBackend(agents, "fake", "fake/small", "fake:fake/small")
        messages = [Message("user", "How many pages?")]
        reply, thoughts = await run_turn(backend, messages)
        summary = json.loads(reply)
        assert summary["model"] == "fake/small"
        assert summary["own"] == "yes"  # Urakatsu's own tool is allowed
        assert summary["shell"] == "no"  # the CLI's shell is refused
        assert summary["tools"] == ["get_page_count"]
        assert json.loads(summary["result"]) == {"count": 37}
        assert any("refused" in t for t in thoughts)
        # A follow-up reuses the session and sends only the new message.
        messages.append(Message("user", "And again?"))
        reply, _ = await run_turn(CliAgentBackend(agents, "fake", "fake/small", "fake:fake/small"), messages)
        assert json.loads(reply)["prompts"] == 2
        assert json.loads(reply)["first"] == "And again?"
    finally:
        await agents.close()


@pytest.mark.parametrize("mode, expected", [("allowAll", "allowAll"), ("default", "ask")])
async def test_session_gets_the_spec_mode_when_the_cli_offers_it(monkeypatch, isolated_home, mode, expected):
    monkeypatch.setitem(cli_agents.CLI_AGENTS, "fake", CliAgentSpec("fake", "Fake CLI", (sys.executable, str(FAKE)), mode=mode))
    agents = CliAgents()
    try:
        reply, _ = await run_turn(CliAgentBackend(agents, "fake", "fake/small", "fake:fake/small"), [Message("user", "How many pages?")])
        assert json.loads(reply)["mode"] == expected
    finally:
        await agents.close()


def test_muse_runs_without_approval_only_because_it_has_no_tools_of_its_own():
    """``allowAll`` is safe only while the command line limits Muse to Urakatsu's MCP tools."""
    assert MUSE.mode == "allowAll"
    assert 'run.toolset=["mcp__urakatsu__*"]' in MUSE.command
    assert {"--disable-shell", "--disable-write", "--trust-workspace"} <= set(MUSE.command)


def test_listed_models_reads_both_shapes():
    assert listed_models({"models": {"availableModels": [{"modelId": "a", "name": "A"}]}}) == [("a", "A")]
    grouped = {"configOptions": [{"category": "model", "options": [{"group": "g", "options": [{"value": "b", "name": "B"}]}]}]}
    assert listed_models(grouped) == [("b", "B")]


def test_missing_cli_is_not_offered(monkeypatch):
    monkeypatch.setattr(cli_agents.shutil, "which", lambda name: None)
    assert CliAgents().installed() == []


def test_owns_recognises_every_cli_naming(monkeypatch, tmp_path):
    """Permission titles differ per CLI and per version; Antigravity 1.5 drops the server name."""
    cache = tmp_path / "mcp"
    (cache / "blender").mkdir(parents=True)
    (cache / "blender" / "get_scene_info.json").write_text("{}")
    (cache / "urakatsu").mkdir()
    (cache / "urakatsu" / "get_scene_info.json").write_text("{}")
    monkeypatch.setattr(cli_agents, "ANTIGRAVITY_MCP_CACHE", (cache,))
    session = cli_agents.AcpSession(None, "s", "m", None)
    session.tools = TOOLS + [ToolSpec("get_scene_info", "Clashes with Blender's.", {"type": "object"})]

    for title in (
        "mcp__urakatsu__get_page_count",
        "mcp_urakatsu_get_page_count",
        "Run mcp_urakatsu_get_page_count",
        "urakatsu: get_page_count",
        "MCP Tool get_page_count",
    ):
        assert session.owns({"title": title}), title
    for title in ("MCP Tool run_shell", "Run shell command", "MCP Tool get_scene_info", "get_page_count"):
        assert not session.owns({"title": title}), title
