"""Coding-agent subscriptions over ACP: model listing, MCP tool calls through the turn, permissions."""

import json
import sys
from pathlib import Path

import pytest

from urakatsu.agents import cli_agents
from urakatsu.agents.cli_agents import CliAgentBackend, CliAgents, CliAgentSpec, listed_models
from urakatsu.agents.messages import Message, ReasoningDelta, TextDelta, ToolCallRequest, ToolSpec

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


def test_listed_models_reads_both_shapes():
    assert listed_models({"models": {"availableModels": [{"modelId": "a", "name": "A"}]}}) == [("a", "A")]
    grouped = {"configOptions": [{"category": "model", "options": [{"group": "g", "options": [{"value": "b", "name": "B"}]}]}]}
    assert listed_models(grouped) == [("b", "B")]


def test_missing_cli_is_not_offered(monkeypatch):
    monkeypatch.setattr(cli_agents.shutil, "which", lambda name: None)
    assert CliAgents().installed() == []
