"""`techdesk ask` / `chat` end to end with the real wiring and a fake LLM (TC-CLI-03, UC-06/07).

Everything is real except the model: `open_agent` starts the actual MCP server as a stdio
subprocess and uses the SQLite checkpointer. Only `make_chat_model` is replaced, so these
tests make 0 Groq requests.
"""

import re

import pytest
from typer.testing import CliRunner

import techdesk.agent as agent_module
from techdesk import cli
from techdesk.config import MissingApiKeyError, Settings
from tests.fakes import ScriptedChatModel, answer, tool_call

runner = CliRunner()
TICKET = {
    "title": "E42 persists after update",
    "description": "SDK 2.1 on K1. Updated NPU firmware, E42 again on boot.",
    "severity": "high",
}


@pytest.fixture
def fake_llm(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> ScriptedChatModel:
    llm = ScriptedChatModel()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(agent_module, "make_chat_model", lambda s: llm)
    # The MCP child process reads TECHDESK_* from the environment we forward to it.
    monkeypatch.setenv("TECHDESK_TICKETS_DB", str(settings.tickets_db))
    monkeypatch.setenv("TECHDESK_QDRANT_PATH", str(settings.qdrant_path))
    return llm


def test_ask_needs_confirmation_first(fake_llm) -> None:  # TC-CLI-03
    result = runner.invoke(cli.app, ["ask", "What is 2+2?"], input="n\n")
    assert result.exit_code == 1
    assert "up to 6 LLM requests for this question" in result.output
    assert "No requests were made" in result.output
    assert fake_llm.calls == []


def test_ask_with_tool_and_answer(fake_llm) -> None:
    fake_llm.script.extend(
        [tool_call("calculator", {"expression": "10 / (450/1000*5)"}), answer("About 4.44 h.")]
    )
    result = runner.invoke(cli.app, ["ask", "Battery life?", "--yes", "--thread", "abc"])
    assert result.exit_code == 0, result.output
    assert "About 4.44 h." in result.output
    assert "[2 LLM request(s) · thread abc]" in result.output
    assert "techdesk ask --thread abc" in result.output
    assert "4.4444444444" in fake_llm.calls[1]["messages"][-1].content[0]["text"]  # via MCP


def test_ask_ticket_approved(fake_llm, settings) -> None:  # UC-07
    def confirm_id(messages, tools_bound):
        found = re.search(r"TD-\d{4}", str(messages[-1].content))
        assert found, messages[-1].content
        return answer("Created " + found.group(0))

    fake_llm.script.extend([tool_call("create_ticket", TICKET), confirm_id])
    result = runner.invoke(cli.app, ["ask", "Open a ticket", "-y"], input="y\n")
    assert result.exit_code == 0, result.output
    assert "Ticket draft (needs your approval)" in result.output
    assert "Created TD-0001" in result.output
    assert settings.tickets_db.exists()


def test_ask_ticket_rejected(fake_llm, settings) -> None:
    fake_llm.script.extend([tool_call("create_ticket", TICKET), answer("Not created.")])
    result = runner.invoke(cli.app, ["ask", "Open a ticket", "-y"], input="n\nduplicate\n")
    assert result.exit_code == 0, result.output
    assert "Not created." in result.output
    assert "duplicate" in str(fake_llm.calls[-1]["messages"][-1].content)
    assert not settings.tickets_db.exists()  # the store was never even opened


def test_paused_thread_is_resumed_after_a_crash(fake_llm, settings) -> None:  # UC-06 + UC-07
    fake_llm.script.extend([tool_call("create_ticket", TICKET)])
    # No answer to the approval prompt: the process aborts while the graph is paused.
    crashed = runner.invoke(cli.app, ["ask", "Open a ticket", "-y", "-t", "t9"], input="")
    assert crashed.exit_code != 0
    assert not settings.tickets_db.exists()

    fake_llm.script.extend([answer("Ticket done."), answer("Status: open.")])
    again = runner.invoke(cli.app, ["ask", "And its status?", "-y", "-t", "t9"], input="y\n")
    assert again.exit_code == 0, again.output
    assert "still waiting for a ticket approval" in again.output
    assert "Status: open." in again.output
    assert settings.tickets_db.exists()


def test_chat_two_turns_then_exit(fake_llm) -> None:  # UC-05
    fake_llm.script.extend([answer("8 TOPS."), answer("4 TOPS in low-power mode.")])
    result = runner.invoke(
        cli.app, ["chat", "-y", "-t", "c1"], input="NPU TOPS?\nAnd low-power?\nexit\n"
    )
    assert result.exit_code == 0, result.output
    assert "8 TOPS." in result.output and "4 TOPS in low-power mode." in result.output
    assert result.output.count("[1 LLM request(s) · thread c1]") == 2  # budget per question
    assert "Resume with: techdesk chat --thread c1" in result.output
    second = [str(m.content) for m in fake_llm.calls[1]["messages"]]
    assert "NPU TOPS?" in second  # memory across turns


def test_missing_key_fails_cleanly(settings, monkeypatch) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    def no_key(s: Settings) -> None:
        raise MissingApiKeyError("GROQ_API_KEY is not set.")

    monkeypatch.setattr(agent_module, "make_chat_model", no_key)
    result = runner.invoke(cli.app, ["ask", "hi", "-y"])
    assert result.exit_code == 1
    assert "GROQ_API_KEY is not set" in result.output


def test_max_steps_setting_caps_requests(fake_llm, settings, monkeypatch) -> None:
    monkeypatch.setattr(settings, "max_steps", 1)
    fake_llm.script.extend([tool_call("calculator", {"expression": "1+1"}), answer("never")])
    result = runner.invoke(cli.app, ["ask", "hi", "-y"])
    assert "up to 1 LLM requests" in result.output
    assert result.exit_code == 0 and "[1 LLM request(s)" in result.output
    assert len(fake_llm.calls) == 1 and fake_llm.calls[0]["tools_bound"] is False


def test_budget_exceeded_stops_cleanly(settings, monkeypatch) -> None:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def spent(s, budget, llm=None):
        budget.charge(budget.limit)  # spend it all, then the agent asks for one more
        budget.charge()
        yield

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "open_agent", spent)
    result = runner.invoke(cli.app, ["ask", "hi", "-y"])
    assert result.exit_code == 1
    assert "Stopped: LLM request budget spent (6/6)" in result.output
