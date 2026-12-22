"""Request budget, model factory and agent helpers (NFR-1). No network."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import SecretStr

from techdesk.agent import mcp_server_env
from techdesk.agent.nodes import AgentNodes, citations_from, structured_result, text_of
from techdesk.agent.state import merge_unique
from techdesk.config import MissingApiKeyError, Settings
from techdesk.llm import BudgetExceededError, RequestBudget, estimate_requests, make_chat_model
from tests.fakes import ScriptedChatModel


def test_budget_charges_and_refuses_without_spending() -> None:
    budget = RequestBudget(2)
    budget.charge()
    assert (budget.used, budget.remaining) == (1, 1)
    with pytest.raises(BudgetExceededError, match="1/2"):
        budget.charge(2)
    assert budget.used == 1  # a refused charge reserves nothing
    budget.charge()
    with pytest.raises(BudgetExceededError):
        budget.charge()
    budget.reset()
    assert budget.remaining == 2
    with pytest.raises(ValueError):
        RequestBudget(-1)


def test_estimate_is_worst_case(settings: Settings) -> None:
    assert estimate_requests(1, settings) == settings.max_steps == 6
    assert estimate_requests(40, settings) == 240


def test_make_chat_model_needs_a_key(settings: Settings, monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(MissingApiKeyError):
        make_chat_model(settings)


def test_make_chat_model_is_configured_offline(settings: Settings) -> None:
    settings.groq_api_key = SecretStr("gsk_test_not_real")
    model = make_chat_model(settings)  # constructing makes no request
    assert model.model_name == "openai/gpt-oss-120b"  # type: ignore[attr-defined]
    assert model.temperature < 1e-6  # type: ignore[attr-defined]  # langchain-groq maps 0 to 1e-8
    assert model.max_tokens == settings.max_tokens_per_reply  # type: ignore[attr-defined]
    assert model.rate_limiter is not None
    assert "gsk_test_not_real" not in repr(model)  # the key is a SecretStr


def test_mcp_child_env_forwards_settings_but_not_secrets(monkeypatch) -> None:
    monkeypatch.setenv("TECHDESK_TICKETS_DB", "/srv/techdesk/x.sqlite")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly_secret")
    env = mcp_server_env()
    assert env["TECHDESK_TICKETS_DB"] == "/srv/techdesk/x.sqlite"
    assert "GROQ_API_KEY" not in env and "TAVILY_API_KEY" not in env
    assert "PATH" in env


def test_merge_unique_keeps_order() -> None:
    assert merge_unique(["a", "b"], ["b", "c", "a", "d"]) == ["a", "b", "c", "d"]
    assert merge_unique([], []) == []


def test_text_of_handles_strings_and_blocks() -> None:
    assert text_of(HumanMessage("hi")) == "hi"
    blocks = AIMessage(content=[{"type": "text", "text": "a"}, "b", {"type": "image"}])
    assert text_of(blocks) == "ab"


def test_structured_result_prefers_artifact_then_json() -> None:
    with_artifact = ToolMessage(
        content="ignored", tool_call_id="1", artifact={"structured_content": {"found": True}}
    )
    assert structured_result(with_artifact) == {"found": True}
    json_only = ToolMessage(content='{"found": false}', tool_call_id="2")
    assert structured_result(json_only) == {"found": False}
    assert structured_result(ToolMessage(content="not json", tool_call_id="3")) is None
    assert structured_result(ToolMessage(content="[1, 2]", tool_call_id="4")) is None


def test_citations_only_from_found_results() -> None:
    found = ToolMessage(
        content="",
        tool_call_id="1",
        artifact={
            "structured_content": {
                "found": True,
                "results": [{"citation": "a.md § X"}, {"citation": "b.md § Y"}, {}],
            }
        },
    )
    assert citations_from(found) == ["a.md § X", "b.md § Y"]
    nothing = ToolMessage(content='{"found": false, "results": []}', tool_call_id="2")
    assert citations_from(nothing) == []


def test_nodes_reject_zero_steps() -> None:
    with pytest.raises(ValueError, match="max_steps"):
        AgentNodes(ScriptedChatModel(), [], max_steps=0, max_input_chars=10)
