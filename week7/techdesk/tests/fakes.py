"""Test doubles for the agent: a scripted chat model (0 LLM calls).

``ScriptedChatModel`` returns pre-written replies in order and records every call (the
messages it was sent and whether tools were bound). A script item can be:

- an ``AIMessage`` (returned as-is), or
- a callable ``(messages, tools_bound) -> AIMessage`` for replies that depend on the input
  (e.g. "always call a tool while tools are bound", for the step-limit test).

``bind_tools`` returns a copy that shares the same script and call log, like a real model.
"""

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field, SkipValidation

Reply = AIMessage | Callable[[list[BaseMessage], bool], AIMessage]


class ScriptedChatModel(BaseChatModel):
    # SkipValidation: pydantic would otherwise try to turn the callables into AIMessages.
    script: SkipValidation[list[Reply]] = Field(default_factory=list)
    calls: list[dict[str, Any]] = Field(default_factory=list)
    tools_bound: bool = False

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedChatModel":
        # Shallow copy: the script and call log are shared with the original.
        return self.model_copy(update={"tools_bound": True})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append({"messages": list(messages), "tools_bound": self.tools_bound})
        if not self.script:
            reply: AIMessage = AIMessage(content="(script exhausted)")
        else:
            item = self.script.pop(0)
            reply = item(messages, self.tools_bound) if callable(item) else item
        return ChatResult(generations=[ChatGeneration(message=reply)])


def tool_call(name: str, args: dict[str, Any], call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def answer(text: str) -> AIMessage:
    return AIMessage(content=text)
