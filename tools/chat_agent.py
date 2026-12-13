"""Minimal tool-calling chat agent over the OpenAI Chat Completions API.

Replaces the LangChain 0.0.315 ``OpenAIFunctionsAgent``, which relies on the legacy
``functions`` parameter and on the retired ``gpt-4-1106-preview`` model. The FAISS
retrievers and the LangChain chat-message memory are reused unchanged; only the LLM
call goes through plain HTTP, so it does not depend on the pinned ``openai==0.28``
SDK's view of which request parameters exist.

The model is read from ``OPENAI_MODEL`` so a future model retirement is a config
change (``heroku config:set OPENAI_MODEL=...``), not a code deploy.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

import requests
from langchain.schema.messages import AIMessage, BaseMessage, HumanMessage

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_REASONING_EFFORT = "none"
CHAT_COMPLETIONS_URL = "https://api.openai.com/v1/chat/completions"


class ChatAgentError(RuntimeError):
    """Raised when the model call fails or the tool loop does not finish."""


@dataclass
class RetrieverTool:
    name: str
    description: str
    retriever: Any  # langchain BaseRetriever
    max_chars: int = 6000

    def spec(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query."}
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        }

    def run(self, query: str) -> str:
        docs = self.retriever.get_relevant_documents(query)
        text = "\n\n".join(d.page_content for d in docs)
        return text[: self.max_chars] or "No relevant documents found."


@dataclass
class ChatAgent:
    """Callable with the same shape as the old AgentExecutor: ``agent({"input": q})``."""

    tools: list[RetrieverTool]
    system_prompt: str
    memory: Any = None  # langchain ConversationBufferMemory; set per request by app.py
    model: str = field(default_factory=lambda: os.environ.get("OPENAI_MODEL", DEFAULT_MODEL))
    reasoning_effort: str | None = field(
        default_factory=lambda: os.environ.get("OPENAI_REASONING_EFFORT", DEFAULT_REASONING_EFFORT) or None
    )
    max_iterations: int = 4
    request_timeout: float = 20.0
    max_completion_tokens: int = 1200
    history_messages: int = 20

    def _history(self) -> list[dict]:
        if self.memory is None:
            return []
        msgs: list[BaseMessage] = self.memory.chat_memory.messages[-self.history_messages:]
        out = []
        for m in msgs:
            if isinstance(m, HumanMessage):
                out.append({"role": "user", "content": m.content})
            elif isinstance(m, AIMessage) and m.content:
                out.append({"role": "assistant", "content": m.content})
        return out

    def _complete(self, messages: list[dict]) -> dict:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": [t.spec() for t in self.tools],
            "max_completion_tokens": self.max_completion_tokens,
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        resp = requests.post(
            CHAT_COMPLETIONS_URL,
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            json=body,
            timeout=self.request_timeout,
        )
        if resp.status_code != 200:
            raise ChatAgentError(f"OpenAI {resp.status_code}: {resp.text[:500]}")
        return resp.json()["choices"][0]["message"]

    def __call__(self, inputs: dict) -> dict:
        query = inputs["input"]
        tools_by_name = {t.name: t for t in self.tools}
        messages = [{"role": "system", "content": self.system_prompt}, *self._history(),
                    {"role": "user", "content": query}]

        for _ in range(self.max_iterations):
            msg = self._complete(messages)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                answer = msg.get("content") or ""
                if self.memory is not None:
                    self.memory.save_context({"input": query}, {"output": answer})
                return {"output": answer}

            messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": tool_calls})
            for call in tool_calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                    tool = tools_by_name[name]
                    result = tool.run(str(args.get("query", query)))
                except Exception as exc:  # surface tool errors to the model, don't crash
                    logger.exception("Tool %s failed", name)
                    result = f"Tool error: {exc}"
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})

        raise ChatAgentError("Tool loop did not finish within max_iterations.")
