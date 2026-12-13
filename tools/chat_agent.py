"""Resume chatbot backed by Claude.

The knowledge base (resume, CV, thesis synopsis, FAQ) is ~10k tokens, small enough to
send in full with every request. That replaces the old FAISS + OpenAI-embeddings
retrieval: no index to rebuild, and no retrieval misses. The system prompt and
documents are a stable prefix, so prompt caching makes repeat questions cheap.

The model is read from ``CHATBOT_MODEL`` so a future model change is
``heroku config:set CHATBOT_MODEL=...``, not a code deploy.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anthropic

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_EFFORT = "low"  # chat Q&A over a fixed document set doesn't need deep reasoning


def load_knowledge_base(documents_info: dict, repo_path: str | os.PathLike = ".") -> str:
    """Concatenate every .txt file listed in documents_info into one tagged string."""
    parts = []
    for name, info in documents_info.items():
        directory = Path(repo_path) / info["directory_path"]
        for path in sorted(directory.glob("**/*.txt")):
            text = path.read_text(encoding="utf-8").strip()
            parts.append(f'<document source="{name}/{path.name}">\n{text}\n</document>')
    if not parts:
        raise FileNotFoundError("No .txt documents found for the knowledge base.")
    return "\n\n".join(parts)


@dataclass
class ChatAgent:
    """Callable with the same shape as the old AgentExecutor: ``agent({"input": q})``."""

    system_prompt: str
    knowledge_base: str
    memory: Any = None  # tools.session_history.DynamoDBHistory; set per request by app.py
    model: str = field(default_factory=lambda: os.environ.get("CHATBOT_MODEL", DEFAULT_MODEL))
    effort: str = field(default_factory=lambda: os.environ.get("CHATBOT_EFFORT", DEFAULT_EFFORT))
    max_tokens: int = 2000
    history_messages: int = 20
    client: Any = None

    def __post_init__(self) -> None:
        if self.client is None:
            # Heroku's router drops requests at 30 s, so fail fast rather than retry long.
            self.client = anthropic.Anthropic(timeout=25.0, max_retries=1)

    def _system(self) -> list[dict]:
        return [
            {"type": "text", "text": self.system_prompt},
            {
                "type": "text",
                "text": "Answer only from these documents. If they don't cover the "
                        "question, say so.\n\n" + self.knowledge_base,
                "cache_control": {"type": "ephemeral"},
            },
        ]

    def _history(self) -> list[dict]:
        if self.memory is None:
            return []
        out = self.memory.messages()[-self.history_messages:]
        while out and out[0]["role"] != "user":  # the API requires a user turn first
            out.pop(0)
        return out

    def __call__(self, inputs: dict) -> dict:
        query = inputs["input"]
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self._system(),
            messages=[*self._history(), {"role": "user", "content": query}],
            output_config={"effort": self.effort},
        )
        if response.stop_reason == "refusal":
            answer = "Sorry, I can't help with that question."
        else:
            answer = "".join(b.text for b in response.content if b.type == "text").strip()
        logger.info(
            "claude usage: in=%s cache_read=%s cache_write=%s out=%s",
            response.usage.input_tokens,
            getattr(response.usage, "cache_read_input_tokens", None),
            getattr(response.usage, "cache_creation_input_tokens", None),
            response.usage.output_tokens,
        )
        if self.memory is not None:
            self.memory.add_turn(query, answer)
        return {"output": answer}
