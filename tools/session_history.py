"""Chat history in DynamoDB, in the same item format LangChain's
DynamoDBChatMessageHistory wrote, so existing sessions keep working.

Item: {"SessionId": <id>, "History": [{"type": "human"|"ai", "data": {"content": ...}}, ...]}
"""

from __future__ import annotations

import logging
from typing import Any

from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)

_ROLE = {"human": "user", "ai": "assistant"}


def _entry(kind: str, content: str) -> dict:
    return {"type": kind, "data": {"content": content, "additional_kwargs": {}, "type": kind, "example": False}}


class DynamoDBHistory:
    def __init__(self, table: Any, session_id: str, primary_key_name: str = "SessionId"):
        self.table = table
        self.key = {primary_key_name: session_id}

    def _items(self) -> list[dict]:
        try:
            response = self.table.get_item(Key=self.key)
        except ClientError as err:
            logger.error("DynamoDB get_item failed: %s", err)
            return []
        return list(response.get("Item", {}).get("History", []))

    def messages(self) -> list[dict]:
        """History as Messages API turns: [{"role": "user"|"assistant", "content": str}]."""
        out = []
        for item in self._items():
            role = _ROLE.get(item.get("type"))
            content = (item.get("data") or {}).get("content")
            if role and content:
                out.append({"role": role, "content": content})
        return out

    def add_turn(self, query: str, answer: str) -> None:
        history = self._items() + [_entry("human", query), _entry("ai", answer)]
        try:
            self.table.put_item(Item={**self.key, "History": history})
        except ClientError as err:
            logger.error("DynamoDB put_item failed: %s", err)


class InMemoryHistory:
    """Same interface, for tests and local runs without AWS."""

    def __init__(self) -> None:
        self._msgs: list[dict] = []

    def messages(self) -> list[dict]:
        return list(self._msgs)

    def add_turn(self, query: str, answer: str) -> None:
        self._msgs += [{"role": "user", "content": query}, {"role": "assistant", "content": answer}]
