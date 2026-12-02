"""Small in-memory conversation memory for the /chat endpoint.

Stores the last few turns per conversation id so follow-up questions make
sense to the LLM layer. Nothing is persisted to disk.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Any

Message = dict[str, Any]


@dataclass(frozen=True)
class ConversationTurn:
    role: str
    content: str

    def as_message(self) -> Message:
        return {"role": self.role, "content": self.content}


class ConversationStore:
    """Bounded store of recent turns, keyed by conversation id."""

    def __init__(self, max_turns: int = 10, max_conversations: int = 500) -> None:
        self.max_turns = max_turns
        self.max_conversations = max_conversations
        self._store: OrderedDict[str, list[ConversationTurn]] = OrderedDict()
        self._lock = Lock()

    def history(self, conversation_id: str | None) -> list[Message]:
        if not conversation_id:
            return []
        with self._lock:
            turns = self._store.get(conversation_id, [])
            return [turn.as_message() for turn in turns]

    def add(self, conversation_id: str, role: str, content: str) -> None:
        with self._lock:
            turns = self._store.setdefault(conversation_id, [])
            turns.append(ConversationTurn(role, content))
            del turns[: -self.max_turns]
            self._store.move_to_end(conversation_id)
            while len(self._store) > self.max_conversations:
                self._store.popitem(last=False)

    def add_exchange(
        self, conversation_id: str, user_message: str, assistant_reply: str
    ) -> None:
        self.add(conversation_id, "user", user_message)
        self.add(conversation_id, "assistant", assistant_reply)

    def clear(self, conversation_id: str | None) -> bool:
        if not conversation_id:
            return False
        with self._lock:
            return self._store.pop(conversation_id, None) is not None
