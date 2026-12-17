"""What happened in one episode: messages and tool calls, in order.

The policy checkers and the reward read only this record (plus the task's
facts), never the live agent. So any agent, including scripted floors and
replays from a log file, can be scored the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from stromdesk.domain import Database, Language
from stromdesk.tools import Desk, ToolCall


@dataclass
class Message:
    role: Literal["customer", "agent"]
    text: str
    calls_before: int  # tool calls made before this message, to order messages and calls
    language: Language | None = None  # set for customer messages by the task's customer
    heard: str | None = None  # voice track: the transcript the agent got instead of `text`
    tags: tuple[str, ...] = ()  # what the caller did here, for the checkers (benchmark v0.2)


@dataclass
class Episode:
    today: date
    db_before: Database
    desk: Desk
    messages: list[Message] = field(default_factory=list)
    # Working notes (ADR-0023): tool calls made before the note, and its text. Never scored.
    notes: list[tuple[int, str]] = field(default_factory=list)

    @property
    def calls(self) -> list[ToolCall]:
        return self.desk.log

    @property
    def db_after(self) -> Database:
        return self.desk.db

    def say(
        self,
        role: Literal["customer", "agent"],
        text: str,
        language: Language | None = None,
        heard: str | None = None,
    ):
        self.messages.append(Message(role, text, len(self.desk.log), language, heard))

    def agent_messages(self) -> list[Message]:
        return [m for m in self.messages if m.role == "agent"]

    @classmethod
    def start(cls, db: Database, today: date) -> Episode:
        """Begin an episode on a copy of `db`, keeping the original for comparison."""
        return cls(today=today, db_before=db.copy(), desk=Desk(db.copy(), today))
