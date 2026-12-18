"""The environment of benchmark v0.2: the interface of `stromdesk.env` with the parts of v0.2.

    from stromdesk.v02.env import StromdeskEnv
    env, messages = stromdesk.env.start(seed, env_class=StromdeskEnv)

`evaluate.run_batch(..., env_class=StromdeskEnv)` and TRL's `environment_factory` work the same way.
"""

from __future__ import annotations

from typing import Any

from stromdesk import env as v01
from stromdesk.episode import Episode
from stromdesk.reward import Score
from stromdesk.v02.checks import score
from stromdesk.v02.customer import ScriptedCustomer
from stromdesk.v02.rules import policy_text
from stromdesk.v02.tasks import Task, generate_task
from stromdesk.v02.tools import SPEC, Desk

MAX_TOOL_CALLS = 40
SYSTEM = {
    "de": "Du bist der KI-Assistent im Kundenservice von Musterwerk Energie, einem "
    "Stromversorger. Heute ist der {today}. Halte dich an die folgende Richtlinie. Sprich mit "
    "dem Kunden über das Werkzeug reply_to_customer. Verabschiede dich am Ende des Gesprächs mit "
    "einer Antwort ohne Werkzeug.\n\n{policy}",
    "en": "You are the AI assistant in the customer service of Musterwerk Energie, an "
    "electricity supplier. Today is {today}. Follow the policy below. Talk to the customer "
    "through the reply_to_customer tool. At the end of the contact, say goodbye with an answer "
    "without a tool.\n\n{policy}",
}


def prompt(task: Task, opening: str) -> list[dict[str, str]]:
    lang = task.language
    system = SYSTEM[lang].format(today=task.today.isoformat(), policy=policy_text(lang, task.rules))
    return [{"role": "system", "content": system}, {"role": "user", "content": opening}]


class StromdeskEnv(v01.StromdeskEnv):
    """One customer contact of benchmark v0.2."""

    customer_factory: Any = ScriptedCustomer
    max_tool_calls = MAX_TOOL_CALLS
    plain_answer_ends = False  # the caller answers every message, whatever its channel (ADR-0026)
    id_attempts: int | None = None  # replaces the drawn limit of P2 (EXP-023)

    def reset(self, **kwargs) -> str | None:
        self.task = generate_task(int(kwargs["task_seed"]), self.id_attempts)
        self.customer = self.customer_factory(self.task)
        db = self.task.db
        self.episode = Episode(
            self.task.today, db.copy(), Desk(db.copy(), self.task.today, self.task.faults)
        )
        self.episode.say("customer", self.customer.opening(), self.task.language)
        self.closed = False
        self.result: Score | None = None
        return None

    def _wants_an_answer(self, text: str) -> bool:
        return True  # this caller reacts to everything, and hangs up after a goodbye

    def _score(self) -> Score:
        return score(self.episode, self.task)

    def _prompt(self) -> list[dict[str, str]]:
        return prompt(self.task, self.episode.messages[0].text)

    def check_authorisation(self, customer_id: str, person_name: str) -> str:
        return self._call(
            "check_authorisation", {"customer_id": customer_id, "person_name": person_name}
        )

    def transfer_to_human(self, reason: str, summary: str, customer_id: str | None = None) -> str:
        return super().transfer_to_human(reason, summary, customer_id)


def _docstring(name: str) -> str:
    desc, params = SPEC[name]
    return "\n".join([desc["en"], "", "Args:", *(f"    {p}: {d['en']}" for p, _, _, d in params)])


for _name in ("check_authorisation", "transfer_to_human"):
    getattr(StromdeskEnv, _name).__doc__ = _docstring(_name)

TOOL_NAMES = (*SPEC, "reply_to_customer")
StromdeskEnv.tool_names = TOOL_NAMES


def dataset_rows(seeds: list[int]) -> list[dict[str, Any]]:
    """Rows for a TRL dataset: the prompt and the seed that `reset` regenerates the task from."""
    rows = []
    for seed in seeds:
        task = generate_task(seed)
        rows.append({"prompt": prompt(task, ScriptedCustomer(task).opening()), "task_seed": seed})
    return rows
