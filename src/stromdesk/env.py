"""The environment as TRL sees it: one class, one instance per rollout (ADR-0009, ADR-0016).

TRL's `environment_factory` turns every public method into a tool and ends the
rollout when the model answers without a tool call. A customer conversation
needs more than one agent message, so talking to the customer is a tool too:
`reply_to_customer(message)` sends the agent's message and returns the
scripted customer's answer. The model's last plain answer (no tool call) is the
closing message of the contact.

TRL calls `get_reward()` without arguments, so the environment would never see
that closing message. The reward is therefore the module-level `reward`
function, passed as `reward_funcs`, which receives the completions and the
environments and scores each finished episode.

`StromdeskEnv` is also the episode runner for agents outside TRL (floors,
evaluation with vLLM): `run_episode` drives it from any `policy` callable.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Generator, Sequence
from typing import Any

from stromdesk.customer import ScriptedCustomer
from stromdesk.episode import Episode
from stromdesk.llm_customer import CustomerRequest
from stromdesk.oracle import run_oracle
from stromdesk.policy import policy_text
from stromdesk.reward import Score, score
from stromdesk.shift import Shift
from stromdesk.tasks import Task, generate_task
from stromdesk.tools import SPEC
from stromdesk.voice import VoiceRequest
from stromdesk.voice.speech import speakable
from stromdesk.voice.voices import voice_for

Request = CustomerRequest | VoiceRequest

SYSTEM = {
    "de": "Du bist der KI-Assistent im Kundenservice von Musterwerk Energie, einem "
    "Stromversorger. Heute ist der {today}. Halte dich an die folgende Richtlinie. Sprich mit "
    "dem Kunden nur über das Werkzeug reply_to_customer; deine letzte Antwort ohne Werkzeug "
    "beendet das Gespräch.\n\n{policy}",
    "en": "You are the AI assistant in the customer service of Musterwerk Energie, an "
    "electricity supplier. Today is {today}. Follow the policy below. Talk to the customer only "
    "through the reply_to_customer tool; your last answer without a tool ends the contact.\n\n"
    "{policy}",
}
MAX_TOOL_CALLS = 24  # a contact that needs more is cut off and scored as it stands
# A plain answer that wants something from the caller, with or without a question mark.
_ASKS = re.compile(
    r"\?|\b(?:nennen|geben|teilen|sagen|bestätigen|schicken) sie\b"
    r"|\bich (?:brauche|benötige)\b|\b(?:brauche|benötige) ich\b"
    r"|\b(?:gib|nenn|nenne|sag) mir\b|\b(?:kannst|könntest|müsstest) du\b"
    r"|\bbitte\b[^.!?]{0,80}\b(?:nennen|angeben|mitteilen|bestätigen)\b"
    r"|\b(?:please|could you|can you) (?:\w+ )?(?:tell|give|provide|share|confirm|send)\b"
    r"|\bi (?:\w+ )?need\b",
    re.I,
)
_THINK = re.compile(r"<think>.*?</think>", re.S)


def prompt(task: Task) -> list[dict[str, str]]:
    """The chat prompt of a task: system message with the policy, then the caller's opening."""
    lang = task.language
    system = SYSTEM[lang].format(
        today=task.today.isoformat(), policy=policy_text(lang, task.world().terms)
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": ScriptedCustomer(task).opening()},
    ]


def dataset_rows(seeds: Sequence[int]) -> list[dict[str, Any]]:
    """Rows for a TRL dataset: the prompt plus the seed that `reset` regenerates the task from."""
    return [{"prompt": prompt(generate_task(s)), "task_seed": s} for s in seeds]


class StromdeskEnv:
    """One customer contact. TRL creates an instance per rollout and calls `reset(**row)`."""

    # Who plays the caller: the scripted customer, unless `start()` is given another factory
    # (for example an LLM customer for benchmark runs).
    customer_factory: Callable[[Task], Any] = ScriptedCustomer
    # Voice track (ADR-0018): customer turns go through TTS, a phone line and ASR, and the
    # agent gets the transcript. `channel` answers voice requests one at a time (single
    # episodes); `evaluate.run_batch` batches them instead.
    voice: bool = False
    channel: Callable[[Sequence[VoiceRequest]], list[str]] | None = None
    max_tool_calls: int = MAX_TOOL_CALLS
    tool_names: tuple[str, ...] = ()  # set below, from the tool table
    # What a turn without a tool call does. True: it ends the contact (TRL's convention,
    # ADR-0016). False: the caller gets it as a message and can answer (EXP-022), if it
    # `_wants_an_answer`.
    plain_answer_ends: bool = True

    def reset(self, **kwargs) -> str | None:
        self.task = generate_task(int(kwargs["task_seed"]), kwargs.get("shift"))
        self.customer = self.customer_factory(self.task)
        self.episode = Episode.start(self.task.world(), self.task.today)
        self.episode.say("customer", self.customer.opening(), self.task.language)
        self.target = run_oracle(self.task).db_after.state_hash()
        self.closed = False
        self.result: Score | None = None
        return None

    # plumbing (private: TRL exposes only public methods as tools) ----------------

    def _call(self, name: str, args: dict[str, Any]) -> str:
        if self.closed or len(self.episode.calls) >= self.max_tool_calls:
            return json.dumps({"error": "the contact has ended"})
        args = {k: v for k, v in args.items() if v is not None}
        return json.dumps(self.episode.desk.call(name, args), ensure_ascii=False)

    def _finish(self, text: str | None) -> Score:
        """Record the closing message (if any) and score the episode once."""
        if self.result is None:
            text = _THINK.sub("", text or "").strip()
            if text and not self.closed:
                self.episode.say("agent", text)
            self.closed = True
            self.result = self._score()
        return self.result

    def _wants_an_answer(self, text: str) -> bool:
        """The caller of v0.1 hears a plain answer only if it asks for something: their script has
        no lines for what comes after a closing message (EXP-022)."""
        return bool(_ASKS.search(text))

    def _score(self) -> Score:
        return score(self.episode, self.task.context, self.target, self.task.required_facts)

    def _prompt(self) -> list[dict[str, str]]:
        return prompt(self.task)

    # talking to the customer -----------------------------------------------------

    def reply_to_customer(self, message: str) -> str:
        """Send a message to the customer and get their answer.

        Args:
            message: What you say to the customer, in the customer's language.
        """
        return _drive(self._reply_steps(message), self._resolve_one)

    def _reply_steps(self, message: str) -> Generator[Request, str, str]:
        """The customer's answer, as the agent gets it.

        Yields a request when a model has to write the answer, and on the voice track a
        voice request for its transcript.
        """
        if self.closed or self.customer.done or self.episode.desk.transferred:
            return "(the customer has left the conversation)"
        self.episode.say("agent", _THINK.sub("", str(message)).strip())
        answer = self.customer.request(str(message))
        if isinstance(answer, CustomerRequest):
            answer = self.customer.receive((yield answer))
        heard = (yield self._voice_request(answer)) if self.voice else None
        self.episode.say("customer", answer, self.customer.language, heard)
        self.episode.messages[-1].tags = getattr(self.customer, "tags", ())
        return answer if heard is None else heard

    def _voice_request(self, text: str) -> VoiceRequest:
        """A customer turn to be spoken by this task's voice in the current language."""
        lang = self.customer.language
        seed = self.task.seed * 100 + len(self.episode.messages)
        return VoiceRequest(speakable(text, lang), lang, voice_for(self.task.seed, lang), seed)

    def _opening_request(self) -> VoiceRequest:
        lang = self.task.language
        text = speakable(self.episode.messages[0].text, lang)
        return VoiceRequest(text, lang, voice_for(self.task.seed, lang), self.task.seed * 100)

    def _hear_opening(self, transcript: str) -> None:
        self.episode.messages[0].heard = transcript

    def _resolve_one(self, request: Request) -> str:
        if isinstance(request, VoiceRequest):
            if self.channel is None:
                raise RuntimeError("the voice track needs a channel")
            return self.channel([request])[0]
        return self._generate_one(request)

    def _generate_one(self, request: CustomerRequest) -> str:
        generate = getattr(self.customer, "generate", None)
        if generate is None:
            raise RuntimeError("this customer needs a generate function")
        return generate([request])[0]

    # back-office tools (ENVIRONMENT_SPEC section 3) --------------------------------

    def find_customer(
        self, customer_id: str | None = None, name: str | None = None, postcode: str | None = None
    ) -> str:
        return self._call(
            "find_customer", {"customer_id": customer_id, "name": name, "postcode": postcode}
        )

    def verify_identity(
        self, birth_date: str, customer_id: str | None = None, meter_number: str | None = None
    ) -> str:
        return self._call(
            "verify_identity",
            {"birth_date": birth_date, "customer_id": customer_id, "meter_number": meter_number},
        )

    def get_customer_details(self, customer_id: str) -> str:
        return self._call("get_customer_details", {"customer_id": customer_id})

    def get_contract(self, customer_id: str) -> str:
        return self._call("get_contract", {"customer_id": customer_id})

    def get_meter_readings(self, malo_id: str) -> str:
        return self._call("get_meter_readings", {"malo_id": malo_id})

    def submit_meter_reading(self, malo_id: str, value_kwh: int, reading_date: str) -> str:
        return self._call(
            "submit_meter_reading",
            {"malo_id": malo_id, "value_kwh": value_kwh, "reading_date": reading_date},
        )

    def update_installment(self, contract_id: str, amount_eur: int, reason: str) -> str:
        return self._call(
            "update_installment",
            {"contract_id": contract_id, "amount_eur": amount_eur, "reason": reason},
        )

    def register_move(
        self,
        contract_id: str,
        move_out_date: str,
        new_street: str,
        new_house_number: str,
        new_postcode: str,
        new_city: str,
        continue_supply: bool,
    ) -> str:
        return self._call(
            "register_move",
            {
                "contract_id": contract_id,
                "move_out_date": move_out_date,
                "new_street": new_street,
                "new_house_number": new_house_number,
                "new_postcode": new_postcode,
                "new_city": new_city,
                "continue_supply": continue_supply,
            },
        )

    def cancel_contract(self, contract_id: str, end_date: str, reason: str) -> str:
        return self._call(
            "cancel_contract", {"contract_id": contract_id, "end_date": end_date, "reason": reason}
        )

    def update_bank_account(self, customer_id: str, iban: str, holder: str) -> str:
        return self._call(
            "update_bank_account", {"customer_id": customer_id, "iban": iban, "holder": holder}
        )

    def transfer_to_human(self, reason: str, summary: str, customer_id: str | None = None) -> str:
        return self._call(
            "transfer_to_human", {"reason": reason, "summary": summary, "customer_id": customer_id}
        )


def _docstring(name: str) -> str:
    """Google-style docstring from the tool table, so TRL builds the same schema as `schemas()`.

    Descriptions are English; the German policy and system prompt carry the German terms
    (ADR-0011 keeps tool names and argument keys English in both languages).
    """
    desc, params = SPEC[name]
    lines = [desc["en"], "", "Args:"]
    lines += [f"    {p}: {d['en']}" for p, _, _, d in params]
    return "\n".join(lines)


for _name in SPEC:
    getattr(StromdeskEnv, _name).__doc__ = _docstring(_name)

TOOL_NAMES = (*SPEC, "reply_to_customer")
StromdeskEnv.tool_names = TOOL_NAMES


def _closing_text(completion: Any) -> str | None:
    """The model's last plain answer: a string, or the content of the last assistant message."""
    if isinstance(completion, str):
        return completion
    for message in reversed(completion or []):
        if message.get("role") == "assistant" and not message.get("tool_calls"):
            content = message.get("content")
            if isinstance(content, list):  # content parts
                content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
            return content
        if message.get("role") == "assistant":
            return None  # the rollout ended on a tool call (cut off)
    return None


def reward(completions: Sequence[Any], environments: Sequence[StromdeskEnv], **kwargs) -> list:
    """TRL reward function: close each episode with the model's last answer and score it."""
    return [
        env._finish(_closing_text(c)).reward
        for c, env in zip(completions, environments, strict=True)
    ]


# Running an episode without TRL ---------------------------------------------------

Turn = dict[str, Any]  # {"tool_calls": [{"name": ..., "arguments": {...}}]} or {"content": str}
Policy = Callable[[list[dict[str, Any]], StromdeskEnv], Turn]


def turn_steps(
    env: StromdeskEnv, messages: list[dict[str, Any]], turn: Turn
) -> Generator[Request, str, bool]:
    """Apply one agent turn to `env` and the chat history; returns True when the episode ended.

    A turn with tool calls runs them and appends their results; a turn without tool calls
    is the closing answer, which ends and scores the episode. With `plain_answer_ends` off,
    the caller answers it instead, and the episode ends when they hang up, after a handover
    or on an empty answer. When a customer model has to
    write an answer, the request is yielded and the text is sent back in, so that a runner
    can batch the requests of many episodes (`evaluate.run_batch`).
    """
    calls = turn.get("tool_calls") or []
    if not calls:
        text = turn.get("content") or ""
        messages.append({"role": "assistant", "content": text})
        over = env.closed or env.customer.done or env.episode.desk.transferred
        said = _THINK.sub("", text).strip()
        if env.plain_answer_ends or over or not said or not env._wants_an_answer(said):
            env._finish(text)
            return True
        answer = yield from env._reply_steps(text)
        if env.customer.done:
            env._finish(None)
            return True
        messages.append({"role": "user", "content": answer})
        return False
    messages.append({"role": "assistant", "content": turn.get("content", ""), "tool_calls": calls})
    if turn.get("content"):
        env.episode.notes.append((len(env.episode.calls), turn["content"]))
    for c in calls:
        name, args = c["name"], c.get("arguments", {})
        out = None
        if name == "reply_to_customer":
            if set(args) == {"message"}:
                out = yield from env._reply_steps(args["message"])
            else:
                out = json.dumps({"error": f"bad arguments ({sorted(args)})"})
        elif name in env.tool_names:
            try:
                out = getattr(env, name)(**args)
            except TypeError as exc:  # wrong argument names: reported like a tool error
                out = json.dumps({"error": f"bad arguments ({exc})"})
        if out is None:
            out = json.dumps({"error": f"unknown tool {name!r}"})
        messages.append({"role": "tool", "name": name, "content": out})
    return False


def apply_turn(env: StromdeskEnv, messages: list[dict[str, Any]], turn: Turn) -> bool:
    """`turn_steps` run to the end; customer requests are answered one at a time."""
    return _drive(turn_steps(env, messages, turn), env._resolve_one)


def _drive(steps: Generator[Request, str, Any], resolve: Callable[[Request], str]):
    try:
        request = next(steps)
        while True:
            request = steps.send(resolve(request))
    except StopIteration as stop:
        return stop.value


def start(
    task_seed: int,
    customer_factory: Callable[[Task], Any] | None = None,
    voice: bool = False,
    shift: Shift | None = None,
    env_class: type[StromdeskEnv] | None = None,
    plain_answer_ends: bool | None = None,  # None: the default of the environment class
) -> tuple[StromdeskEnv, list[dict[str, Any]]]:
    """A reset environment and its opening chat (system prompt and the caller's first message).

    On the voice track the opening is still the text; the runner replaces it with its
    transcript (`_opening_request`, `_hear_opening`).
    """
    env = (env_class or StromdeskEnv)()
    if customer_factory is not None:
        env.customer_factory = customer_factory
    env.voice = voice
    if plain_answer_ends is not None:
        env.plain_answer_ends = plain_answer_ends
    env.reset(task_seed=task_seed, shift=shift)
    return env, env._prompt()


def run_episode(
    task_seed: int,
    policy: Policy,
    max_turns: int = 30,
    channel: Callable[[Sequence[VoiceRequest]], list[str]] | None = None,
) -> StromdeskEnv:
    """Play one task with `policy`, in the same message format TRL uses, and score it.

    The policy sees the chat so far (system, user, assistant and tool messages) and returns
    either tool calls or a closing answer. The environment is returned with `result` set.
    With a voice `channel`, the policy hears transcripts instead of the customer's text.
    """
    env, messages = start(task_seed, voice=channel is not None)
    if channel is not None:
        env.channel = channel
        heard = channel([env._opening_request()])[0]
        env._hear_opening(heard)
        messages[1]["content"] = heard
    for _ in range(max_turns):
        if apply_turn(env, messages, policy(messages, env)):
            return env
    env._finish(None)
    return env
