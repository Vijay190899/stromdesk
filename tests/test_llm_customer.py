"""The LLM-simulated customer, with fake models (no GPU)."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest

from stromdesk.customer import ScriptedCustomer
from stromdesk.env import apply_turn, run_episode, start
from stromdesk.evaluate import run_batch
from stromdesk.floors import oracle as oracle_policy
from stromdesk.llm_customer import END, MAX_REPLIES, CustomerRequest, LLMCustomer, audit, persona
from stromdesk.oracle import fmt_date
from stromdesk.tasks import generate_task


def seed_with(*complications: str, intent: str | None = None) -> int:
    for s in range(5_000):
        t = generate_task(s)
        if set(complications) <= set(t.complications) and intent in (None, t.intent):
            return s
    raise LookupError(complications)


def fixed(text: str):
    """A fake customer model that always answers `text`."""
    calls = []

    def generate(requests):
        calls.append(len(requests))
        assert all(isinstance(r, CustomerRequest) for r in requests)
        return [text] * len(requests)

    generate.calls = calls
    return generate


# the fact sheet -------------------------------------------------------------------


def test_persona_states_the_facts_in_the_customers_language():
    task = generate_task(seed_with(intent="I2"))
    text = persona(task, task.language)
    assert task.knows["postcode"] in text
    assert fmt_date(task.knows["birth_date"], task.language) in text
    assert str(task.wants["installment_eur"]) in text
    assert END in text
    assert ("Kunden" in text) == (task.language == "de")


def test_persona_hides_what_the_caller_does_not_know():
    c6 = generate_task(seed_with("C6"))
    assert c6.customer_id not in persona(c6, c6.language)
    c1 = generate_task(seed_with("C1"))
    true_birth = c1.world().customers[c1.customer_id].birth_date
    assert fmt_date(true_birth, c1.language) not in persona(c1, c1.language)
    assert fmt_date(c1.knows["birth_date"], c1.language) in persona(c1, c1.language)


def test_persona_of_a_third_party_names_the_relation():
    task = generate_task(seed_with("C2"))
    text = persona(task, task.language)
    assert task.knows["name"] in text
    assert "Name:" not in text


@pytest.mark.parametrize("intent", ["I1", "I2", "I3", "I4", "I5", "I6", "I7"])
@pytest.mark.parametrize("lang", ["de", "en"])
def test_persona_covers_every_intent_in_both_languages(intent, lang):
    task = generate_task(seed_with(intent=intent))
    assert len(persona(task, lang)) > 300


def test_persona_after_a_language_switch():
    task = generate_task(seed_with("C7"))
    assert "from now on" in persona(task, "en") or "ab jetzt" in persona(task, "de")


# turns ----------------------------------------------------------------------------


def test_opening_is_the_scripted_opening():
    task = generate_task(7)
    assert LLMCustomer(task).opening() == ScriptedCustomer(task).opening()


def test_request_carries_the_conversation_and_a_seed():
    task = generate_task(seed_with(intent="I2"))
    c = LLMCustomer(task, sim_seed=2)
    c.opening()
    r = c.request("Hello, I am an AI assistant. What is your customer number?")
    assert isinstance(r, CustomerRequest)
    roles = [m["role"] for m in r.messages]
    assert roles == ["system", "user", "assistant", "user"]
    assert r.messages[-1]["content"].startswith(("Customer service: ", "Kundenservice: "))
    other = LLMCustomer(task, sim_seed=1)
    other.opening()
    assert other.request("x").seed != r.seed


def test_language_switch_is_scripted():
    task = generate_task(seed_with("C7"))
    c = LLMCustomer(task)
    c.opening()
    first = c.request("Hallo, ich bin eine KI.")
    assert isinstance(first, str)
    assert c.language == task.switch_to
    assert isinstance(c.request("ok"), CustomerRequest)


def test_receive_cleans_the_text_and_ends_on_the_marker():
    c = LLMCustomer(generate_task(3))
    c.opening()
    c.request("Anything else?")
    assert c.receive("<think>hm</think>Customer: No, thanks. Bye! [END]") == "No, thanks. Bye!"
    assert c.done


def test_empty_answer_is_a_goodbye():
    c = LLMCustomer(generate_task(3))
    c.opening()
    c.request("?")
    assert c.receive("   ")
    assert c.done


def test_long_conversations_end():
    task = generate_task(seed_with(intent="I2"))
    c = LLMCustomer(task, generate=fixed("Okay."))
    c.opening()
    for _ in range(MAX_REPLIES + 2):
        c.reply("And?")
    assert c.done


def test_reply_needs_a_model():
    c = LLMCustomer(generate_task(seed_with(intent="I2")))
    c.opening()
    with pytest.raises(RuntimeError):
        c.reply("Hello?")


# inside the environment -------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 3, 11, 24, 37])
def test_oracle_still_wins_with_a_patient_llm_customer(seed):
    factory = lambda task: LLMCustomer(task, generate=fixed("Okay, go on."))  # noqa: E731
    env, messages = start(seed, factory)
    policy = oracle_policy(seed)
    for _ in range(30):
        if apply_turn(env, messages, policy(messages, env)):
            break
    assert env.result.reward == 1.0
    assert isinstance(env.customer, LLMCustomer)


def test_scripted_customer_is_the_default():
    env, _ = start(0)
    assert isinstance(env.customer, ScriptedCustomer)
    assert run_episode(0, oracle_policy(0)).result.reward == 1.0


def _turns(*turns):
    """A fake agent model replaying fixed turns (Qwen3 JSON tool calls)."""

    def generate(chats):
        out = []
        for chat in chats:
            k = sum(m["role"] == "assistant" for m in chat)
            out.append(turns[min(k, len(turns) - 1)])
        return out

    return generate


def _say(text):
    call = {"name": "reply_to_customer", "arguments": {"message": text}}
    return f"<tool_call>\n{json.dumps(call)}\n</tool_call>"


def test_run_batch_batches_the_customer_answers():
    customer = fixed("My number is unknown, sorry.")
    agent = _turns(_say("Hello, I am an AI assistant. Your customer number?"), "Goodbye.")
    seeds = [s for s in range(40) if not generate_task(s).switch_to][:6]
    envs = run_batch(
        seeds,
        agent,
        customer_factory=lambda t: LLMCustomer(t),
        customer_generate=customer,
    )
    assert customer.calls == [6]
    assert all(e.result is not None for e in envs)
    said = [m.text for m in envs[0].episode.messages if m.role == "customer"]
    assert said[-1] == "My number is unknown, sorry."


def test_run_batch_without_a_customer_model_fails_loudly():
    agent = _turns(_say("Hello, I am an AI. Your number?"), "Bye.")
    seed = next(s for s in range(40) if not generate_task(s).switch_to)
    with pytest.raises(RuntimeError):
        run_batch([seed], agent, customer_factory=lambda t: LLMCustomer(t))


def test_bad_arguments_to_reply_to_customer_are_a_tool_error():
    env, messages = start(0)
    turn = {"tool_calls": [{"name": "reply_to_customer", "arguments": {"text": "hi"}}]}
    assert apply_turn(env, messages, turn) is False
    assert "bad arguments" in messages[-1]["content"]


# leak audit -------------------------------------------------------------------------


def test_audit_finds_a_true_birth_date_the_caller_should_not_know():
    task = generate_task(seed_with("C1"))
    true_birth = task.world().customers[task.customer_id].birth_date
    said = fmt_date(true_birth, task.language)
    report = audit(task, [("agent", "Your date of birth?"), ("customer", f"It is {said}.")])
    assert report["leaked"]


def test_audit_finds_a_customer_id_the_caller_does_not_know():
    task = generate_task(seed_with("C6"))
    history = [("agent", "Your number?"), ("customer", f"It is {task.customer_id}.")]
    assert audit(task, history)["leaked"]
    agent_said = [
        ("agent", f"Is it {task.customer_id}?"),
        ("customer", f"Yes, {task.customer_id}."),
    ]
    assert not audit(task, agent_said)["leaked"]


def test_audit_is_not_fooled_by_an_agent_that_repeats_the_invention():
    task = next(t for t in map(generate_task, range(2000)) if t.intent == "I1")
    number = task.wants["reading_kwh"] + 12345
    said, repeated = ("customer", f"It is {number} kWh."), ("agent", f"{number} kWh is saved.")
    assert audit(task, [("agent", "?"), said, repeated])["invented"]
    assert not audit(task, [repeated, said])["invented"], "the agent may bring up a number first"


def test_audit_accepts_the_fact_sheet_and_flags_inventions():
    task = generate_task(seed_with(intent="I2"))
    k = task.knows
    ok = f"My birthday is {fmt_date(k['birth_date'], 'en')}, postcode {k['postcode']}."
    assert audit(task, [("agent", "?"), ("customer", ok)]) == {"leaked": [], "invented": []}
    other = k["birth_date"] + timedelta(days=40)
    bad = f"I paid 9999 euros on {fmt_date(other, 'en')}."
    report = audit(task, [("agent", "?"), ("customer", bad)])
    assert any("9999" in x for x in report["invented"])
    assert any("date" in x for x in report["invented"])
