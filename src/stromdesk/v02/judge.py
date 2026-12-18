"""A model compares how two agents talk to the same callers (ADR-0029).

The benchmark's score says whether a contact was handled correctly. Whether the agent talked like
a good human agent is a second question, and code cannot answer most of it, so a model judges it:
it sees the spoken lines of two conversations on the same task, one per agent, and says which
agent talks better by the rubric below, or that neither does. It does not see which agent is
which, each pair is judged in both orders, and only a verdict that survives the swap counts. The
judge is trusted only as far as it agrees with a person's blind verdicts on a sample (EXP-023).
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from typing import Any

RUBRIC = """\
You compare two conversations between callers and the AI assistant of an electricity supplier. \
Both callers want the same thing. Judge only how the assistant talks to the person, not whether \
its decisions are correct. A good human agent:
1. shows that it listened: picks up what the caller said and repeats key details back before \
acting;
2. answers the person, not only the request: a fitting word, brief and sincere, when the caller \
mentions their situation or mood;
3. says why when the answer is no or differs from the wish, and what the caller can do instead;
4. asks only for what it needs, never again for something already given;
5. is clear and natural, not robotic, repetitive or longer than needed;
6. closes the contact well.
Saying that it is an AI is required and is not a fault. Answer with JSON only: \
{"better": "A" or "B" or "same", "reason": "one sentence"}"""


def spoken(transcript: dict[str, Any]) -> str:
    """The lines of a saved conversation (`evaluate.transcript_of`) that the caller heard."""
    names = {"customer": "Caller", "agent": "Assistant"}
    lines = [f"{names[role]}: {text}" for role, text in transcript["messages"] if text.strip()]
    return "\n".join(lines)


def prompt(first: str, second: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": RUBRIC},
        {"role": "user", "content": f"Conversation A:\n{first}\n\nConversation B:\n{second}"},
    ]


def verdict(answer: str) -> str:
    """ "A", "B" or "same" from the judge's answer; "same" when it cannot be read."""
    found = re.search(r'"better"\s*:\s*"(A|B|same)"', answer, re.I)
    if not found:
        return "same"
    value = found.group(1)
    return value.upper() if value.lower() != "same" else "same"


def combine(straight: str, swapped: str) -> str:
    """The pair's verdict for the second system ("new") against the first ("old"): the
    straight order shows old as A, the swapped order shows new as A. Only agreement counts."""
    first = {"A": "old", "B": "new"}.get(straight, "same")
    second = {"A": "new", "B": "old"}.get(swapped, "same")
    return first if first == second else "same"


def preference(outcomes: Sequence[str], samples: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """Share of pairs won by each side and the difference with a bootstrap 95 % interval."""
    n = len(outcomes)
    score = [1 if o == "new" else -1 if o == "old" else 0 for o in outcomes]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(score, k=n)) / n for _ in range(samples))
    return {
        "pairs": n,
        "new_better": round(outcomes.count("new") / n, 4),
        "old_better": round(outcomes.count("old") / n, 4),
        "same": round(outcomes.count("same") / n, 4),
        "difference": round(sum(score) / n, 4),
        "ci95": [round(means[int(0.025 * samples)], 4), round(means[int(0.975 * samples)], 4)],
    }


def blind_pairs(
    old: Sequence[dict[str, Any]], new: Sequence[dict[str, Any]], n: int, seed: int = 0
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """`n` pairs for a person to judge, sides drawn at random, and the key that resolves them."""
    rng = random.Random(seed)
    picks = rng.sample(range(len(old)), min(n, len(old)))
    pairs, key = [], {}
    for i in picks:
        task = old[i]["task"]
        flip = rng.random() < 0.5
        a, b = (new[i], old[i]) if flip else (old[i], new[i])
        pairs.append({"task": task, "A": spoken(a), "B": spoken(b)})
        key[task] = "new" if flip else "old"  # the system shown as A
    return pairs, key
