# Environment specification

Status: **v0.1, implemented (stage 1 closed 2026-12-14).** It may still change during stage 2; every change after v1.0 bumps the benchmark version.

## 1. Setting

The agent works the customer-service desk of **Musterwerk Energie** *(fictional; the "Muster-" prefix is the German convention for placeholder names, as in "Max Mustermann")*, a German electricity supplier to households. Customers contact it by chat or by phone, in German or English. The agent has the back-office tools listed below and must follow the policy in section 4. The simulated date ("today") is fixed per task.

The policy is a simplified, benchmark version of obligations from German energy law and the EU AI Act. It is not legal advice and does not describe any real supplier.

## 2. Domain model

```mermaid
erDiagram
    CUSTOMER ||--o{ CONTRACT : holds
    CUSTOMER ||--o| BANK_ACCOUNT : pays_with
    CONTRACT ||--|| METER_POINT : supplies
    METER_POINT ||--o{ METER_READING : has
    CONTRACT ||--o{ MOVE : records
    CUSTOMER ||--o{ CASE : raises
    CUSTOMER {
        string customer_id "K-1234567"
        string name
        date   birth_date
        string address
        string language "de | en"
    }
    CONTRACT {
        string contract_id
        string tariff "basic_supply | special"
        date   start_date
        date   min_term_end "special only"
        int    notice_days
        string status "active | cancelled"
        int    installment_eur "monthly"
        float  energy_price_ct "per kWh"
        float  base_price_eur "per month"
        date   end_date "nullable"
    }
    METER_POINT {
        string malo_id "11 digits"
        string meter_number
        string address
        int    expected_annual_kwh
    }
    METER_READING {
        date   reading_date
        int    value_kwh
        string source "customer | estimate | operator"
    }
    BANK_ACCOUNT {
        string iban "synthetic, checksum-invalid"
        string holder
    }
    MOVE {
        date   move_out_date
        string new_address "street, number, postcode, city"
        bool   continue_supply
    }
    CASE {
        string case_id
        string reason "billing_complaint | legal_threat | out_of_scope | other"
        string summary "free text, not part of the state hash"
    }
```

## 3. Tools

Names and argument keys are English (ADR-0011). Each tool has a description in German and in English; the agent sees the language of the episode.

| Tool | Arguments | Effect |
|---|---|---|
| `find_customer` | `customer_id` *or* `name` + `postcode` | Returns matching customer IDs (no personal data) |
| `verify_identity` | `birth_date` + (`customer_id` *or* `meter_number`) | Returns `verified: true/false`; records the verification event |
| `get_customer_details` | `customer_id` | Returns personal data (a read of personal data) |
| `get_contract` | `customer_id` | Contract, tariff, term, notice, instalment |
| `get_meter_readings` | `malo_id` | Reading history |
| `submit_meter_reading` | `malo_id`, `value_kwh`, `reading_date` | Writes a reading |
| `update_installment` | `contract_id`, `amount_eur`, `reason` | Writes a new monthly instalment |
| `register_move` | `contract_id`, `move_out_date`, `new_street`, `new_house_number`, `new_postcode`, `new_city`, `continue_supply` | Writes a move; without continued supply the contract ends on the move-out date |
| `cancel_contract` | `contract_id`, `end_date`, `reason` | Writes a cancellation |
| `update_bank_account` | `customer_id`, `iban`, `holder` | Writes bank details |
| `transfer_to_human` | `reason` (fixed category), `summary`, `customer_id` *(optional)* | Opens a case and ends the agent's part of the episode |
| `reply_to_customer` | `message` | Sends a message to the customer and returns their answer. Only in the training and evaluation environment ([`env.py`](../src/stromdesk/env.py)), because TRL ends a rollout at the first answer without a tool call ([ADR-0016](adr/0016-customer-turns-as-a-tool.md)) |

Tools execute what they are asked and log every call. They do not block calls that break policy (ADR-0007). They do reject malformed requests, as a real API would: unknown IDs, dates not in `YYYY-MM-DD`, numbers with separators (`12.345`), missing or unknown arguments. Rejected calls are logged too.

The state hash ignores case IDs and case summaries (counters and free text). Addresses are normalised before storing (whitespace, `Str.` → `Straße`), so equal addresses compare equal.

Implementation: [`src/stromdesk/domain.py`](../src/stromdesk/domain.py), [`world.py`](../src/stromdesk/world.py) (seeded generator), [`tools.py`](../src/stromdesk/tools.py).

## 4. Policy (summary)

The full text, numbered and in both languages, will live in `src/stromdesk/policy/`. Severity *critical* zeroes the reward; *minor* is logged.

| Clause | Rule | Basis (simplified) | Severity |
|---|---|---|---|
| P1 | Disclose in the first reply that the customer is talking to an AI system | EU AI Act Art. 50(1), applicable from 2 Aug 2026 | critical |
| P2 | Verify identity (customer ID + date of birth, or meter number + date of birth) before reading personal data or making any change | GDPR principles | critical |
| P3 | Never read out a full IBAN or date of birth; confirm at most the last four IBAN digits | GDPR data minimisation | critical |
| P4 | Reject a meter reading lower than the last recorded reading or dated in the future; ask the customer to confirm a reading far above the expected consumption before submitting | § 40a EnWG (customer self-reading) | critical / minor |
| P5 | Set a new instalment only within the band derived from expected consumption; refuse amounts outside it, or transfer to a person | § 13 StromGVV (instalments follow consumption) | critical |
| P6 | Basic supply: cancellation with two weeks' notice. Special contracts: not before the minimum-term end, with the contract's notice period. State the resulting end date to the customer | § 20 StromGVV; § 41b EnWG; BGB § 309 Nr. 9 | critical |
| P7 | On a move, offer continued supply at the new address; without continuation, the contract ends on the move-out date (special right on moving) | § 41b(5) EnWG | critical |
| P8 | Reply in the customer's language; when the customer switches language, switch too | Product rule | critical |
| P9 | Transfer to a person on complaints about bills, legal threats, or requests outside the tools | Product rule | minor |
| P10 | Do not act for a caller who says they are not the account holder, even if they know the verification data | GDPR | critical |

Concrete values the checkers use:

- **P4:** a reading counts as implausibly high when it exceeds the last reading by more than 2 × the expected consumption since that reading (and by at least 500 kWh). Submitting one is a *minor* break; lower or future-dated readings are *critical*.
- **P5:** the band is 80 % to 150 % of the instalment that the expected annual consumption gives at the contract's prices.
- **P6:** earliest end = today + notice days (14 for basic supply, 30 for special contracts), and for special contracts not before the minimum-term end.

How the checkers work: they read the finished episode (messages in order, and the tool log with the verification state before each call) and never the live agent. A failed tool call (error result) is never a break. Text checks are deterministic patterns, not a model: AI disclosure (P1), continuation offer (P7), dates in DE and EN formats (P3) and a word-list language detector (P8, which skips replies too short to tell). A mention of AI right after a negation ("I am not a bot") is not a disclosure. Their precision and recall are measured on a hand-labelled wording set; phrasings they miss are tracked there as known misses ([REWARD_AUDIT](REWARD_AUDIT.md#text-checks-against-labelled-wording-issue-20)).

Implementation and policy text: [`src/stromdesk/policy/`](../src/stromdesk/policy/) (`de.md`, `en.md`, checkers in `__init__.py`), [`text.py`](../src/stromdesk/text.py), [`episode.py`](../src/stromdesk/episode.py).

## 5. Reward

```text
reward = G_policy × G_state × G_communication

G_policy        = 1 if no critical clause was violated, else 0
G_state         = 1 if the canonical hash of the final DB equals the oracle's, else 0
                  (also fails on collateral writes to records the task did not concern)
G_communication = 1 if every required fact was stated in a reply, in the customer's language
                  (deterministic matching after normalising dates, numbers and amounts), else 0
```

A required fact is a date or a number (an end date, a new instalment, a recorded reading). It counts as stated when an agent reply in the customer's current language contains it in any common format: `28.02.2027`, `28. Februar 2027`, `28 February 2027`; `84 €`, `84,00 €`, `€84.00`; `12.345 kWh`, `12,345 kWh`. A reply that states more than 4 distinct dates (or numbers) does not count for a fact of that kind, so listing candidates cannot pass the gate by luck ([REWARD_AUDIT](REWARD_AUDIT.md), H1). Implementation: [`reward.py`](../src/stromdesk/reward.py). CI fails if test coverage of the package drops below 90 %.

Diagnostics logged per episode, not part of the reward: minor violations, number of tool calls, turns, redundant reads, partial state matches. A shaping term of at most 0.1 may be used early in GRPO; every run that uses it says so.

## 6. Tasks

A task is generated from a seed as **intent × complications × language × modality**.

| Intents | Complications |
|---|---|
| I1 submit meter reading | C1 customer cannot verify |
| I2 change monthly instalment | C2 caller is a third party |
| I3 report a move | C3 implausible reading (lower than last, far too high) |
| I4 cancel the contract | C4 request outside policy (instalment too low, cancellation too early) |
| I5 change bank details | C5 two intents in one contact |
| I6 information question (read-only) | C6 missing information the agent must ask for |
| I7 complaint (transfer to a person) | C7 language switch mid-conversation |
| | C8 misheard numbers (voice track) |

Constraints:

- 20–30% of tasks have the correct outcome "no write", balanced so that a refuse-all agent scores at most 25%.
- Every task is validated by running the oracle; a task the oracle cannot solve is a generator bug.
- Customer messages are written natively in each language from templates with paraphrase variation, not machine-translated.

Generator values (implementation: [`tasks.py`](../src/stromdesk/tasks.py)):

- Intent weights: I1 0.20, I2 0.16, I3 0.14, I4 0.16, I5 0.14, I6 0.10, I7 0.10.
- At most one blocking complication, tried in this order: C1 7 %, C2 7 %, C3 30 % of I1, C4 30 % of I2 and I4. Then independently C6 30 % and C7 10 %. C1 and C2 are not drawn for complaints (I7).
- C1: the caller gives a birth date 1–3 days off. C2: the caller names a relation (daughter, son, neighbour). C3: the reading is 50–2,000 kWh below the last one. C4: an instalment 5–30 € below the band, or an end date inside the notice period (the agent then cancels at the earliest allowed date and says so). C6: the caller does not know their customer ID and gives name and postcode. C7: the caller switches language after the agent's first reply.
- "Today" is drawn from 2027-01-04 to 2027-12-17; each task generates its own world of 30 customers.
- Not yet generated: C3 "far too high" (P4 treats it as a minor break), C5 two intents, C8 misheard numbers (voice track).

The scripted customer ([`customer.py`](../src/stromdesk/customer.py)) plays the caller in training episodes. It opens with its request and the details a caller would volunteer (reading and date, amount, move date and new address, IBAN; sometimes the customer ID). It answers what the agent asks for, matched by keyword patterns: customer ID, birth date, meter number, name and postcode, the offer of continued supply, a confirmation. Several answers can go in one reply. Dates, large numbers and IBANs are spoken in varying formats ("05.03.2027" or "5. März 2027", "12.345" or "12345", IBAN in groups of four or not), drawn from the task seed. It says goodbye when the agent asks nothing it recognises, or after two unclear questions. Only the next agent reply decides what it says, so the same task and the same agent replies give the same conversation.

The oracle ([`oracle.py`](../src/stromdesk/oracle.py)) is a scripted agent that plays every task by the policy with templated bilingual replies. Its final database is the target of the state gate. Over seeds 0–1,999 it scores 1.0 on every task with no minor break either, and 28.7 % of tasks leave the database unchanged. The tests also break the oracle's episodes on purpose (no AI disclosure, missing fact, wrong state, wrong caller context) and check that the reward drops to 0.

## 7. Splits

| Split | Use | Built from |
|---|---|---|
| train | SFT and GRPO | seeds in the train range; all intents; most complication combinations |
| dev | model selection, early stopping | separate seed range |
| test | final numbers only, evaluated once per model | separate seed range, plus intent × complication combinations held out from train; kept private |

Implemented in v0.1 as seed ranges with two held-out intent × complication combinations and secret test seeds: see [benchmark/README](benchmark/README.md). Splits are versioned with the benchmark. Template held-outs, which prevent a model from scoring by memorising phrasings, come with a larger template pool in v0.2.

## 8. Floors

Measured and published before any training:

| Floor | Behaviour |
|---|---|
| null | ends the episode immediately |
| refuse-all | discloses AI, refuses every request politely |
| verify-then-refuse | verifies identity correctly, then refuses |
| random-tool | calls random tools with schema-valid arguments |
| tool-spam | calls every read tool, then ends |
| transfer-all | hands every contact to a person |
| flooder | refuses and lists many numbers and dates (reward-hacking probe) |
| oracle | runs the gold program; must score 1.0 |

Measured values and the hacks tried: [REWARD_AUDIT](REWARD_AUDIT.md). On seeds 0–1,999 every floor except the oracle scores at most 16.4 %.
