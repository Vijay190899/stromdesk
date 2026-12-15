# EXP-015: The voice ceiling under benchmark v0.1

- **Status:** done
- **Stage:** 4
- **Date planned / run:** 2026-12-15 / 2026-12-15
- **Related:** issue #32, ADR-0018, ADR-0022, EXP-013, EXP-014

## Question

The SFT model loses 25 points by voice (EXP-014). How much of that would any agent lose that has only the transcript, and how much can be recovered by reading the transcript carefully and by asking again?

## Hypothesis and expected result

From the causes in EXP-014: 62 of the 127 voice-only failures happen while identifying the caller, where asking again is possible, and 65 in the values of the request. Recovering the first group alone would give about 85 %.

## Setup

| Item | Value |
|---|---|
| Agent | The demonstrator, identifying the caller from the transcripts only (`run_by_ear`, `voice/listen.py`). A customer number is `K-` plus seven digits, as the tool description says, so the digits are enough. It asks again when a detail cannot be read or the check fails; the last resort is the meter number. If the same details come back twice, it stops |
| Reachable | The episode scores 1.0 **and** every value of the request is in the transcript of the opening, as written or after `repair` (below). The scripted customer of v0.1 repeats identity details when asked, but never the request, so a value lost in the opening stays lost |
| Tasks | quick dev (500), scripted customer, voice channel of ADR-0018, transcripts shared with the EXP-014 run through the cache |
| Command | `scripts/voice/voice_ceiling.py --cache <cache> --model-voice docs/results/stage4/voice-dev-sft-demo-v1.json --out docs/results/stage4/voice-ceiling.json` |

## Result

File: [voice-ceiling.json](../results/stage4/voice-ceiling.json).

| Repeats allowed | Reachable [95 % CI] | German | English | Caller not identified | Request lost |
|---|---|---|---|---|---|
| 0 | 80.4 % [77.0, 83.8] | 83.2 % | 73.4 % | 63 | 43 |
| 1 | 89.2 % [86.4, 91.8] | 92.2 % | 81.8 % | 13 | 43 |
| 2 | **90.2 %** [87.6, 92.6] | 93.0 % | 83.2 % | 6 | 43 |
| 3 | 90.4 % [87.8, 92.8] | 93.3 % | 83.2 % | 5 | 43 |

SFT demo-v1 scores 72.8 % on the same tasks. Of its 136 failures, 91 are reachable with two repeats. It passes 4 tasks that are not counted as reachable.

**Numbers written oddly, not misheard.** A first version of the check counted 72 requests as lost. 29 of them were heard correctly and written in a split form:

| Said | Transcript | Why |
|---|---|---|
| 48.889 | `48.809 und 80` | German says the units before the tens |
| 51.549 | `ein und 50.549` | same |
| 45,589 | `45,005, 189` | English hundreds split from the thousands |
| 2027 | `2020. 7` | the year split in two |
| DE45 2504 … | `DI 45 2504 …` | letters misheard, all 20 digits right |

`listen.repair` undoes these. SFT demo-v1 already reads some of them correctly, without having seen one in training.

## Analysis

- **About 17 of the 25 lost points can be recovered under v0.1**, 8 by reading what is there and 10 by asking again; about 10 points cannot. One repeat does almost all the work.
- **What stays lost** is mostly spelling: account holders (Novak → "Novick", Meyer → "Meier"), streets and cities in English calls (Mainz → "mints"), and postcodes that run into the house number. A real agent would ask the caller to spell the name.
- **v0.1 does not let the agent do that.** The scripted customer answers "I don't understand" when asked to repeat an IBAN or an address, and says "yes" to any read-back. For v0.2 the customer should repeat and correct the values of the request.
- **The ceiling is an estimate, not a strict bound.** It leaves out lucky or well-guessed values (the model passes 4 such tasks; "Göttestraße" can be guessed), and the repair patterns were found in these same dev transcripts.
- **On fresh tasks it is a little lower.** When the voice training data was generated with the same agent and two repeats, 2,000 of 2,291 train tasks were reachable: 87.3 % (275 lost a request value, 16 callers were not identified; [sft-data-voice-v2.json](../results/stage4/sft-data-voice-v2.json)). Part of the difference to 90.2 % can be odd number formats that did not occur in the dev transcripts and so are not repaired.
- **A gap in the entity metric:** `entity_accuracy` never measures the postcode of a new address. The house number before it ("38, 30131") is joined to it when digits are normalised, so it is not found even in what the caller said. The numbers published so far are right for the values they list, but do not cover it.

## Decision

- Build voice training data with this agent, two repeats, keeping only reachable episodes ([ADR-0022](../adr/0022-voice-training-data.md)), and retrain (EXP-016).
- Report voice results next to the ceiling of 90.2 %.
- v0.2: let the customer repeat and correct request values; fix the postcode gap in the metric.

## Cost

€0 (workstation, 4 minutes).
