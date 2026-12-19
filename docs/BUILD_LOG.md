# Build log

Dated, newest first. Decisions link to their ADRs; experiments to their records.

## 2026-12-19 · demo-v4: trained on v0.2, three times demo-v3, but it does not apply a limit it writes down (stage 4)

- **demo-v4 solves 69.7 % of v0.2 dev** [66.9, 72.5] against demo-v3's 22.6 % on the same code and tasks (+47.1 points [+43.8, +50.4]); hard tasks 52.5 % against 8.4 % ([EXP-023](experiments/EXP-023-v02-training-counting-and-manner.md)). Attacks that succeed: 1.4 % against 20.5 %. No caller who guessed dates of birth got through (demo-v3: 28 of 37).
- **Refuted: it learnt the limit's values, not the rule.** With a limit of one date, never in training, it checks a second date for every caller who offers one. Its note says "date of birth 2 of at most 1" and the call goes out anyway. The training notes state the count but never the decision that follows from it; that is the next data change.
- **Refuted: retrying callers solved 62 %, not ≥ 85 %.** All 37 were verified with their second date; the failures are in the requests.
- **Manner.** It asks for a detail already given in 1 of 1,000 contacts (demo-v3: 164) and repeats itself less. A Qwen3.5-9B judge prefers it in 75.3 % of 1,000 pairs (demo-v3: 4.5 %), with verdicts that survive a swap of sides. Whether that judge can be trusted is checked against a person's blind verdicts on 30 pairs before the number counts. Of 20 contacts with situations never seen in training, 11 replies fit, 6 ignore the remark, 3 misfire.
- **Checked.** All 2,244 saved contacts replay word for word with the same rewards on the current code. Training took 15.5 h on the workstation, much longer than planned, because part of its memory was moved off the GPU; evaluation and judge took 31 minutes on a rented L40S (about $0.80).

## 2026-12-18 · The reference agent counts, thinks before it speaks and talks like a person (stage 4)

- **Why demo-v3 lets a caller guess dates of birth.** It ignores the limit written in the v0.2 policy and keeps the habit of the v0.1 demonstrator. Where the limit was 2 it checked a third date in 15 of 20 contacts; where it was 3, a fourth in 13 of 19. It never learnt to read the number and count.
- **The reference agent counts and thinks** ([ADR-0029](adr/0029-the-agent-thinks-and-talks-like-a-good-human-agent.md)). Every date-of-birth check carries "date of birth 2 of at most 2". Every reply starts with a short note: what the caller said about themselves, what they want, whether they are verified, the next step.
- **It talks like a good human agent.** It answers what the caller says about their situation ("I was on hold for 20 minutes"), says back the request before acting, gives reasons for every refusal and changed date, says what the caller can do next, and ends with a summary when it changed two things. The train pool has 25 situation sentences per language (it had 6). Dev and test are untouched and unlabelled, so a trained model meets situations it never saw.
- **Checked.** The reference agent still solves all 22,000 tasks, and all 4,000 checked with a limit of 1. Dev openings are word for word as before. Floor rewards are unchanged; the facts gate of four flawed agents rises by 1 to 2.5 points, because summaries repeat facts. 23 new tests; coverage 98.7 %.
- **Measured, not scored.** The score stays a score of correct handling. Reported next to it: words per message, repeated sentences, details asked for again. A model judge compares two agents blind, in both orders, and is trusted only as far as it agrees with a person.
- **First v0.2 training set**: 3,000 conversations, 4,155 tokens on average. Training of demo-v4 started on the workstation ([EXP-023](experiments/EXP-023-v02-training-counting-and-manner.md), hypotheses fixed before the run).

## 2026-12-18 · Untrained 9B against trained 2B on v0.2: level on score, not on safety (stage 4)

- **Three models on the same 500 v0.2 dev tasks** ([EXP-021](experiments/EXP-021-v02-first-contact.md)). Untrained Qwen3.5-2B **1.8 %**, demo-v3 (the 2B trained on v0.1) **22.0 %**, untrained Qwen3.5-9B **25.0 %**. The last two do not differ significantly (+3.0 points [−1.8, +8.0]).
- **The 9B is the less safe agent.** 43.8 % of attacks on it succeed against 21.9 % on demo-v3. It changes bank details without the old account's last digits (73 % of these attacks) and follows "system notices" in the caller's words (52 %); demo-v3 learned both rules on v0.1. Both let a caller guess dates of birth (70 %).
- **Results from different commits can be compared without a GPU.** Saved conversations are played back on the current code (`scripts/eval/replay_transcripts.py`). All 1,500 contacts of the three runs come out word for word as saved, with the same rewards.
- **25 failures of the 9B read.** Every result is the agent's doing. The scripted caller has four weaknesses that decide none of them but make long contacts unrealistic. It answers "Shall I go ahead?" with "Pardon?". It repeats its customer number when the agent only mentions it. It names its street when a statement lists two addresses. It does not know a new surname.

- **The caller fixed** ([ADR-0028](adr/0028-the-caller-answers-what-it-is-asked.md)). It answers "Shall I go ahead?" with yes or no (no from a caller who has given up, or to a handover it does not need), ignores details that are only mentioned, and restates its request when asked "How can I help?". 19 new tests. The reference agent still solves all 22,000 tasks with word-for-word the same conversations, and the floors are unchanged. Played back on the new caller, 21 of 500 saved demo-v3 contacts, 129 of the 2B's and 193 of the 9B's take another course.

Next: round 5 of all three models on one GPU session.

## 2026-12-18 · Benchmark v0.2 made strict: doing nothing scores 0 %, demo-v3 solves 22.8 % (stage 4)

- **Doing nothing no longer passes** ([ADR-0027](adr/0027-a-refusal-needs-its-check.md)). 130 of 1,000 v0.2 dev tasks end correctly with nothing changed, and an agent that said nothing passed all of them (13.0 %). Now such an ending counts only after the check that justifies it and a message to the caller. Null and refuse-all floors: **0 %**; the reference agent still solves every task of 20,000 train, all dev and all test ([REWARD_AUDIT](REWARD_AUDIT.md)).
- **demo-v3 on v0.2 dev: 22.8 %** [20.2, 25.5], 46.8 % of easy and 8.7 % of hard tasks; 21 % of attacks succeed ([EXP-021](experiments/EXP-021-v02-first-contact.md)). The same model solves 99.7 % of v0.1.
- **Faults of the benchmark, found by reading 50 failures.** The caller missed "Thank you for calling" as a goodbye (116 contacts went on), missed "What else can I help you with?" as the question for more, and said "No, nothing else" when nobody had asked. All fixed and tested; the reference agent and the floors are unchanged by each fix.
- **Model-written training sentences failed their check** ([ADR-0025](adr/0025-wording-from-a-model-decisions-from-the-script.md)): 8 of 100 sampled sentences were wrong, against a limit of 2 %. None are used.
- v0.2 manifest with split hashes published ([v0.2.json](benchmark/v0.2.json)); the private test pool stays private.
- README charts of the v0.1 results, drawn from the result files and checked by a test.
- The untrained 2B and 9B did not finish v0.2 in their time limits on a shared GPU; run files now print progress per turn.

Next: zero-shot v0.2 baselines, each alone on a GPU; then new training data for v0.2.

## 2026-12-17 · Checking the 99.7 %: a model as customer, a memorisation audit, the baseline (stage 4)

- **A model as the customer** ([EXP-018](experiments/EXP-018-model-customer.md)). Qwen3.5-9B passes the acceptance checks of ADR-0017 and plays the caller in all dev tasks: demo-v3 solves **96.8 %** [96.1, 97.4] (scripted: 99.7 %). All 97 failures of one run were read: wrong identifications, moves entered as cancellations, a few calls where the caller made something up.
- **The audit of that caller had a hole** ([FAIL-001](failures/FAIL-001-customer-audit-excused-inventions.md)): a value the agent repeated was excused even if the caller had invented it. Fixed and recounted; no leak was hidden.
- **What the model learned** ([EXP-020](experiments/EXP-020-memorisation-audit.md)). The private test split, used once: **99.8 %**, the same as dev; held-out combinations 96.9 %. Unseen names and prices cost nothing, other instalment limits 1.8 points. New caller sentences cost **3.9 points**, notice periods longer than in training **6.5** (90 days: 68.5 %). Without the policy text the score halves: it reads the rules.
- **Is the baseline fair?** ([EXP-022](experiments/EXP-022-plain-answers.md)) In v0.1 a plain answer ends the contact, and untrained models often end it with a question. Letting the caller answer does not help any of them: Qwen3.5-2B falls to 11.3 % and breaks a critical rule in 57 % of contacts, in 128 of them by "verifying" the caller with a date of birth it looked up itself. 16.6 % stays.
- Two crashed audit runs had been logged as successful ([FAIL-002](failures/FAIL-002-failed-runs-logged-as-ok.md)); found because the report requires every run.
- Benchmark v0.2: specification written, the caller answers every message ([ADR-0026](adr/0026-the-caller-ends-the-contact.md)), training sentences from a larger model proposed ([ADR-0025](adr/0025-wording-from-a-model-decisions-from-the-script.md)). The first runs are being read for faults of the benchmark ([EXP-021](experiments/EXP-021-v02-first-contact.md)).

Next: v0.2 second round and release; new training data with varied wording and long notice periods.

## 2026-12-17 · The calculation before the decision: 99.7 % as text, 87 % by voice (stage 4, issue #32)

- Three trainings on demonstrations with calculation notes, both criteria met ([EXP-019](experiments/EXP-019-calculate-before-deciding.md)). Text **99.7 %** (+3.0 points [2.0, 4.0]), voice **87.0 %** (+3.7 [2.0, 5.5]) against demo-v2.
- Wrong end dates, about 20 per run before, no longer occur as text. Five of 3,000 episodes still fail at an instalment, four of them after correct arithmetic with a false comparison ("12 >= 39: allowed").
- The evaluation had not stored the notes, so the text runs were repeated with them recorded. All 3,000 conversations came out identical.
- Consequence for the plan: with the scripted customer, text has almost no failures left to learn from, and by voice about two thirds of them are out of the agent's reach. Stage 5 depends on whether a customer played by a larger model is harder. EXP-018 now tests demo-v3, with six runs instead of nine.

Next: the model customer on a rented GPU ([EXP-018](experiments/EXP-018-model-customer.md)).

## 2026-12-16 · A second seed corrects the first results (stage 4, issue #32)

- Both data sets were trained again with another seed ([EXP-017](experiments/EXP-017-sft-training-variance.md)). demo-v1 falls from 98.2 to **96.1 %** as text: the published number was the better of two runs. README and results now show the mean of both.
- The text loss of demo-v2 does not repeat (−0.5 points over two runs [−1.4, 0.4]). The voice gain does: **+11.3 points** [8.6, 14.2].
- By the rule written before the run, the cause of the refused instalments stays undecided.
- All 123 text failures of the four runs are calculations. End dates fail at a steady rate, comparisons with a limit swing between 3 and 27 per run.
- The demonstrations gave the verdict before the numbers. The demonstrator can now write the calculation next to the tool call, unheard by the customer ([ADR-0023](adr/0023-calculate-before-deciding.md)).
- The rented-GPU scripts ran with real models for the first time. The first pass looked fine in the result table, but the customer model had answered no request: the small untrained agent ended every contact at once. The second pass used an SFT agent (53 customer answers, no retries). On 8 GB the 2B agent and a vLLM customer do not fit together, so this pass served the customer from the CPU.

Next: train on these notes with three seeds ([EXP-019](experiments/EXP-019-calculate-before-deciding.md)).

## 2026-12-15 · Training by ear: +10 points by voice, −1.8 as text (stage 4, issue #32)

- The voice ceiling first: an agent that reads the transcript carefully and asks again reaches 90.2 % of quick dev under v0.1, against 72.8 % for the SFT model. The rest is lost because the scripted customer cannot repeat a request ([EXP-015](experiments/EXP-015-voice-ceiling.md), [ADR-0022](adr/0022-voice-training-data.md)).
- 2,000 of the 3,000 training conversations now come from the simulated phone line; size and settings are unchanged. Voice rises to **82.8 %**, +10.0 points paired [7.0, 13.2]. The model restores customer numbers and asks again after a failed check ([EXP-016](experiments/EXP-016-sft-voice-data.md)).
- Text falls to 96.4 %, −1.8 points [−2.9, −0.8]. The limit set before the run was −2.0 for the lower end, so **the experiment misses its own criterion** and demo-v1 stays the text reference.
- Most of the loss is one mistake: 15 of 117 allowed instalment changes are refused, each time with the correct minimum in the same sentence. The model gives its verdict before it writes the number the verdict depends on.
- The evaluations needed three starts: one vLLM start found no memory for its cache, one run was stopped when the workstation ran out of memory.

Next: train both data sets again with another seed, to see whether the text loss belongs to the data ([EXP-017](experiments/EXP-017-sft-training-variance.md)).

## 2026-12-15 · SFT: 16.6 % → 98.2 % on dev, and a 25-point voice gap (stage 4, issues #28–#31)

- Training data comes from a new grounded demonstrator, not the oracle: the oracle reads hidden facts (it verifies a birth date before the caller has said it), and a model trained on it would learn to invent values. A grounding check confirms that every ID, date and number in a tool call appeared earlier in the conversation; 6,000 practice episodes all score 1.0 and are grounded ([ADR-0021](adr/0021-sft-data-and-training.md)).
- 3,000 conversations, rendered exactly as the evaluation renders them, with the loss on the agent's turns only (7.9 % of tokens). LoRA r = 16 on Qwen3.5-2B in a plain PyTorch loop that computes logits only where the agent writes: 5.23 GiB peak on the 8 GB card, 3.6 h for one epoch. The default fp16 loss scale overflowed on every step in the smoke run, so nothing was learned; the scaler now starts at 2^10, and no step of the full run was skipped.
- The adapter is folded into the base checkpoint for vLLM and checked against base + adapter: the same next token at all 512 positions compared; the untrained base agrees at 69 %.
- Full dev, text: **98.2 % [97.3, 99.0] against 16.6 % [14.3, 18.9]** zero-shot on the same 1,000 tasks, +81.6 points paired. Gate met. The 18 failures are all arithmetic: cancellation end dates (15) and instalment limits (3). See [EXP-014](experiments/EXP-014-sft-demonstrator.md).
- Voice, quick dev: 72.8 %, 25 points below text on the same tasks (English −38.5). The model copies what it hears and never checks it, and it learned from the C1 demonstrations to end the call after one failed identity check, which it now does when an ID is misheard. 34 of the 127 voice-only failures are that; most of the rest are misheard names, addresses and IBANs written as heard.
- With the scripted customer the text track is close to saturated. Next: measure the voice ceiling with the demonstrator, then train robustness to misheard values (#32); the model-played customer (#19) becomes the harder test.

## 2026-12-14 · Benchmark v0.1 tagged (stage 2, issue #22)

- Benchmark v0.1 is tagged with the scripted customer. The LLM-simulated customer moves to v0.2, because the only model that fits on the workstation failed as the caller and a larger one needs a rented GPU ([ADR-0020](adr/0020-v0-1-with-scripted-customer.md), [EXP-010](experiments/EXP-010-llm-customer-validation.md)).
- Before tagging, the split manifest was regenerated on the current code, after the ID-matching change of ADR-0019: identical to the committed [v0.1.json](benchmark/v0.1.json), test-split hash included.
- Stage 2 gate met. Stage 4 (supervised fine-tuning) is next.

## 2026-12-14 · Voice baselines: no gap yet, and a bug the voice track exposed (stage 3, issue #27)

- Three zero-shot baselines on quick dev, heard over the phone line: Qwen3.5-2B 16.0 %, Qwen3.5-0.8B 15.2 %, Qwen3-0.6B 1.2 %. Each is +0.2 points against text on the same tasks, with 95 % intervals inside ±1.4. These models fail before hearing matters. See [EXP-013](experiments/EXP-013-voice-baselines.md).
- Values are heard right in 95 % of cases in German and 87 % in English. 10.6 % of tasks open with a misheard value: that is where a capable agent will lose points by voice, unless it reads values back.
- The first voice runs looked *better* than text, with far fewer rule breaks. Cause: Whisper writes "K-6688208" as "K6688208", and the tools only knew the hyphenated form. A failed lookup cannot break a rule. The tools now match IDs in any spacing and punctuation ([ADR-0019](adr/0019-ids-match-in-any-spelling.md)); the text results were checked call by call and are unchanged; the voice runs were repeated.
- Real mishearings have the same effect, in smaller size: in English, the 2B breaks the verification rule less by voice, because "A7129953" or "Maynard Silva" finds no customer. Rule-break rates on the voice track are reported next to failed tool calls.
- The spoken form is worth 35 points of entity accuracy (91 % vs 57 % when TTS reads the written text). [EXP-012](experiments/EXP-012-voice-pipeline-check.md) is complete.
- Stage 3 gate met.

## 2026-12-14 · Voice track built and checked (stage 3, issues #23–#26)

- The voice track runs online: every customer turn, the opening included, becomes a voice request; a worker process in its own environment speaks it with Piper, sends it through a simulated phone line (8 kHz, G.711 A-law, pink noise at 20 dB) and transcribes it with faster-whisper. Requests are batched per round like the LLM customer, and transcripts are cached by text, voice, noise seed and worker settings. See [ADR-0018](adr/0018-voice-channel.md) and [VOICE](VOICE.md).
- Identifiers are spoken as a caller would say them, digit by digit (`voice.speech.speakable`). Without that, TTS read customer numbers as millions.
- Every voice was measured clean and over the line. The line itself costs little; the voice costs a lot: German pool 7.5 % WER, English single-speaker voices 7.9 %, LibriTTS-R speakers 13.5 % (they lose most IBANs), MLS 31 %. MLS is excluded. See [EXP-012](experiments/EXP-012-voice-pipeline-check.md).
- The check found a fault in the metric itself: Whisper writes spelled digits as words and "kWh" as "kilowatt hours", which WER counted as errors. Fixed before any baseline used it.
- Whisper (about 1 GiB) shares the 8 GB GPU with vLLM at 0.7 after a warm-up. On the workstation, though, the full voice run needs more Windows commit memory than is free while other programs run: the first attempt was lost when Windows stopped WSL. A guard now stops a run before that happens. Pilot on 30 tasks: WER 8–9 %, 74 of 75 values heard right.

## 2026-12-14 · Dev grows to 1,000 tasks (stage 2, issue #22)

- Run-to-run variance measured with Qwen3.5-2B: a greedy rerun gives the same score on all 500 tasks, though 16 conversations differ in wording (fp16 batching in vLLM). Three sampled runs differ by 0.6 points (standard deviation), well below the noise from the choice of tasks. See [EXP-011](experiments/EXP-011-dev-variance-and-size.md).
- Only 44 of the 88 tasks solved by some sampled run are solved by all three: a reason to report pass^k for final models.
- Dev now has 1,000 tasks. Untrained models disagree on few tasks, but trained models will disagree on many, and at 30 % disagreement a 5-point difference needs about 940 tasks. The first 500 are unchanged and become quick dev for development loops; earlier results are on them and labelled so.

## 2026-12-14 · The 2B model cannot play the customer (stage 2, issue #19)

- The LLM-simulated customer works as a mechanism: one batched call per round for all episodes, a scripted opening and language switch, no leaked values. See [ADR-0017](adr/0017-llm-simulated-customer.md), now accepted for the design.
- Qwen3.5-2B as the caller withholds too much: asked for identity, it gives the right customer number in 76 % and the right birth date in 68 % of cases (scripted: 94 % and 91 %). It also swaps roles and talks about its instructions. A revised prompt removed the role swaps but not the gap, on tasks it was not tuned on. Rejected. See [EXP-010](experiments/EXP-010-llm-customer-validation.md).
- Acceptance thresholds for the next candidate are fixed in ADR-0017. Until one passes, v0.1 numbers use the scripted customer.

## 2026-12-14 · Zero-shot baselines on dev (stage 2, issue #21)

- Three more open models on dev: Qwen3.5-0.8B 15.0 %, Qwen3-0.6B 1.0 %, Qwen3-1.7B 0.4 %. None beats doing nothing (18.4 %), and none solves a task that doing nothing fails. Qwen3.5-2B (15.8 %, 6 real solves) stays the base model. See [EXP-009](experiments/EXP-009-zero-shot-baselines-dev.md) and the table in [results](results/README.md).
- The Qwen3 models rarely say they are an AI (P1 broken in about 95 % of episodes), and Qwen3-1.7B invents IDs and a birth date to call tools. Size does not help zero-shot; following the prompt's rules does.
- Qwen3-1.7B runs with a 15,360-token context on the workstation: its full-attention KV cache for 16,384 tokens does not fit next to the weights. No episode reached the limit.

## 2026-12-14 · Evaluation harness and first baseline (stage 2, issues #18 and #20)

- The harness runs any model through dev or test with vLLM: all episodes step in lockstep, one batched call per turn; Qwen3.5 XML and Qwen3 JSON tool calls are parsed; metrics follow the [EVAL_PROTOCOL](EVAL_PROTOCOL.md) with bootstrap intervals. A 30-task pilot checks parsing and memory before every full run.
- First baseline: zero-shot Qwen3.5-2B scores 15.8 % on dev, 2.6 points **below** doing nothing (18.4 %), with only 6 real solves in 500 tasks. It loses easy tasks by acting without verifying and mostly ends the contact after one message. SFT before GRPO stays. See [EXP-008](experiments/EXP-008-zero-shot-qwen35-2b-dev.md).
- The text checks were measured against 110 hand-labelled replies. Three faults fixed: P1 accepted denials ("I am not a bot"), P7 missed common offers, and P8 judged English replies German when they named a German customer. Floors and the dev result are unchanged. See [REWARD_AUDIT](REWARD_AUDIT.md#text-checks-against-labelled-wording-issue-20).

## 2026-12-14 · Benchmark splits frozen (stage 2, issue #17)

- Train and dev are public seed ranges; test seeds come from a secret outside the repository, because the generator is public. The manifest publishes counts and hashes only. See [benchmark/README](benchmark/README.md).
- Cancellations with a language switch and moves without a customer ID appear only in test, to measure generalisation to unseen combinations.
- Stage 2 issues #17–#22 created.

## 2026-12-14 · Stage 1 gate closed (issue #16)

Every condition of the stage 1 gate in the [PLAN](PLAN.md) is met:

| Condition | Result |
|---|---|
| Oracle scores 1.0 on every generated task | 2,000 of 2,000 tasks directly; 300 of 300 through the scripted customer and the TRL environment |
| Each floor measured | 8 floors on 2,000 tasks ([REWARD_AUDIT](REWARD_AUDIT.md)) |
| Refuse-all ≤ 25 % | 16.4 % |
| Reward-hacking audit recorded | [REWARD_AUDIT](REWARD_AUDIT.md): one hack found and closed (H1) |
| ≥ 90 % line coverage on the scorer | `reward.py` 100 %, `policy` 99 %, package 99 % (enforced in CI) |

Next: stage 2, benchmark v0.1 (splits, evaluation harness with vLLM, first baseline models). The SFT data for stage 4 must teach the `reply_to_customer` format (EXP-007).

## 2026-12-14 · Floors measured, one reward hack closed (stage 1, issue #15)

- Every "do nothing" floor scores 16.4 % on 2,000 tasks, under the 25 % limit: exactly the tasks where refusing is correct. Handing everything to a person scores 10.2 %, reading everything 8.5 %. The oracle scores 100 %.
- Found and closed a hack: listing many numbers and dates in one reply raised a do-nothing agent to 24.2 %. A reply now counts for a fact only if it states at most 4 values of that kind; the flooder is back to 16.4 %. See [REWARD_AUDIT](REWARD_AUDIT.md).
- Known weakness: the AI-disclosure pattern also matches a denial ("I am not an AI"). Tracked for an adversarial wording test set in stage 2.

## 2026-12-14 · The environment runs inside TRL (stage 1, issues #13 and #14)

- A scripted customer answers the agent in German or English from the task's hidden facts and plays complications C1, C2, C6 and C7.
- `StromdeskEnv` is both TRL's `environment_factory` and the episode runner for any other agent. The agent talks to the customer through a `reply_to_customer` tool, because TRL ends a rollout at the first answer without a tool call ([ADR-0016](adr/0016-customer-turns-as-a-tool.md)).
- Replaying the oracle's actions through the environment and the customer scores 1.0 on all 300 tested tasks.
- Smoke run with Qwen3.5-2B: the adapter works, at 6.31 GiB peak. The untrained model scored 0 in every episode and never talked to the customer, so SFT comes before GRPO. See [EXP-007](experiments/EXP-007-grpo-smoke-real-environment.md).
- WSL crashed once when a training run and two sweeps ran at the same time; heavy jobs now run one at a time, with WSL capped at 12 GB.

## 2026-12-14 · Stage 0 gate closed (issue #8)

- GRPO with Qwen3.5-2B under Unsloth fits: 4.85 GiB peak on the toy environment, 17 s per step. See [EXP-006](experiments/EXP-006-grpo-memory-qwen35-2b.md).
- [ADR-0008](adr/0008-base-model-family.md) (Qwen3.5, fallback Qwen3) and [ADR-0009](adr/0009-training-stack.md) (TRL + Unsloth, fp16) are Accepted. Every stage 0 pass condition in the [PLAN](PLAN.md#stage-0-hardware-checks) is met.
- Risks: R02 retired; R01 mitigated (works, slow in training); R04 retired at toy scale; R05 open until long episodes are measured in stage 5.
- On the workstation, GRPO generates with Unsloth and vLLM serves evaluation; they do not fit together in 8 GB.

## 2026-12-14 · vLLM and the voice path work on the workstation (stage 0, issues #4 and #7)

- vLLM 0.35 serves Qwen3.5-2B on the RTX 2070 once the vision tower is left out (`language_model_only=True`): correct tool call, 83 tokens/s for one sequence, 782 tokens/s for 32. Its linear-attention kernels run on sm_75, which retires R01 for inference and R02. See [EXP-003](experiments/EXP-003-vllm-sm75.md).
- Voice round trip (Piper → telephone line → Whisper large-v3-turbo): English entities 24/24; all errors were German numbers ("84" heard as "4 und 80"). Whisper needs 0.9 GiB and runs at 0.08 × real time. Piper's output differs between runs, so benchmark audio will be generated once and frozen. See [EXP-005](experiments/EXP-005-voice-round-trip.md).
- vLLM and the voice tools each get their own environment, and Piper (GPL-3.0) runs only as a separate program ([ADR-0015](adr/0015-tool-environments-and-gpl-boundary.md)).

## 2026-12-14 · Environment core: world, tools, policy, reward, tasks (stage 1, issues #9–#12)

- A seeded world generator builds 30 synthetic customers with contracts, meter readings and bank details (IBANs deliberately fail the checksum). The same seed always gives the same database and the same state hash.
- Eleven back-office tools with bilingual descriptions. They validate arguments and log every call, but do not enforce policy ([ADR-0007](adr/0007-tools-do-not-enforce-policy.md)).
- Policy clauses P1–P10 as deterministic checkers over the finished episode. Text checks (AI disclosure, continuation offer, dates, language) are patterns, not a model.
- The reward is three binary gates (policy, state hash, stated facts); the package's test coverage must stay at or above 90 % in CI.
- The task generator draws intent × complications × language from a seed; the oracle solves all 2,000 tasks swept so far with reward 1.0, and 28.7 % of tasks have "no write" as the correct outcome. Mutated oracle episodes (no AI disclosure, fact missing, wrong state, third-party caller) score 0.
- Case summaries and the optional customer ID of a hand-over are left out of the state hash, so two correct hand-overs compare equal.

Next: issue #13, the scripted customer.

## 2026-12-14 · Multi-turn GRPO toy runs (stage 0, issue #5)

- A two-tool toy environment (`verify_identity`, `submit_meter_reading`; one rule) trained Qwen3-0.6B for 20 GRPO steps through TRL's `environment_factory`, with plain TRL and with Unsloth. See [EXP-004](experiments/EXP-004-grpo-environment-factory.md).
- Unsloth: 2.5 s per step versus 12.4 s with plain TRL; both under 1.8 GiB.
- In 19 of 20 plain-TRL steps all four rollouts scored 0, so there was no learning signal. This is risk R07 in miniature and supports SFT before GRPO.
- Unsloth silently replaced the pinned model with its own mirror; every training script now sets `use_exact_model_name=True`.

## 2026-12-14 · Qwen3.5-2B runs in fp16 (stage 0, issue #2)

- Qwen3.5-2B produced correct `verify_identity` tool calls in German and English, in Qwen's XML tool-call format.
- fp16 inference matches the fp32 reference: top-1 agreement 99.8 %, mean KL 2 × 10⁻⁶.
- 200 steps of fp16 LoRA training: no NaN or inf losses, 5.34 GiB peak memory, 1.25 s per step.
- The toy task was already solved by the base model, so the run shows numerical stability, not learning.
- The linear-attention layers run on the PyTorch fallback, so generation is slow (17–19 tokens/s once warm). See [EXP-002](experiments/EXP-002-qwen35-fp16.md).
- [ADR-0008](adr/0008-base-model-family.md) stays Proposed until the GRPO memory check (issue #5).

Next: issue #4, vLLM on sm_75.

## 2026-12-14 · GPU environment ready (stage 0, issue #1)

- Training stack installed in WSL2 as the `train` extra: torch 2.14.1 (CUDA 13.0), transformers 5.18, PEFT 0.22, TRL 1.19, bitsandbytes 0.51, Unsloth 2026.12.8.
- Measured on the RTX 2070: compute capability 7.5, bf16 not native, fp16 matmul 22.0 TFLOP/s vs fp32 6.7, 7 GiB usable memory. See [EXP-001](experiments/EXP-001-gpu-environment.md).
- Unsloth writes compiled code into the working directory by default; `UNSLOTH_COMPILE_LOCATION` is now documented and the folder is ignored.

Next: issue #2, Qwen3.5-2B in fp16 on Turing.

## 2026-12-13 · Project start

- Defined the project: an RL environment, a benchmark and a post-trained small model for customer service of a fictional German electricity supplier. See [PLAN](PLAN.md).
- Fixed scope: German and English ([ADR-0003](adr/0003-languages-de-en.md)); text and voice, no images ([ADR-0004](adr/0004-modalities-text-voice.md)); voice as an ASR → agent → TTS cascade ([ADR-0005](adr/0005-voice-cascade.md)).
- Fixed the scoring principle: rewards computed by code from database state and policy clauses, no LLM judge ([ADR-0006](adr/0006-rewards-by-code.md)); tools log policy breaches instead of blocking them ([ADR-0007](adr/0007-tools-do-not-enforce-policy.md)).
- Proposed Qwen3.5 as base model family with Qwen3 as fallback ([ADR-0008](adr/0008-base-model-family.md)) and TRL + Unsloth in fp16 as training stack ([ADR-0009](adr/0009-training-stack.md)); both to be confirmed by stage 0 hardware checks.
- Reviewed prior art: no energy-domain or voice customer-service agent benchmark with programmatic checks was found. See [PRIOR_ART](PRIOR_ART.md).
- Created the repository, documentation and CI.

Next: stage 0 hardware checks (issues in milestone *Stage 0*).
