# Prior art

Status: **v0.1, 2026-12-13.** Citations marked *to verify* will be checked against the primary source before benchmark v0.1 is tagged.

## Agent benchmarks with programmatic checks

| Work | What it does | What stromdesk takes from it | How stromdesk differs |
|---|---|---|---|
| τ-bench (Yao et al., [arXiv 2406.12045](https://arxiv.org/abs/2406.12045)) | Retail and airline agents; JSON database, Python tools, Markdown policy; scored on final database state; introduces pass^k | Final-state scoring; policy as a document; pass^k | Energy domain; German law; bilingual; voice track; numbered clauses with per-clause violation reporting |
| τ²-bench (Barres et al., [arXiv 2506.07982](https://arxiv.org/abs/2506.07982)) | Adds a dual-control telecom domain, gold-action replay with state hashes, compositional task generation | Gold program replayed on a copy of the database; hash comparison; generator design | Tools log rather than enforce; communication checked without an LLM judge |
| τ-bench localisation by LILT (arXiv 2611.07203, *to verify*) | Localises τ-bench domains into German and other languages | Evidence that native localisation matters | Native German policy grounded in German energy law rather than translated domains |
| Ticket-Bench ([arXiv 2509.14477](https://arxiv.org/abs/2509.14477)) | Multilingual (incl. German) multi-step function calling for ticket purchases; LLM-free checks; regional localisation | Regional entities instead of translation; LLM-free checking | Customer-service policy, identity verification, voice |
| BFCL, ToolSandbox, AppWorld | Function-calling and stateful tool-use evaluation | Milestones and "minefields" (events that must or must not happen); collateral-damage checks | — |

## Training small tool-use agents with RL

| Work | Finding relevant here |
|---|---|
| CacheRL ([arXiv 2606.14179](https://arxiv.org/abs/2606.14179)) | GRPO added about 3 points over a strong SFT baseline for a 4B tool-calling model; many groups had zero advantage under pure outcome reward |
| *When the Loop Closes* (NeurIPS 2026, [conference page](https://neurips.cc/virtual/2026/171163)) | Multi-turn GRPO in the real tool loop raised a 2B agent from 4.3% to 58.7% task completion; single-turn RLVR did not beat SFT |

These two results point in different directions; stromdesk's main research question is which pattern holds in this domain.

## Voice agents

| Work | Finding relevant here |
|---|---|
| VoiceAgentBench ([arXiv 2510.07978](https://arxiv.org/abs/2510.07978)) | ASR + LLM cascades outperform speech-native models on spoken tool use; the gap widens outside English |
| τ-Voice ([arXiv 2603.13686](https://arxiv.org/abs/2603.13686)) | Voice agents complete far fewer tasks than text agents on the same tasks, and fewer still with noise and accents |

## Legal sources for the policy (simplified in the benchmark)

- Stromgrundversorgungsverordnung (StromGVV) § 13 (instalments), § 20 (cancellation of basic supply): [gesetze-im-internet.de/stromgvv](https://www.gesetze-im-internet.de/stromgvv/)
- Energiewirtschaftsgesetz (EnWG) § 40a (self-reading), § 41b (cancellation, moving): [gesetze-im-internet.de/enwg_2005](https://www.gesetze-im-internet.de/enwg_2005/)
- Bürgerliches Gesetzbuch (BGB) § 309 Nr. 9 (contract terms)
- EU AI Act (Regulation (EU) 2024/1689), Art. 50(1): disclosure of interaction with an AI system
