# I1 decision log

## December 8, 2026 — Discovery lock

The first run in v1.1 uses the contextual conflict track, starting with 40 newly authored neutral situations. Each of the eight Pythia answer pairs contributes five situations. Two observations, two mappings, two clause orders, and two wording templates produce 640 matched variants and 5,120 prompts across A–G and O. The preregistered primary contrast is D − A. The gates, secondary contrasts, and interval procedure are in the pilot lock. [Pilot protocol](i1_protocol.md)

The design uses clause position for the oracle and archive text to match the lengths of A–F. The earlier answer tokens occupy the same positions in A, B, D, and E. The audit retains every matching record and gives full examples for each answer pair. Arm C uses an alternate phrase for each state. Treat equivalence of those phrases as a premise of the design.

The prepared files are in `outputs/phase20/interference-tracing/i1-pilot-v1`.

| File | SHA-256 |
| --- | --- |
| `manifest.json` | `6d08c22b02db42297822666b4efb1c02321da1aa0a6603f6286c6c6d0873c3aa` |
| `audit.json` | `962f55cd78f3195f7c6b7a543c6d7c3e07193a6972d26d7027768ea26b4d28ec` |
| `phase20-i1-pilot-v1.zip` | `c6e848a06d117f317445191275e4f43a903e75c6f13a71c97a49c9148fb8f272` |

## Verification before scoring

- Regenerating the manifest and audit with the pinned tokenizer reproduced both checksums.
- A small randomly initialized GPT-NeoX on CPU scored one matched variant across all eight arms. Batch size four and scalar scoring selected the same answers in all eight cases. The maximum logit difference was `1.56e-8`.
- Synthetic logits exercised all eight score files and all 5,120 CSV rows, reuse of completed groups, and both G0 decision paths. A simulated reporting failure preserved the completed group, log, attempt record, and verified checksums in the partial archive.
- The separate Colab smoke test provisioned an NVIDIA L4 with 22.0 GiB of visible GPU memory, completed the FP16 check, and returned `outputs/phase20/interference-tracing/colab-smoke.json`.

Before the Colab run, G0 and the identity contrasts had no empirical values. Confirmation requires a new set of originals.

## Run record

Keep the full archive with each discovery run. The manifest holds every prompt, both candidates, the gold label, and the matched variant ID. Each completed answer-pair file holds the raw logits, choices, runtime, and batch audit. The complete run adds `behavior.csv`, `report.json`, and `report.md`, including every arm and contrast even if G0 fails. `run.log`, `attempts.jsonl`, and `out/SHA256SUMS` preserve the attempt history and file checksums. On a scoring or reporting error handled by the runner, the archive includes the groups already saved and the available logs. [Run README](README.md)

## December 8, 2026 — Spec v1.2

The updated source keeps the I1 pilot design and adds I8 and I9. The discovery run uses the existing frozen bundle on Colab. The new I2 manifest and audit were prepared with the same tokenizer. [v1.2 work plan](v1_2_plan.md)

| I2 file | SHA-256 |
| --- | --- |
| `i2-probe-v1/manifest.json` | `62d2798b12a16ac3e067a786daed72dfc2b5fcffb02258d4741ab53c06aae5c2` |
| `i2-probe-v1/audit.json` | `facf8d572d92567244001f90e18b6eb84cb8c7963f49eaff899082ba06e1d600` |

The audit checked all 4,096 paired cases, independent old and current mappings, disjoint originals between splits, held-out answer pairs, and exact position matching between rule and neutral prompts. The pre-answer collector passed a CPU smoke test on an untrained 32-block GPT-NeoX for 128 rows. The maximum logit-lens parity delta was `1.49e-8`. This verifies collection and indexing. I2 representation claims require the pinned checkpoint and prespecified probe analysis. [I2 protocol](i2_protocol.md)

## December 8, 2026 — I1 discovery result

The pinned Pythia 6.9B checkpoint completed all 5,120 prompts on Colab L4. All eight groups fell back to batch size one and passed the scalar check with zero observed logit difference. The local verification matched all archive checksums and regenerated the original CSV and two reports byte for byte. The Colab session was released after the files were verified.

G0 fell short. Fresh accuracy was 88.13% and oracle accuracy was 98.13%. The matched conflict cost F − A was 11.88 percentage points (95% interval 9.22 to 14.53) against the locked 15-point threshold. The primary D − A contrast was 10.78 points (corrected interval 7.34 to 14.38). It clears the numerical contrast threshold, while the discovery decision also requires G0. G1 confirmation is pending.

In a post-hoc check, F exceeded fresh G by 9.22 points (descriptive 95% interval 5.78 to 12.81), while G exceeded A by 2.66 points (−0.47 to 5.94). The matched conflict cost varied from 2.50 to 17.50 points across answer pairs. The comparison with G changes context length and framing together, so the source of that difference is unresolved. The discovery revision will test a second unrelated context at the same length, alongside the existing archive context, to check sensitivity to framing. Keep all eight answer pairs and publish a new lock before scoring the revision. Retain the G0 decision from this run.

The archive is `outputs/phase20/interference-tracing/i1-pilot-v1/results.tar.gz`, SHA-256 `4cf006f41d7712cf2a34ae33fcad459079189ee6332165f87c8ce5223a5d7d1d`. The extracted `verified-results` directory contains all eight original score files, `behavior.csv`, `report.json`, `report.md`, attempt metadata, and the run log. `discovery-diagnostic.json` records the post-hoc checks alongside the archive.

## December 8, 2026 — v1.2 discovery follow-up

F2 replaced the two archive lines with length-matched museum text on the same 640 variants. The manifest was frozen before scoring with SHA-256 `0c86f0bc99c8868ae05f5d97fa3948faf5b6b23ad14246a734142f9e46b8a916`. Accuracy reached 95.31%. The corrected accuracy contrasts were F2 − F at −2.03 points (−3.44 to −0.62), F2 − A at +9.84 points (6.56 to 13.28), and F2 − G at +7.19 points (3.44 to 11.25). Both neutral contexts exceeded the fresh baseline. Changing the neutral wording changed accuracy even with token lengths matched. The original G0 decision remains below threshold.

I2 collected 4,096 train/tune rows using 32 originals. Lens logits and candidate probabilities were saved at all 33 states. Role means were saved at states 0, 8, 16, 24 and 32. The maximum final-state parity difference was 0.015625 logit. On tune, state 32 was 53.125% correct for conflict versus 100% for matched neutral, and 89.84% for agreement. The post-hoc order check was 58.59% correct with the current rule first and 47.66% with it last. Only four of 128 matched order pairs followed the predictions of a last-rule heuristic in both orders.

The best conflict-tune balanced accuracy among the saved linear probes was 53.125%, for the gold answer at state 16 on the last prompt token. These are preliminary train/tune estimates. The held-out set, generation study, and formal G2 tests remain pending. I1 and I2 use different designs, so the larger I2 behavior gap does not change the I1 G0 decision.

Both jobs completed on Colab L4 and all raw results were verified locally. The session was released. The combined report, chart, checksums, F2 scores, and all 32 I2 array and metadata pairs are under `outputs/phase20/interference-tracing/v1.2-followup`.
