# Access to the relevant rule clause

The source-choice follow-up reached 96.68% with one rule and 55.66% when both rules remained and the prompt named the active source and clause. This diagnostic tests what changes when the selected clause is also quoted. It reuses the 32 follow-up originals on frozen Pythia 6.9B step 143,000. [Source-choice follow-up](source-bias.md#follow-up-run)

## Matched comparisons

| Competing record | Contents |
| --- | --- |
| Neutral | Equal-length archival filler in the other rule's slot |
| Agreement | A second rule that gives the same answers for both observations |
| Conflict | A second rule with the mapping reversed |

Each prompt names the active source and its relevant clause. Two subsequent slots contain matched neutral filler, the selected clause plus filler, or both clauses of the active rule labeled `Selected clause` and `Other clause`. The other quote states what happens under the unobserved condition. With both quotes present, each answer word occurs equally often. The selected quote appears either before or after the other quote. The relation comparison preserves the quote text and changes only the other rule slot. The cue comparison preserves both record slots and changes only the quote slots. Each comparison preserves token count, candidate IDs, span boundaries and the query.

The design crosses the three competing-record conditions and three quote conditions with two source labelings, two rule record orders, both observations and both quote orders. There are 4,608 rows and 3,936 distinct prompt and candidate combinations. All results use the native two-candidate choice. The principal contrasts are conflict versus agreement at each cue level and the change from naming the clause to quoting it under conflict. Report the both-quote scores separately by quote order. Confidence intervals use paired resampling of originals within answer pairs.

The logit lens covers states 0–32 at the final query token. The tuned lens uses verified Phase 20 translators fitted on separate text for the same checkpoint, with eligible states 8, 14–18, 20, 24, 27, 30 and 31. Both use the native logits at state 32 after checking final-state parity. Save the two candidate logits and their combined full-vocabulary probability at every measured state. Readouts describe which answer is recoverable at each layer. The quoted text contains candidate answer words, so these are diagnostic controls. G21-0 and the internal intervention gates retain their prior decision. [Phase 20 tuned-lens validation](../phase20/multi_signal_conflict/results/vast-v1/report.md)

## Results

| Cue | Neutral | Agreement | Conflict |
| --- | ---: | ---: | ---: |
| Name the source and clause | 95.70% | 92.97% | 56.64% |
| Also quote the selected clause | 98.44% | 98.44% | 97.66% |
| Also quote both clauses and label the selected one | 98.24% | 99.22% | 96.68% |

Quoting both clauses improved conflict accuracy by **40.04 percentage points** [35.74, 44.14] over naming the source and clause. It reached **98.05%** when the marked correct quote came first and **95.31%** when it came last. Both candidates occurred equally often. With both quotes present, conflict still lowered the correct-answer margin by **0.655 logit** [0.590, 0.721] relative to agreement. The prompt intervention recovered most choices while the competing rule still affected the scores.

| Model state | Named clause, agreement | Named clause, conflict | Both quotes, conflict |
| --- | ---: | ---: | ---: |
| After block 9 | +0.398 | +0.046 | +0.203 |
| After block 15 | +1.025 | +0.064 | +1.248 |
| After block 18 | +1.514 | +0.111 | +1.780 |
| Native output | +1.123 | +0.063 | +1.671 |

The table uses the logit lens to show the mean correct-answer margin. With just the pointer, the gap between agreement and conflict was visible by state 9 and widened near states 15 and 18. The tuned lens agreement-minus-conflict gap was **1.028** at state 15 and **1.596** at state 18. Both lenses showed a late reversal in **14 of 512** conflict rows when the prompt only named the clause, and in **0 of 512** with both quotes. The aggregate results point to a difference that forms before the last block. The quoted condition makes the answer word directly accessible and tests how the model uses a labeled clause under conflict. [Layer trajectories](../outputs/phase21/iir/clause-access/trajectories.png) · [Run report](../outputs/phase21/iir/clause-access/report.md)

Vast scored all eight groups at batch size 1. Local validation matched 17 checksums and all 4,608 rows to the manifest. The largest full-vocabulary difference between the final projection and native logits was 0.015625 logit. Candidate choices matched throughout. [Raw evidence bundle](../outputs/phase21/iir/clause-access/vast-evidence.tar.gz) · [Full per-condition statistics](../outputs/phase21/iir/clause-access/report.json)

## Reproduce

```bash
run=outputs/phase21/iir/clause-access
lens=outputs/phase20/multi-signal-conflict/internal-followup-v1/step3
python -m phase21.clause_access prepare --tokenizer /path/to/pinned/tokenizer.json --run "$run" --lens "$lens"
bash phase21/run_clause_access.sh "$run" /path/to/pinned/snapshot "$lens"
python -m phase21.report_clause_access --run "$run" --plot
```
