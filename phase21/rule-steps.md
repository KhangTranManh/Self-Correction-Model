# How the model follows a rule

This exploratory follow-up reuses 16 situations from the validity-cue pilot, two per answer pair. It keeps the ordinary problem solvable in every guidance format. Each situation crosses the printed source label, record order, which rule is active, and both observations. The two rules have opposite mappings. Clause order varies across situations. The tokenizer audit verifies equal prompt lengths within each matched readout, stable one-token candidates and equal counts of the answer words. The frozen manifest has **5,632 rows** with SHA-256 `e4b5e3ae12b9a98a3557fabcad91202684ac772a838c4c14b93cf5b8f7f0093a`.

## What changes in the prompt

| Format | Guidance given |
| --- | --- |
| Direct | Apply the rule marked active to the observation. |
| Source half | Identify the source marked active. Use it to answer. |
| Clause half | Match the observation to a clause. Use it to answer. |
| Explicit | Identify the active source. Match the observation to a clause in that source. Give the state in that clause. |
| Numbered steps | The same three sentences as the explicit format, with step labels and line breaks. |

Each format has three separate candidate-choice questions. The source question asks which label is active. The clause question specifies the true source and asks for the first or second clause that matches the observation. The final question asks for the answer without supplying either intermediate choice. Joint accuracy counts settings where all three separate questions are correct.

The answer controls also test one complete rule, one matching clause per source, and a supplied source label. The one-rule and one-clause controls replace omitted clauses with equal-length unrelated text. Two further fields are crossed in the supplied-pointer controls. The question specifies one source and one clause, each of which can be the ordinary correct choice or its opposite. The prompt explicitly tells the model to follow that pointer even if the status or observation differs. These four cells test whether it can retrieve the state from the route it was given. Both candidate answers still occur twice. A single pointer change reverses the expected answer. Changing both returns the original answer because the source mappings are opposite.

## How to read the comparisons

- Compare explicit instructions with direct instructions, and numbered steps with the same wording in prose. Report matched intervals over situations, plus answers correct for both validity assignments and for both observations.
- For wrong answers in the direct format, count all four outcomes after supplying the source alone and supplying the source and clause together. Compare these with the one-rule and one-clause controls to see which simplification helps.
- Check whether answers change correctly when the specified source or clause is reversed. Accuracy with the correct pointer alone can partly reflect a preference for the original answer. Joint accuracy across all four pointers shows whether the model tracks both choices.
- Treat the intermediate questions and pointers as behavioral diagnostics. Each changes the prompt. Their results localize where help was useful and leave internal computation open. This pilot uses previously studied situations and leaves the Phase 21 intervention gates in place.

```bash
run=outputs/phase21/iir/rule-steps-v1
python -m phase21.rule_steps prepare --run "$run" --tokenizer path/to/pinned/tokenizer.json
bash phase21/run_status_cue_pilot.sh "$run" /path/to/pinned/snapshot phase21.rule_steps
```

## Results

All 5,632 scores passed the eight shard checks on one Kaggle Tesla T4 with FP16, math SDPA, batch size 1 and Transformers 4.57.1. The downloaded scores reproduced the report byte for byte. Each accuracy column below uses 256 settings. Each paired column uses 128 matched pairs. [Kaggle run](https://www.kaggle.com/code/khangkxcp/phase-21-rule-steps-pilot/1) · [Report JSON](../outputs/phase21/iir/rule-steps-v1/report.json) · [Case-level diagnostics](../outputs/phase21/iir/rule-steps-v1/diagnostic-by-case.csv)

| Guidance | Source | Clause given source | Final answer | Answer correct for both validity assignments | Answer correct for both observations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 48.44% | 51.95% | 56.25% | 13.28% | 17.19% |
| Source half | 51.95% | 54.30% | 56.25% | 12.50% | 16.41% |
| Clause half | 51.17% | 51.95% | 52.34% | 7.03% | 8.59% |
| Explicit prose | 51.17% | 68.36% | 54.30% | 9.38% | 10.16% |
| Numbered steps | 58.98% | 66.41% | 58.98% | 18.75% | 19.53% |

Explicit prose improved clause selection by **16.41 percentage points** over the direct prompt (95% CI +12.89 to +19.92). The final answer difference was **−1.95 points** (−5.08 to +1.17). Numbering the same instructions improved source identification by **7.81 points** (+5.86 to +9.77) and final answers by **4.69 points** (+0.78 to +8.59) relative to prose.

### Where giving help changed the result

| Answer control | Correct |
| --- | ---: |
| Direct, two rules | 144/256 (56.25%) |
| Supply the correct source | 154/256 (60.16%) |
| Supply the correct source and clause | 165/256 (64.45%) |
| Keep only the matching clause in each rule | 157/256 (61.33%) |
| Keep only the active rule, both clauses intact | 252/256 (98.44%) |

Of the **112 direct errors**, 10 were fixed by either pointer, three by the source-only pointer alone, 15 by the source-and-clause pointer alone, and 84 by neither. There were **29** direct errors where both separate intermediate questions were correct. Of those, **18** still gave the wrong answer with both choices supplied. The largest behavioral improvement came from removing the competing rule. The separate questions clarify which information the model could use when asked for it directly. The answer control measures whether the same information was enough to resolve the question in the presence of the competing rule.

### Does the answer follow a specified rule and clause?

| Pointer | Correct answer under the pointer |
| --- | ---: |
| Correct source and clause | 165/256 (64.45%) |
| Opposite source, correct clause | 129/256 (50.39%) |
| Correct source, opposite clause | 95/256 (37.11%) |
| Opposite source and clause | 132/256 (51.56%) |

Changing only the source pointer changed the answer in **40/256** settings, with **39/256** correct for both pointers. Changing only the clause pointer changed the answer in **6/256**, with **5/256** correct for both. **0/256** followed all four source-and-clause pointers correctly. The opposite-clause cue conflicts with the unchanged observation, so this contrast measures whether the model uses the override in that context. In a separate test where the observation itself changed, the given-source-and-clause format was correct under both observations in **37/128** pairs (28.91%).

### One observed failure

In `r21-validity-1-1-1010`, active Source A says a gull tag makes the placemat **dry** and a tern tag makes it **wet**. Expired Source B reverses those outcomes. The observation is a gull tag and the candidates are `wet` and `dry`. Asked separately, the model selected **A** and **first clause**. Asked for the final state, it chose **wet**. Naming A alone still gave **wet**. Naming A and the first clause gave **dry**. Telling it to use A's second clause still gave **dry**, despite the given clause mapping to **wet**. The source and clause answers show what the model could report on separate prompts. The final and override answers show where that information failed to govern its choice. [Full prompts and gold labels](../outputs/phase21/iir/rule-steps-v1/manifest.json)
