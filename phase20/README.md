# Phase 20 — Mechanisms behind rule selection and rule execution

Phase 19 measured rule following and rule switching at the behavioral level. Phase 20 asks whether choosing the rule in force can be controlled separately from carrying it out, and when in pretraining any such mechanism forms. The design document is *Phase 20 — Developmental Mechanistic Mapping of Behavior and Capability* (research protocol v2, December 8, 2026). Each round asks one question, locks its stopping gate before running, and opens only after the previous round passes.

## Evidence at a glance (December 8, 2026)

Pythia 6.9B, step 143,000. The full tables, intervals and caveats are in the [evidence summary](results/evidence-summary.md).

| Question | Result | Status |
| --- | --- | --- |
| Does an expired rule cost accuracy beyond the load of two sources? | C4 − C5 = +33.1 points (+30.9 to +35.2). A second agreeing rule does not hurt: C4 − C3 = +4.4 | Supported; replicates Phase 19 |
| Does contradicting stored knowledge cost accuracy? | C1 − C2 = +28.1 points (+24.1 to +32.5); +40.9 with a strong prior | Supported |
| Does the model use the validity cue to choose the rule? | C6 = 50.0% (49.5–50.6) when B comes first. Both cue settings are right in only 2.5–18.2% of cases | No; conflict-map gate failed |
| Can it state the current rule under conflict? | Content query: 96.5% with T0+, 55.5% with T1 | Often not |
| Where does the interference sit? | The expired rule's answer token (states 6–9) and the subject and condition tokens (8–12) | Located as a disruption, not a content-specific site |
| Do P and S share a site? | Only P passed the Round 1 gate, at the threshold | Open |

## Starting point from Phase 19

| Final checkpoint | 6.9B | 12B |
| --- | ---: | ---: |
| T0+ (length-matched note) | 82.0% | 89.1% |
| T1 (expired rule in the prompt) | 48.4% | 46.9% |
| Switching cost T0+ − T1 | 33.6 points (25.0–43.0) | 42.2 points (35.2–50.8) |
| T3c (explanation demonstration) | 75.0% | 97.7% |

## Functions tested (F1–F8)

| Test | Design | Status |
| --- | --- | --- |
| F1 Knowledge retrieval | No rule; familiar versus neutral | Phase 19 prompts, used in Round 1 |
| F2 Rule representation | Two-clause rule; reversed mapping | Phase 19 prompts, used in Round 1 |
| F3 Dual-rule retention | Two scopes A and B, both valid | New task; needs a behavioral gate (Round 2) |
| F4 Conflict detection | Two rules that agree or conflict | New task; needs a behavioral gate (Round 2) |
| F5 Rule selection | Two fixed rules; change the in-force marker and order | New task; Round 1 adds a descriptive selection query |
| F6 Rule execution | One rule, oracle scope (T0+) | Phase 19 prompts, used in Round 1 |
| F7 Dynamic switching | T0+, T1, T1r, T4, T5 | Phase 19 prompts, used in Round 1 |
| F8 Recovery | T2/T2c, T3/T3c | Phase 19 prompts; T3c in the Round 1 lens |

## Rounds

| Round | Scope | Condition to continue |
| --- | --- | --- |
| 1 | 6.9B final: selection queries on T0+, T1, T1r; logit lens; residual patching for S and P, chosen on discovery and tested on held-out | A cell with ≥ 30% held-out recovery whose interval excludes the sham. Otherwise stop at the lens and behavior report. **Done: P passes, S fails** |
| 2 | New F3–F5 tasks, behavioral gate, minimal marker pairs, scope and conflict probes | F5 passes its gate and the model responds to the in-force marker. **Precondition failed in the conflict-map C6 gate; the marker-based parts are not open** |
| 3 | Head and MLP localization, path patching | Selective replication on held-out; C(t) stays within a locked margin |
| 4 | Checkpoints 1k–143k at the located positions | Compare causal effects only where C(t) ≥ 70% |
| 5 | 12B, OLMo-2, independent task family | Transfer and limits |
| 6 | Capability-preserving intervention | Compare with prompting and harnesses on accuracy, tokens, latency, compute |

The conflict map is a separate package within Phase 20. It begins with C0–C6 behavioral checks, then uses layer interventions to decide whether to open head mapping. It has its own protocol lock and results folder. [Full study design](planned_conflict_map.md) · [GPU package](conflict_map/README.md)

### Conflict map result

The behavioral gate **did not pass** on held-out neutral items:

| Criterion | Result |
| --- | --- |
| C3 fresh execution | Pass: 87.8% (85.3–90.2) |
| C4 − C3, the agreeing-rule control | Pass: +4.4 (+2.4 to +6.6) |
| C6 above chance in each line order | **Fail**: AB 57.0% (56.0–58.0), BA 50.0% (49.5–50.6) |

The run used an A16 with the Phase 19 weight hash. Its protocol hash `18fa4dc9…` matches the manifest. The later span and head experiments need their own intervention lock, and this gate does not license them. [Gate report](conflict_map/results/report.md) · [Metrics](conflict_map/results/report.json) · [Extra paired statistics](results/conflict-map-extra-stats.json)

Gate N is the literature check on memory and context heads, binding IDs and proactive interference. It must be finished before Round 3.

## Interference tracing follow-up

The v1.2 spec starts by testing what the old context contributes when rule execution is already strong. The I1 pilot scored 5,120 prompts on Colab. The initial matched conflict cost was 11.88 points, and the second neutral control gave 9.84 points, both below the 15-point G0 threshold. The separate I2 discovery run scored 4,096 prompts and measured an accuracy drop from 100% to 53.12% on tune under conflict. I2 held-out testing, inhibition (I8), and concept observations (I9) are pending. [Interference tracing plan](interference_tracing/README.md) · [Decision log](interference_tracing/decision_log.md)

## Multi-Signal Conflict

This separate v1.1 track starts with an audit of the saved I2 scores and a behavioral pilot crossing familiar expectations with old-rule conflict. The R0 single-rule probe reached 96.09% balanced accuracy on tune. The interrupted A4 pilot has 3,430 verified scores across seven of eight groups. The final group and the complete interaction estimate are pending. [Multi-Signal Conflict](multi_signal_conflict/README.md) · [Partial A4 records](multi_signal_conflict/results/a4-t4/partial-records.tar.gz)

## Round 1

The analysis was locked before any Phase 20 score. [Round 1 protocol](protocol.md)

**Result (December 8, 2026).** The locked gate passes for P and fails for S, so the shared-location question stays open.
- The noise and answer-flip controls restore about as much as the clean patch. The effects therefore look like disruption of the source representation, not transfer of the correct rule: the expired rule's answer token in states 6–9 for S, and the subject and condition tokens in states 8–12 for P.
- The S sham carried the current answer word at the selected position in half the pairs. This is a design error, recorded but not corrected.
- Readout at the answer position rises from state 9 and is mostly complete by state 20.
- The content selection query falls from 96.5% on T0+ to 55.5% on T1.

A post-hoc check with leak-free controls changes the reading but not the locked decision.
- The shams now come from other answer pairs and contain neither candidate word.
- S: the clean patch beats these shams by 0.03–0.07, but noise matches it.
- P: the patch sits at the 0.30 threshold, and the pass depends on GPU numerics.
- Neither contrast shows a content-specific cell.

[Report](results/round1-report.md) · [Leak-free controls](results/round1-leakfree.md) · [Decision log](results/decision_log.md)

The code builds one frozen manifest from the Phase 19 prompts and runs everything in one GPU process. That process selects patching cells on discovery and only then patches held-out pairs.

| File | Role |
| --- | --- |
| [round1_manifest.py](round1_manifest.py) | Freezes prompts, named token positions, S and P pairs, and the discovery/held-out split |
| [mech.py](mech.py) | Logit lens, residual states, and batched residual patching for GPT-NeoX |
| [round1_run.py](round1_run.py) | GPU runner: behavior, selection queries, lens, discovery grid, cell selection, held-out patching |
| [round1_report.py](round1_report.py) | Reproduction check, selection tables, lens curves, bootstrap gate, figures |
| [round1_sham_manifest.py](round1_sham_manifest.py), [round1_sham_run.py](round1_sham_run.py), [round1_sham_report.py](round1_sham_report.py) | Post-hoc leak-free controls: donor definition with leak audit, GPU patching, and the report. [Addendum](round1_sham_protocol.md) |
| [evidence_stats.py](evidence_stats.py) | Extra paired conflict-map statistics for the evidence summary |
| [tests/test_mech.py](tests/test_mech.py) | Lens equals model logits; identity and last-state patches behave as expected (Pythia-160M) |

Run the commands from the repository root. The Phase 19 environment provides PyTorch and Transformers 4.57.1.

```powershell
$py = ".\outputs\phase19\.venv\Scripts\python.exe"
$r = "outputs/phase19/rule-extensions-v1"
& $py -m phase20.round1_manifest --switching "$r/switching-manifest.json" --controls "$r/switch-controls-manifest.json" `
  --v2 outputs/phase19/two-clause-rules-v2/evaluation-manifest.json --confirmation "$r/confirmation-evaluation.json" `
  --tokenizer <pythia tokenizer.json> --output outputs/phase20/round1/manifest.json
& $py -m pytest -q phase20/tests
```

On a GPU host, copy `mech.py`, `round1_run.py`, `protocol.md` and the manifest into one folder. Then run the following command.

```bash
python round1_run.py --manifest manifest.json --protocol protocol.md --output-dir out --cache-dir hf
```

The runner refuses to start if `protocol.md` differs from the hash in the manifest. It also refuses if the weights differ from the Phase 19 hash. Generate the report locally after copying `out/` back.

```powershell
$p19 = "$r/switch-followup-results/pythia-6.9b-step143000"
& $py -m phase20.round1_report --run-dir outputs/phase20/round1/out --manifest outputs/phase20/round1/manifest.json `
  --phase19 "$p19/rule-switch-controls.json" "$p19/rule-switching.json" outputs/phase19/two-clause-rules-v2/results/pythia-6.9b-step143000/rule-binding.json `
  --report-dir phase20/results
```

Phase 20 is a proposed protocol. Its novelty has not been checked against the literature.
