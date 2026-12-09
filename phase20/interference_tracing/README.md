# Phase 20 — Interference tracing

This follow-up uses *Phase 20 Mechanistic Interference Tracing*, v1.2, December 8, 2026. It asks what information causes interference, how it travels through the model, and whether a targeted intervention changes the answer in the direction predicted by its content. The first experiment starts with contextual conflict on neutral situations using frozen Pythia 6.9B at 143k. [Phase 20 evidence](../results/evidence-summary.md) · [v1.2 work plan](v1_2_plan.md)

Phase 20 closed after the later Multi-Signal Conflict follow-up completed held-out I2 and generation testing. The original I1 G0 decision still applies to this protocol. The later I9 validation found that none of the five tested concept directions passed its held-out criterion. [Phase 20 closeout](../results/evidence-summary.md) · [Held-out I2 and I9 results](../multi_signal_conflict/results/vast-v1/report.md#representation-output-and-scope)

## v1.2 interim results

| Run | Data scored | Result |
| --- | ---: | --- |
| I1 discovery | 5,120 prompts from 40 originals | Fresh reached 88.1% and oracle reached 98.1%. The matched conflict cost, F − A, was 11.88 points (95% CI 9.22 to 14.53), below the 15-point G0 threshold. |
| I1 neutral-text follow-up | 640 F2 prompts from the same 40 originals | Museum text reached 95.31%, compared with 97.34% for the original archive text. F2 − A was 9.84 points (corrected CI 6.56 to 13.28). G0 remains below threshold. |
| I2 train/tune | 4,096 prompts from 32 originals | On tune, final-state accuracy was 53.12% under conflict, 100% with matched neutral text, and 89.84% under agreement. |

**I1.** At the same token length, changing the neutral text from archive to museum lowered accuracy by 2.03 points (corrected CI −3.44 to −0.62). Both versions scored above the fresh prompt. The fresh comparison changes both the length and content of the earlier text. The original D − A contrast was 10.78 points (corrected CI 7.34 to 14.38). F2 reused the discovery originals, and G1 confirmation still requires an independent set. [I1 follow-up protocol](i1_filler_protocol.md)

**I2.** On tune conflict prompts, accuracy was 58.59% with the current rule first and 47.66% with it last. Only 4 of 128 paired cases matched a last-rule strategy in both orders. Linear probes reached at most 53.13% balanced accuracy on tune conflict. The run saved logits and candidate probabilities at all 33 residual states, plus average activation vectors at states 0, 8, 16, 24, and 32. This run used train and tune prompts. The later Multi-Signal Conflict follow-up scored held-out probes and generation under its own lock. [I2 protocol](i2_protocol.md)

**Run record.** I3, I4, and I8 remained behind the original gates. At this point I9 was at the observation-design stage. The Colab L4 session was released after the results were downloaded and verified. [Decision log](decision_log.md#december-8-2026--v12-discovery-follow-up)

[Combined report](results/v1.2-followup/summary.md) · [Original I1 archive](results/i1-pilot-v1/results.tar.gz) · [F2 paired scores](results/v1.2-followup/i1/filler-behavior.csv) · [I2 measurements](results/v1.2-followup/i2-discovery.json) · [I2 chart](results/v1.2-followup/i2-discovery.png) · [Published checksums](results/v1.2-followup/SHA256SUMS)

The Git snapshot includes scoring records and aggregated I2 measurements. The full I2 activation arrays are stored under the local `outputs/` tree. Their original checksums are in the I2 measurements JSON.

## I1 pilot

The [I1 pilot lock](i1_protocol.md) uses 40 authored discovery originals and 640 matched variants. Each variant has eight arms, for 5,120 prompts total. Within a variant, fix the current rule, observation, correct answer, and answer format. Change the earlier span or supply the oracle cue.

| Arm | Earlier context |
| --- | --- |
| A | Two-clause rule with the reversed mapping. |
| B | The two candidate words without an if–then relation. |
| C | The earlier mapping expressed without either candidate word. |
| D | The two candidate words in text unrelated to the observation. |
| E | Two-clause rule with the same mapping as the current rule. |
| F | Unrelated neutral text, matched in length, with neither candidate word. |
| G | The current rule alone. |
| O | The current rule and observation with an oracle cue naming the applicable clause. |

The prompt audit includes one full set of examples per answer pair and the original-level padding record. All A–F prompts in a variant are the same length. A, B, D, and E match both earlier answer-token positions. C paraphrases the two clauses without using either candidate token. The pilot treats C as a test of the intended mapping under alternative wording and keeps the actual phrases in the audit.

G0 requires at least 80% fresh and oracle accuracy and a matched conflict cost of at least 15 percentage points with its lower 95% limit above zero. The primary identity contrast is D − A. The remaining identity contrasts and interval correction are fixed in the pilot lock. Confirmation uses fresh originals independent of Phase 19's opened reserve. I2 uses a separate probe set with independent old and current mappings, including agreeing cases. [Conflict map protocol](../conflict_map/protocol.md)

## I2 probe dataset

`i2_design.py` generates 4,096 rule prompts and 4,096 length-matched neutral prompts using 64 new originals. It verifies tokenizer boundaries and preserves matched source and query positions. The output under `outputs/phase20/interference-tracing/i2-probe-v1` is the input for the representation work. [I2 protocol](i2_protocol.md)

## Colab CLI preflight

`colab_smoke.py` runs a small FP16 identity product on CUDA and writes `/content/phase20-colab-smoke.json` with the device and runtime versions. Use a short-lived named runtime to check provisioning, execution, artifact download, and cleanup before using Colab for the pilot. The smoke result is an environment check.

On December 8, 2026, Colab CLI 0.7.5 provisioned an NVIDIA L4, ran the CUDA check with PyTorch `2.14.1+cu130`, downloaded the JSON to `outputs/phase20/interference-tracing/colab-smoke.json`, and released the session. The runtime reported 22.0 GiB of visible GPU memory.

## Run the I1 bundle on Colab

Work from the repository root. The prepared bundle is `outputs/phase20/interference-tracing/i1-pilot-v1/phase20-i1-pilot-v1.zip`. It contains the frozen manifest, audit, lock, and code. The runner records both logits and the chosen answer for every prompt, saves each verified answer-pair group, and keeps the full log and attempt history. After scoring, it writes `behavior.csv` and a report with every arm, contrast, and gate decision. It packages the saved evidence on success or failure. Keep the archive and its `out/SHA256SUMS` file with the run record.

In `behavior.csv`, `expired_answer` is the answer implied by the conflicting rule in arm A. The same value is carried across the matched variant, including when the earlier context agrees or contains no rule.

```powershell
$session = 'phase20-i1-pilot-v1'
$out = 'outputs/phase20/interference-tracing/i1-pilot-v1'
colab new -s $session --gpu L4
colab install -s $session 'transformers==4.57.1' accelerate numpy
colab upload -s $session "$out/phase20-i1-pilot-v1.zip" /content/phase20-i1-pilot-v1.zip
colab exec -s $session -f phase20/interference_tracing/colab_i1.py --timeout 2700
colab download -s $session /content/phase20-i1-pilot-v1-results.tar.gz "$out/results.tar.gz"
colab stop -s $session
```

To make a fresh lock in the AGI workspace, run `python -m phase20.interference_tracing.i1_design --output-dir <new-folder>` in the Phase 19 environment, then `python -m phase20.interference_tracing.i1_bundle --input-dir <new-folder>`.

[Decision log](decision_log.md)
