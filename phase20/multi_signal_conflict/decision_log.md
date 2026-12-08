# Multi-Signal Conflict decision log

## December 9, 2026 — R0 and discovery lock

The source spec SHA-256 is `ed2529a716d6c793e2cea0886631b07365a4ff17f4bb5f924a2c95a5879986cc`. MSC uses its own protocol and outputs. The first GPU run reuses the 40 existing familiar discovery originals from Phase 19 and retains all prior strengths. G-M1 is reserved for independent confirmation. The analytical power calculation uses assumed original-level variance and was recorded before scoring. [Protocol](protocol.md)

The CPU R0 audit used the archived, manifest-verified I2 train/tune activations and scores. Tune conflict had mixed positive and negative final margins. The single-rule positive control cleared 80% and the lexical, position, and random-label baselines. The held-out split, oracle activation control, clause-level relational features, and D1 generation remain pending. [R0 report](results/r0/report.md)

| A4 artifact | SHA-256 |
| --- | --- |
| `manifest.json` | `7d1b52622ed9d6d1c9044b516c5a6aa35f3a309e1752765a9165761159a78334` |
| `audit.json` | `e43ec64b0921b30c852b533c159a3e089e9dffd95fd807b5cec1ff695e4a0ffe` |
| `phase20-msc-a4-v1.zip` | `3d4cd5de9d2aac55b4675e4085f84e6df051d6e22483c2d3eb4cebb30882a99f` |

The local check reopened the bundle, verified the exact 3,920-row report, and recovered an injected −1.0-logit interaction. These fixture values are separate from empirical Pythia scores.

A prompt and candidate-hash join recovered archived C0 logits for all 80 no-rule prompts. The archived familiar-answer rate was 77.5%. All prior bands remain in the locked MSC dataset. [Historical prior audit](results/r0/historical-prior-screen.json)

## December 9, 2026 — Colab runtime

L4 allocation returned HTTP 503 on both the installed CLI and the isolated CLI 0.8.1. Colab allocated a T4. The alternate manifest SHA-256 is `11824acaf624cab54cede7f2cf078278e12c8f5b4a7ae3cd8f565e26d11e99ca`. It matches all 3,920 original prompts and the audit. The T4 bundle SHA-256 is `04331b5884db104ee67ae3daa2c4c3532e5f0ee4119024184acd006c621feb86`. The live usage query reported 1.32 Colab compute units per hour for the sole active assignment. [T4 runtime lock](protocol_t4.md)

The user requested shutdown before the pilot completed. Colab confirmed that the T4 session was terminated and no sessions remained active. Seven of eight score groups, covering 3,430 prompts, were verified locally in `outputs/phase20/multi-signal-conflict/a4-discovery-t4-v1/live`. The eighth group and the full A4 report remain pending.
