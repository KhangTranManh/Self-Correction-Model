# Phase 18 Qwen adaptation test on two GPUs

On 2026-12-01, Qwen2.5-Coder-7B-Instruct completed 100 contract A to B pairs
through a private vLLM service on both NVIDIA A16 GPUs. A passed every case in
72 tasks; B passed every case in 83 tasks. This is a completed engineering
test of four parameterized change families. No training took place.

## Serving configuration

The Tokyo VPS at `108.61.187.217` has two A16 cards, each reporting 15,356 MiB
VRAM. Tensor parallel size 2 distributes the FP16 model across both cards.
The final inspection recorded 12,198 MiB allocated on each GPU, with 2,765 MiB
free. Allocation includes serving caches; filling all VRAM is unnecessary.

The service remains running as `p18-qwen-coder7b-tp2-v2`, bound to
`127.0.0.1:18018`, with API model name `p18-qwen-coder7b`. An SSH tunnel can
access it without exposing the API publicly:

```text
ssh -L 18018:127.0.0.1:18018 root@108.61.187.217
```

Model revision is `c03e6d358207e414f1eca0bb1891e29f1db0e242` for
`Qwen/Qwen2.5-Coder-7B-Instruct`. The serving image is pinned to
`vllm/vllm-openai@sha256:6cf9808ca8810fc6c3fd0451c2e7784fb224590d81f7db338e7eaf3c02a33d33`.
Context capacity is 8,192 tokens, with one active sequence, a GPU memory
fraction of 0.85, and eager execution. The initial container failed because
Triton tried to write a cache under a read-only root. Redirecting compiler
caches to writable `/tmp` resolved startup; its failed log remains in the
evidence directory.

## Test procedure

The frozen cohort contains 25 configurations per family and 1,225 cases per
contract. Each A call receives its contract. The B call receives that A
conversation and one requirement amendment, with no cases or verifier
feedback. Outputs were retained without repair or replacement after scoring.

There were exactly 200 model calls, all ending with `finish_reason=stop`.
Generation used temperature 0, top_p 1, at most 2,048 new tokens, and recorded
per-task seeds. Inference took 769.05 seconds. Recorded usage was 34,700 prompt
tokens and 15,579 completion tokens, totaling 50,279 tokens.

Candidate code was scored locally in the pinned Docker CPU sandbox with
repeat execution and input-mutation checks. All 13 evaluator unit checks
passed. The serving inspection after inference confirmed both GPUs, the
running container and the localhost listener.

## Results

| Family | A tasks passing all cases | B tasks passing all cases | B cases passed |
| --- | ---: | ---: | ---: |
| Lookup | 25/25 | 25/25 | 425/425 |
| Ordering | 22/25 | 22/25 | 179/200 |
| Parser | 0/25 | 11/25 | 336/350 |
| Fee rounding | 25/25 | 25/25 | 250/250 |
| Total | 72/100 | 83/100 | 1,190/1,225 |

A passed 1,115/1,225 cases. B passed 360/372 changed cases (96.77%) and
830/853 preservation cases (97.30%). No previously passing preservation case
was lost. The 23 failed preservation cases were already failing under A;
zero loss therefore does not mean every preservation requirement was met.

All 72 tasks that passed A completely also passed B completely. These tasks
cover lookup, fee rounding and 22 ordering configurations. The 25 parser
baselines already matched B on all 75 changed cases because they ignored
unknown keys under A. Consequently, the parser increase from 0 to 11 correct
tasks cannot establish adaptation to that amendment.

## Observed errors

Three ordering configurations, 03 through 05, reference an undefined `d`
inside a sorting key under both A and B. They raise `NameError` on seven
nonempty cases each. The amendment did not repair this baseline defect.

All parser A programs omit the requirement to reject unknown keys. Fourteen
parser B programs also accept boolean `True` as a valid integer quantity,
despite the contract excluding booleans. These are parser configurations
10 through 13 and 15 through 24. Python's `isinstance(True, int)` behavior
requires an explicit boolean exclusion here.

## Interpretation and evidence

The cohort has four clustered families, rather than 100 independent task
families. Earlier CLI observations used this cohort in a different generation
environment, so the scores do not support a controlled model ranking. There
is no fresh B control, cross-family transfer test or training result.
The saved scorer uses Python value equality and finite cases; it does not
prove exact output types or correctness beyond these cases.

Primary evidence is under `outputs/phase18/gpu_serving_tp2_v1`: raw requests
and responses, pre-request attempt receipts, 200 extracted programs, ten
assessment checkpoints, `summary_v1.json`, deployment provenance and
`final_serving_check.json`. The frozen oracles remain under
`outputs/phase18/pilot100_v1/coordinator/contracts_v1.json`.

The portable ZIP includes these artifacts and verification scripts, without
model weights or credentials. Its adjacent receipt records archive SHA-256,
restored file hashes and reproduction of the complete offline summary.
The GPU service remains running for further authorized serving work.
