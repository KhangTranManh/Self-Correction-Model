# MSC A4 discovery — Vast runtime lock

Run the frozen A4 discovery experiment against the same model, tokenizer, prompts, scalar parity check, and analysis in the main A4 protocol. Freeze the actual GPU and PyTorch version in the Vast manifest before scoring. The A4 report requires every group to come from the same locked manifest and runtime. If the incomplete Colab run used a different runtime, score every group under the Vast lock and preserve the Colab records. [A4 protocol](protocol.md)
