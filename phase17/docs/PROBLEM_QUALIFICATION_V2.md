# Problem set v2 qualification, 2026-11-29

Current readiness: [readiness_v2.json](../results/readiness_v2.json).
The immutable v1 report is historical. Before: 0/30 approved, v1 referenced.
After: 0/30 approved, 30 pending, v2 referenced. Inference remains disabled.

[Per-task evidence](../results/problem_qualification_v2.json) binds all 30
registered prompts and source identities to the canonical source bank and the
400-task Phase16 exclusion lock. All 30 are disjoint from that lock by item and
registered family. This does not establish full semantic family independence.

The contract-derived oracle pairs in `pilot_oracles.py` were checked against all
240 frozen development cases, including their recorded expected values. These
are independent algorithm implementations from contracts, not dataset solutions
or published tests. Finite agreement is bounded evidence only. No new model or
dataset code was executed. Every task records development and held-out hashes.
The 480 held-out cases were read by code for integrity and disjointness only;
no held-out values were displayed and no oracle or candidate was evaluated on
them. No scientific held-out outcome was examined.

The existing history screen covers Phases 1–4 and prior exact metadata only.
Read-only discovery of the authorized local corpus and approved backup found a
required historical corpus unavailable and absent from the backup. All 30 full
history/source/family and semantic comparisons remain blocked. The exact local
mount requirement was reported privately to the coordinator; access metadata
and historical content are deliberately absent from public evidence. Accessible
corpus discovery is not a completed new comparison. No problem is approved.

Reproduce source checks with `python -B phase17/scripts/qualify_problem_set_v2.py
--source-root <authorized-source-copy>` and readiness with
`python -B phase17/scripts/build_readiness_report.py`. Source access is read-only;
the source root is neither stored nor printed by the checker. Neither command
authorizes scientific generation. The preregistered protocol is unchanged.
