# A1 publication verification

Publication starts from origin/main f14838762cfa35f2accbb72ff1db3d3314b448a8
in a separate worktree. D:/AGI was read only; its original evidence and private
outputs archives remain local. Only Phase 17, the Phase 16 final report,
related README/status updates and scoped Git attributes are included.

Infrastructure identities and SSH connection paths are neutral placeholders.
The bootstrap preflight and its manifest are a redacted public projection.
The public manifest hashes the public files; it does not claim to reproduce
the private snapshot archive or its original byte hashes. Historical archive
hashes in run status refer to the private originals. See PUBLICATION.md.

CPU validation (Python 3.13.1, Windows):
`python -B -m unittest discover -s phase17/tests -v` ran 20 tests: 17 passed,
3 errors, no skips. The errors are test_prepared_artifacts_reproduce_and_have_disjoint_cases,
test_evidence_reproduces_and_keeps_history_gate and
test_order_and_previous_generation_exclusion. All stop because
phase16/data/a0_discovery_v1/candidate_bank.json is absent from origin/main
(the data directory is ignored). No test was changed or disabled.
Reproduction of those data-dependent tests remains unresolved.
No GPU, model, training, remote connection or paid API call was performed.

Caches, outputs, archives, backups, environments, credentials, large files
and unrelated changes are excluded. A3 and A7 were not started.

Publication checks: 52 expected staged paths, none over 5 MB; full staged
diff and staged file contents scanned for connection details and credential
patterns without printing values. No new sensitive matches; one IPv4-like
README match is unchanged from base. Both published evidence manifests
match their file bytes. Whitespace check passes with cr-at-eol enabled
for preserved evidence bytes.
