# Public evidence projection

Infrastructure identities and connection paths in this publication use neutral
placeholders. Substitute private connection settings locally before following
the runbook; the examples are templates.

`results/bootstrap_v1/preflight.json` is a redacted public projection of the
private preflight, not an exact-byte restore of the original archive.
`results/bootstrap_v1/snapshot_manifest.json` describes the public projection
and retains a digest of the private manifest for provenance. It cannot verify
or reproduce the private archive. Archive and deployment hashes in historical
run status refer to the original private artifacts, not this publication.
The original unmodified evidence, manifest and private backup remain locally
outside this commit in the read-only source checkout and its ignored outputs.
The CPU smoke evidence is unchanged.

No model inference, training, GPU execution or paid API call is part of this
publication. Scientific eligibility and execution gates remain as recorded.
