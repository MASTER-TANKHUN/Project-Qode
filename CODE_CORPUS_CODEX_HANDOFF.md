# Corrected corpus handoff

The authoritative plan is `CODE_CORPUS_ACQUISITION_FINAL_CORRECTED.md` (SHA-256
`5468d3ca5072a4d42d9f982ef24e4e45bd381cea4fb0fee44beb72201eebc289`). The
machine-readable companion is `configs/code_corpus_acquisition.yaml`.

The physical target is exactly 2,700,000,000 unique admitted bytes. S21, S22,
and S23 are logical labels over admitted files and contribute zero physical
bytes. Stack v2 and Software Heritage are optional A/B candidates, never a
prerequisite. No source revision is resolved in this planning artifact; the
source lock must be created during metadata verification and the workflow stays
fail-closed until then.

Run `python scripts/validate_code_corpus_plan.py --stage dry-run` for the
zero-network structural check. Metadata verification, tiny smoke, and the 1 GB
pilot remain blocking stages before any full acquisition.
