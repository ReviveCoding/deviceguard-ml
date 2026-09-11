# Publish Safety Audit

Status: **PASS** for the private canonical repository.

Scope: every blob reachable from `HEAD` and all repository tags, plus a current-tree
symlink check. The audit detects credential-like material without emitting matched
content, forbidden credential/cache/raw-data paths, Python bytecode, files above 90
MiB, GitHub's 100 MiB limit, unexpected archives/databases/delimited data, and tracked
symlinks.

The automated scan found no credential, private-key, forbidden-path, symlink, or size
blockers. Two immutable DuckDB blobs received manual structural review:

- `evidence/deviceguard.duckdb` at Git object
  `3fb3e286768f19ca71ac64493b6e8eebe0e930a5`
- `evidence/v2/deviceguard_v2.duckdb` at Git object
  `f5f7219ebff81526211c921d5521a099aa4d9f99`

Only schemas and row counts were inspected. They contain compact derived
metrics/predictions over the documented simulated data, including simulated identifiers;
they are not raw external or competition datasets. The exception is bound to each exact
Git blob ID so changed bytes require a new review.

The machine-readable canonical audit is
`evidence/ci/PUBLISH_SAFETY_AUDIT.json`. Publication of a separate public snapshot still
requires the second, stricter licensing and content audit specified by the release plan.
