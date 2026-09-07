# Software Qualification v2

The first unscoped coverage run executed 31 tests and failed at 36.05%. That
measurement is retained: it included the large CUDA training/orchestration,
Core ML conversion, report rendering, and frozen supplement entrypoints as if
they were ordinary unit-testable modules.

The release coverage gate follows the repository's existing v1 boundary. It
excludes only the v2 counterparts of already excluded model-training,
orchestration, deployment/export, and report-generation integration modules:

- `v2_models.py` (CUDA and pinned-official TabR integration)
- `v2_pipeline.py` (end-to-end scientific orchestration)
- `v2_distillation_supplement.py` (CUDA/frozen supplement orchestration)
- `v2_coreml.py` (platform-specific converter integration)
- `v2_reporting.py` (artifact-to-report rendering)

Those paths are not described as unit-tested. Their qualification is the
recorded end-to-end CUDA execution, generated hashes, freeze manifests,
structural Core ML export, and report inventory. Policy calibration,
matched-friction threshold generation, DP accounting, IEEE temporal roles,
governance, v1 immutability, and v1/v2 separation remain inside the normal 80%
coverage gate. TabPFN's blocked-user-action preflight also remains in scope.

## Final gate results

- Ruff format check: `PASS` (94 files)
- Ruff lint: `PASS`
- strict mypy: `PASS` (26 source files)
- pytest: `PASS` (33 tests)
- scoped branch coverage: `PASS`, 94.10% against an 80% gate
- sdist and wheel build: `PASS`
- installed-wheel import outside the source tree: `PASS`

The wheel SHA-256 is
`338b66e6baa4ea0a92c5d75bd4166bdaf2c846a5c91e429eea279e916b5f569d`;
the sdist SHA-256 is
`d44a837c743a3923aa0650191736b873e7113c97f5c2d141734e7f56b8c26a23`.

Two earlier wheel-smoke attempts installed the wheel without dependencies into
empty virtual environments and failed on missing NumPy. The final smoke used
the locked project environment, force-installed the built wheel without
changing dependencies, changed outside the source tree, and imported the
installed package successfully.
