# Software Qualification v3

Status: `PASS_WITH_EXPLICIT_EXTERNAL_BLOCKERS`.

- Ruff formatting: 105 files passed.
- Ruff lint: passed.
- Strict package-mode mypy: 27 source files passed.
- Pytest: 37 tests passed.
- Meaningful scoped branch coverage: 89.84%, above the unchanged 80% floor.
- Source and wheel builds: passed.
- Installed-wheel import from `/tmp`, outside the source tree: passed.
- JSON parse validation: 55 files passed at validation time.
- Compact Parquet validation: not applicable because Git contains no Parquet
  file; runtime data remain outside the repository.
- V1/V2 ref, protected-file, and freeze-hash validation: passed.
- CUDA requalification: one RTX 4090 Laptop GPU, PyTorch CUDA and BF16 passed.

The existing coverage omissions remain limited to orchestration, reporting,
heavy GPU/model integration, Core ML conversion, and distributed systems
boundaries. V3 authorization logic is included in coverage. IEEE-CIS, TabPFN-3,
and Apple runtime integration are untested because their required external
authorization/hardware was unavailable, not because exclusions were broadened.

Canonical machine-readable result:
`artifacts/v3/SOFTWARE_QUALIFICATION_V3.json`.
