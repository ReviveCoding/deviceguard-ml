# Continuous integration

Hosted CI is explicitly `HOSTED_HERMETIC`; it does not pretend the external WSL
scientific runtime exists. Test membership and exclusions are frozen in
`configs/ci/HOSTED_TEST_MANIFEST.json`.

- **DeviceGuard / Ubuntu Core** checks formatting, lint, strict typing, deterministic
  source/contracts, dashboards, packaging, and a fresh wheel import.
- **DeviceGuard / Windows Portability** checks repository-contained JSON/Parquet and
  V7 operational contracts on Windows. Scientific manifests bind Git blobs; a CRLF
  worktree must not be treated as authoritative evidence bytes.
- **DeviceGuard / macOS CoreML Runtime** executes the tracked V7 model on 32 frozen
  synthetic rows through `MLModel.predict()` and compares positive-class probabilities.
- **DeviceGuard / Full Evidence** is private, manual, and uses a one-job ephemeral WSL
  runner to execute the sealed historical and current evidence gates read-only.

The macOS check supports only: “Core ML runtime validated on GitHub-hosted macOS Apple
Silicon.” Physical iPhone runtime, Neural Engine placement/benchmarking, device latency,
memory, thermal/power, and Apple Pay production claims remain unvalidated.
