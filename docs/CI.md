# Continuous integration

Four workflows run on pushes and pull requests to `main`. Each can run using only the repository and its declared software dependencies.

| Workflow | What it checks |
|---|---|
| [Ubuntu Core](../.github/workflows/core-ci.yml) | Formatting, lint, strict typing, data and model contracts, dashboards, packaging and a clean wheel import. |
| [Windows Portability](../.github/workflows/ci.yml) | Repository-contained JSON and Parquet evidence and operational contracts. Evidence checks use Git blob bytes so Windows line endings do not change the result. |
| [macOS Core ML Runtime](../.github/workflows/coreml-runtime.yml) | The tracked model predicts positive-class probabilities for 32 frozen synthetic rows on hosted Apple Silicon. Physical iPhone performance and Neural Engine placement remain unmeasured. |
| [Fraud review policy](../.github/workflows/review-policy.yml) | The regression suite runs from both a Git checkout and a separately extracted source archive. It also checks the E7 parity, E8, E9 and E10 dry-run entry points. |

The [hosted test manifest](../configs/ci/HOSTED_TEST_MANIFEST.json) lists the Ubuntu Core and Windows test selections and their exclusions. The [review-policy guide](../research/review_policy/README.md#run-the-software-checks) gives the local command for the independent policy suite.

## Replaying the sealed research evidence

[Full Evidence](../.github/workflows/full-evidence.yml) is dispatched manually on the private WSL runner. It requires the sealed historical files, the qualified scientific environment and hardware. Its result is reported separately from the four hosted checks. [Runner setup and prerequisites](SELF_HOSTED_RUNNER.md)
