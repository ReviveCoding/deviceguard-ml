# Full Evidence Run

Status: **PASS**

The private, manually dispatched WSL self-hosted gate completed successfully for
commit `99d8f2ebe34b9e8b76587c370aba4dbd13745ebe` in
[GitHub Actions run 34660479626](https://github.com/ReviveCoding/deviceguard-ml/actions/runs/34660479626)
(job `103461755824`).

- Runner: official `actions/runner` v2.337.0, ephemeral, normal `bjw-0` user
- Labels: `self-hosted`, `Linux`, `X64`, `deviceguard`, `rtx4090`, `wsl`, `evidence`
- Full repaired-parent pytest: 115 passed
- Current CI contract pytest: 10 passed
- Ruff format/check and strict mypy: PASS
- V5 canonical/posthoc: PASS
- V6 canonical/posthoc/reproducibility repair: PASS
- V7 canonical/posthoc/operational preservation: PASS
- External runtime records checked: 48
- Sealed runtime bytes unchanged: true
- GitHub runner inventory after completion: zero; automatic deregistration PASS

The workflow was read-only with respect to sealed scientific evidence. It did
not train, tune, calibrate, predict, or regenerate canonical artifacts.
