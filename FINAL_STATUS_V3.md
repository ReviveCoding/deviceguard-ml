# Final Status v3

Overall state: `V3_EXTERNAL_CLOSURE_PARTIAL_BLOCKED`

- Protocol: `deviceguard-v3-external-validation-20260907`
- Branch: `v3-external-validation`
- V1: `v1-open-core-locked` at `ec05451`, decision `BLOCK_DEPLOYMENT`
- V2: `v2-advanced-external` at `dab2cfd`, decision `RETAIN_XGBOOST`
- V3 external decision: `BLOCK_EXTERNAL`
- Best current portfolio model: XGBoost under V2 simulated evidence
- IEEE-CIS: `BLOCKED_USER_ACTION`
- TabPFN-3: `BLOCKED_USER_ACTION`
- Core ML structural export: `PASS`
- Core ML runtime: `BLOCKED_EXTERNAL`
- Apple device: `BLOCKED_EXTERNAL`
- Git identity: `PASS` — existing user identity `Jinwoo Bae <bjw-0907@hanmail.net>`
- GitHub push: `BLOCKED_USER_ACTION`
- V2 tag: `v2-advanced-locked` at `dab2cfd`
- Intended final tag: `v3-external-closure-partial`
- Software qualification: `PASS_WITH_EXPLICIT_EXTERNAL_BLOCKERS`

## Preservation

The v1 ref, v2 branch ref, five protected v1 artifacts, the valid v2 freeze,
the paired-distillation freeze, and the preserved invalid-attempt freeze all
match their expected hashes. Neither locked generation was modified.

The annotated `v2-advanced-locked` tag was created at `dab2cfd` using the
existing Windows Git identity. The immutable v1/v2 commits were not rewritten.

## External authorization

Kaggle API `1.7.4.5` is installed, but credentials/rule acceptance cannot be
verified and the IEEE-CIS training files are absent. The official TabPFN package
and authorized weight token are absent. This Linux host has no Xcode endpoint.
No external, foundation-model, or Apple runtime outcome was fabricated.

## Claim boundary

The v2 XGBoost result and distillation finding remain SIMULATED. The invalid
v2 isotonic attempt supports no claim. IEEE-CIS, TabPFN-3, Apple production,
Core ML runtime, Neural Engine placement, physical-device latency, and production
impact remain unsupported.

Canonical audits are `artifacts/v3/PRESERVATION_AUDIT.json`,
`artifacts/v3/AUTHORIZATION_PREFLIGHT.json`, and
`evidence/v3/CLAIM_LEDGER_V3.json`.

Exact Git identity, tag, remote, and non-force publication commands are in
`reports/v3/GIT_PUBLICATION_HANDOFF.md`.
