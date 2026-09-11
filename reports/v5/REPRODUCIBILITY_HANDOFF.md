# DeviceGuard-ML V5 Reproducibility and Handoff

## Authority

- Branch: `v5-edge-controlled-external`
- Protocol: `deviceguard-v5-edge-controlled-external-20260907-r2`
- Recovery audit: `artifacts/v5/POWER_LOSS_RECOVERY_AUDIT.json`
- Freeze A: `FREEZE_MANIFEST_V5_EDGE_PROTOCOL.json`
- Freeze B SHA-256: `fe42fb94fad93c93fe8c24e41ce829d30a7ec605469f9b358c833e3ccf697a94`

Never replace r2 with attempt1. `artifacts/v5/attempt1_alignment_defect` is invalid
historical evidence, and `artifacts/v5/recovery_stale_root_power_loss_20260907` is
historical-only quarantine evidence.

## Runtime layout

Repository evidence lives under the Git workspace. Large data, models, policies, raw
scores, and prediction arrays live under
`/home/bjw-0/.local/share/deviceguard-ml-runtime`. Their absolute paths and SHA-256
bindings are recorded in the freezes and final evidence manifest.

The main environment is
`/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml`; the isolated
TabPFN environment is `.../envs/tabpfn-v4`. Set `PYTHONPATH=src`,
`DEVICEGUARD_RUNTIME_ROOT=/home/bjw-0/.local/share/deviceguard-ml-runtime`, and
`CUDA_VISIBLE_DEVICES=0` when verifying in WSL.

## Verification

Run the final verifier without regenerating scientific results:

```bash
/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python \
  scripts/v5_verify.py --verify
```

The verifier checks protocol and freeze ordering, attempt1 byte inequality, policy and
model hashes/deserialization, locked-prediction bindings, 24-block/1,000-replicate
statistics, terminal slices, environment evidence, and every final-manifest file.

Do not rerun locked inference or outcome generation. The existing raw and calibrated
prediction artifacts are the one-shot r2 evidence. Any future analysis must be labeled
post hoc and must not mutate Freeze B or the canonical result.

## External blockers and boundaries

Apple runtime remains `BLOCKED_EXTERNAL`. TabPFN-3 is an authorized non-commercial
foundation-model benchmark; its weight-license boundary prevents a commercial
deployment claim. No push is authorized by this handoff.
