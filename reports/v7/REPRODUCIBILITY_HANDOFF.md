# Reproducibility handoff

Start from `v6-wallet-edge-private-diagnostics-reproducibility-repaired`. Run V7 verification
with `PYTHONDONTWRITEBYTECODE=1` and `DEVICEGUARD_RUNTIME_ROOT` set to the shared runtime.
The evidence manifest separates repository files from externally stored data, models, and
runs. Re-run neither historical predictions nor models. The Flower app is under
`federated_v7/deviceguard_fl`; the external dataset is fixed as OpenML 42175 v1; the dashboard
is read-only. Apple runtime checks must be performed on macOS using the handoff checklist.
