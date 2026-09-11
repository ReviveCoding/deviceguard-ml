# Reproducibility handoff

The analysis reads the sealed WSL runtime at
`/home/bjw-0/.local/share/deviceguard-ml-runtime` and writes only V7 operations
namespaces. It does not write scores, models, labels, source data, or prior evidence.

```bash
export DEVICEGUARD_REPO=/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v7-ops
export DEVICEGUARD_RUNTIME_ROOT=/home/bjw-0/.local/share/deviceguard-ml-runtime
export PYTHONPATH="$DEVICEGUARD_REPO/src"
python scripts/v7_ops_run.py
python scripts/v7_ops_report.py
python scripts/v7_ops_verify.py
```

The verifier checks the freeze, tag commits, sealed runtime hashes, every parent Git
blob, the generated evidence manifest, dashboard smoke, namespace scope, and explicit
no-retrain/no-recalibration/no-regeneration flags.
