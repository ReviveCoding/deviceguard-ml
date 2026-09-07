# TabPFN-3 Report

Status: `BLOCKED_USER_ACTION`.

The official `tabpfn` package is not installed and no explicit Prior Labs
TabPFN-3 weight-license token or authorized cache was available. No checkpoint
was accessed, downloaded, or benchmarked. Consequently there is no TabPFN-3
quality, resource, commercial-deployability, or external-validation claim.

After manually accepting the official weight license, place the token only in
the process environment and run the license gate:

```bash
cd /mnt/c/Users/bjw-0/Downloads/deviceguard-ml
uv pip install --python /home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python tabpfn
TABPFN_TOKEN=<TOKEN> PYTHONPATH=src /home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python -m deviceguard.v2_tabpfn --freeze-and-run
```

That gate intentionally stops for review after authorization is detected. The
installed package documentation, package version, checkpoint, code and weight
licenses, supported row-feature envelope, and a frozen time-respecting sample
or feature protocol must be recorded before outcome inference. Do not set
`ignore_pretraining_limits` to force an unsupported run.

Canonical blocker: `artifacts/v3/AUTHORIZATION_PREFLIGHT.json`.
