# IEEE-CIS External Report

Status: `BLOCKED_USER_ACTION`.

Kaggle API `1.7.4.5` is installed in the WSL-native runtime environment, but no
Kaggle credential file or API token is present. Competition access and rule
acceptance therefore cannot be verified. `train_transaction.csv` and
`train_identity.csv` are absent. No data were downloaded, no labels were read,
no `FREEZE_MANIFEST_V3_IEEE_CIS.json` was created, and no external metric is
claimed.

After manually accepting the IEEE-CIS competition rules and configuring the
official Kaggle client without committing credentials, resume with:

```bash
mkdir -p /home/bjw-0/.local/share/deviceguard-ml-runtime/data/raw/ieee-cis
uv pip install --python /home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python kaggle
/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/kaggle competitions files -c ieee-fraud-detection
/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/kaggle competitions download -c ieee-fraud-detection -p /home/bjw-0/.local/share/deviceguard-ml-runtime/data/raw/ieee-cis
/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python -m zipfile -e /home/bjw-0/.local/share/deviceguard-ml-runtime/data/raw/ieee-cis/ieee-fraud-detection.zip /home/bjw-0/.local/share/deviceguard-ml-runtime/data/raw/ieee-cis
cd /mnt/c/Users/bjw-0/Downloads/deviceguard-ml
PYTHONPATH=src /home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python -m deviceguard.v3_external --freeze
```

The command performs memory-aware data QA, chronological role assignment, v3
feature contracts, and the pre-readout freeze gate. It deliberately stops before
locked evaluation. Review and extend the freeze with trained
model/calibrator/threshold bundle hashes before reading `LOCKED_FUTURE` outcomes.

Canonical blocker: `artifacts/v3/AUTHORIZATION_PREFLIGHT.json`.
