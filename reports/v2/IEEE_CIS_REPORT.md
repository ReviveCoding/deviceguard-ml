# IEEE-CIS External Validation Report

Status: `BLOCKED_USER_ACTION`.

No Kaggle credential file was present, so competition access and rule acceptance
could not be verified. No IEEE-CIS files, labels, metrics, split manifest, or
external freeze manifest were created. Open-Core v2 remains separately complete.

Resume after authentication and competition rule acceptance:

```bash
mkdir -p /home/bjw-0/.local/share/deviceguard-ml-runtime/data/raw/ieee-cis
uv pip install --python /home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python kaggle
/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/kaggle competitions download -c ieee-fraud-detection -p /home/bjw-0/.local/share/deviceguard-ml-runtime/data/raw/ieee-cis
/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python -m zipfile -e /home/bjw-0/.local/share/deviceguard-ml-runtime/data/raw/ieee-cis/ieee-fraud-detection.zip /home/bjw-0/.local/share/deviceguard-ml-runtime/data/raw/ieee-cis
cd /mnt/c/Users/bjw-0/Downloads/deviceguard-ml
/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python -m deviceguard.v2_external --freeze-and-run
```
