# Data Acquisition

The official Fraud Detection Handbook repository was cloned into the WSL-native
runtime at
`/home/bjw-0/.local/share/deviceguard-ml-runtime/downloads/fraud-detection-handbook`
and pinned to commit `81cf7d1714bb7b2f5b496407d9055d91dc68dc25`.
The project regenerates simulated streams from source concepts rather than
depending on historical pickle compatibility.

Reproduce acquisition with:

```bash
git clone https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook.git \
  /home/bjw-0/.local/share/deviceguard-ml-runtime/downloads/fraud-detection-handbook
git -C /home/bjw-0/.local/share/deviceguard-ml-runtime/downloads/fraud-detection-handbook \
  checkout 81cf7d1714bb7b2f5b496407d9055d91dc68dc25
```

Kaggle credentials were absent. IEEE-CIS and Sparkov are
`BLOCKED_USER_ACTION`; nothing attempted to bypass authentication or dataset
terms. Resume after authenticating and accepting applicable rules with:

```bash
cd /mnt/c/Users/bjw-0/Downloads/deviceguard-ml
uv pip install \
  --python /home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python \
  kaggle
/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/kaggle \
  competitions download -c ieee-fraud-detection \
  -p /home/bjw-0/.local/share/deviceguard-ml-runtime/data/raw/ieee-cis
```

The Kaggle CLI is intentionally not installed in the Open-Core environment;
install it into that environment only when credentials and rule acceptance are
available, then freeze a separate external-validation protocol before reading
outcomes.
