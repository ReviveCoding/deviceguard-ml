# Capacity-constrained fraud review

These studies replay fraud review one transaction at a time. They ask which transactions to inspect when review capacity is fixed for the day and fraud outcomes arrive later. The incumbent C uses a 14-field gradient-boosted score and an arrival-time allocation rule. The challengers change scoring, calibration, nominations or the estimated value of a remaining slot.

## Historical results

The development and final windows each contain 59,054 IEEE-CIS transactions. Positive utility means fewer weighted errors per 1,000 arrivals, with loss equal to false positives plus five times false negatives. All intervals below use a paired 3-day block bootstrap.

| Historical comparison | Additional reviews | Net additional frauds detected | Pooled utility | 95% interval |
|---|---:|---:|---:|---|
| E7 English, 7-day delay | 105 | 4 | −0.686 | [−1.315, −0.084] |
| E7 Korean, 7-day delay | 239 | 36 | −0.195 | [−1.713, 1.330] |
| E8 slot value versus C | 31 | 9 | +0.195 | [−0.161, +0.693] |
| E9 enriched-history slot value versus C | 31 | 9 | +0.195 | [−0.161, +0.693] |
| E10 lightweight policy H versus C | 64 | 18 | +0.373 | [−0.078, +0.861] |
| E10 recovery policy R versus H | 0 | 0 | 0 | [0, 0] |

The two E7 schedules had no mature early calibration observations at a 30-day delay. Both reverted to C. E8 and E9 used the same historical population and yielded the same primary point estimate. E9 had zero development improvement and its pooled interval included zero. The decision remains C. Independent confirmation requires fresh outcome-linked arrivals.

E10 evaluated those same windows. Its primary comparison, R versus C, gave utility 0 in development and +0.745 in the final window. R performed 604 additional probability evaluations on 302 recovery proposals and approved none, so R and H made identical decisions. H reproduced the reference H0 decisions across 137,106 arrivals including warm-up and saved 894 probability evaluations. The paired median saving on one local CPU thread was 1.038 seconds across the full workload. The interval and development criterion supported retaining C.

[Aggregate results and source SHA-256 digests](evidence/review-policy-results.json) · [E6 protocol](docs/E6_PROTOCOL.md) · [E7 English protocol](docs/E7_PROTOCOL_EN.md) · [E7 Korean protocol](docs/E7_PROTOCOL_KO.md) · [E8 and E9 methods](docs/SLOT_VALUE.md) · [E10 protocol](docs/E10_PROTOCOL_KO.md)

[Detailed E7 results](evidence/E7_KO.md) · [E7 follow-up](evidence/E7_FOLLOWUP_KO.md) · [E8 results](evidence/E8_KO.md) · [E9 results](evidence/E9_KO.md)

## Run the software checks

Run the following from the repository root on Linux with Python 3.11 and a C compiler. The tests use fabricated transactions and the project's frozen model fixtures.

~~~bash
cd research/review_policy
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ci.txt
export G6_MAIN_PYTHON="$VIRTUAL_ENV/bin/python"
bash scripts/start.sh e10 dry-run
python -B -m unittest discover -s tests -v
~~~

`scripts/start.sh e7 dry-run --stage parity` describes the baseline check. A real historical run additionally needs the licensed input archives, the hash-verified baseline package and private historical ledgers listed in [the data manifest](DATA_MANIFEST.json). See the [baseline handbook](docs/G6_DeviceGuard_Reproduction_EN.md). This directory includes selected baseline source, reference aggregates and the two model exports already distributed in the parent repository. The full archival checksum list applies to the complete baseline package.

Synthetic runs write to a dedicated temporary directory outside the study tree, including when the source archive itself is extracted in the system temporary directory.

The E10 systems check searches project inputs by default. Use the path-separated G6_E10_EVIDENCE_DIRS variable for additional study-owned directories. G6_CONTROL_STATE and G6_CONTROL_ADMIN select an optional scheduler archive.

The historical run identifiers and file digests identify results produced by the archived code revision. This release records provenance using versioned research protocols. Earlier receipts remain verifiable against their corresponding archived ledgers.
