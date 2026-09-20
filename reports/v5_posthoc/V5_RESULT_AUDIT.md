# V5 exact result audit

**POSTHOC_DIAGNOSTIC**. Sealed controlled EDGE decision: `INCONCLUSIVE_EDGE`. Sealed distillation decision: `INCONCLUSIVE_DISTILLATION`. No model selection, threshold, or model artifact changed.

Source: sealed tag `v5-edge-controlled-external-validated`, corrected Freeze B SHA-256 `fe42fb94fad93c93fe8c24e41ce829d30a7ec605469f9b358c833e3ccf697a94`. The JSON table retains full floating-point precision. Displayed metrics below are rounded to six decimals. All policies use their own frozen global threshold; capture and friction are observed on `LOCKED_FUTURE_V5`.

| Model | Contract | Calibrator | AP | ROC-AUC | Recall@1%FPR | Capture@1% policy | Legit. friction | Review yield | Brier | Canonical ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_edge | IEEE_EDGE | beta | 0.120487 | 0.739678 | 0.061455 | 0.050610 | 0.009078 | 0.178344 | 0.034507 | 0.005712 |
| xgboost_edge | IEEE_EDGE | platt | 0.172421 | 0.750582 | 0.121103 | 0.123814 | 0.010204 | 0.320843 | 0.033505 | 0.002763 |
| catboost_edge | IEEE_EDGE | platt | 0.191319 | 0.757535 | 0.130140 | 0.135563 | 0.010380 | 0.337079 | 0.033084 | 0.003647 |
| tabm_edge | IEEE_EDGE | beta | 0.173591 | 0.764367 | 0.116132 | 0.102576 | 0.008269 | 0.325681 | 0.033415 | 0.004974 |
| tabm_mini_edge | IEEE_EDGE | beta | 0.175591 | 0.760833 | 0.119747 | 0.107998 | 0.008814 | 0.322973 | 0.033347 | 0.004675 |
| ft_transformer_edge | IEEE_EDGE | beta | 0.168560 | 0.757026 | 0.119747 | 0.128333 | 0.010186 | 0.329085 | 0.033463 | 0.003706 |
| tabpfn3_edge | IEEE_EDGE | beta | 0.180937 | 0.777840 | 0.125621 | 0.118843 | 0.009289 | 0.332491 | 0.033329 | 0.002436 |
| tabm_mini_edge_plain | IEEE_EDGE | beta | 0.170727 | 0.763392 | 0.117036 | 0.103931 | 0.008867 | 0.313351 | 0.033503 | 0.004382 |
| tabm_mini_edge_distilled | IEEE_EDGE | platt | 0.171816 | 0.765506 | 0.113873 | 0.101672 | 0.008462 | 0.318697 | 0.033466 | 0.003618 |

## Frozen global policy thresholds

| Model | 0.1% | 0.25% | 0.5% | 1% | 2% |
| --- | --- | --- | --- | --- | --- |
| logistic_edge | 0.15895587417187923 | 0.15788673940139206 | 0.1562261067438955 | 0.1533522323057008 | 0.14937876493821137 |
| xgboost_edge | 0.37575592107464462 | 0.31618379945795083 | 0.27880515819484464 | 0.23443737956065711 | 0.18415031891393138 |
| catboost_edge | 0.37330126031737787 | 0.32522189257587908 | 0.28436667221188733 | 0.24142132557098628 | 0.18681452818356539 |
| tabm_edge | 0.33994317779282207 | 0.30387988286382922 | 0.27277798641725748 | 0.2455642412033841 | 0.201907860403053 |
| tabm_mini_edge | 0.34685974377981504 | 0.31037290796968847 | 0.27427352379452791 | 0.24118536624075448 | 0.20687033306282859 |
| ft_transformer_edge | 0.36599066901340138 | 0.34109147500445636 | 0.31390163037748114 | 0.27637625523773585 | 0.21586363465487529 |
| tabpfn3_edge | 0.46260978309742345 | 0.37901025190965931 | 0.3278659398202598 | 0.26867359448800371 | 0.20766338967336223 |
| tabm_mini_edge_plain | 0.34937311448806768 | 0.30905450360738573 | 0.27656615970126863 | 0.24603668553425453 | 0.20400872916935175 |
| tabm_mini_edge_distilled | 0.35546512618567661 | 0.30894582037620111 | 0.27917255919722855 | 0.24852589659955074 | 0.20491532894921863 |

## Resource evidence

| Model | Development fit s | Locked raw inference s | Development peak VRAM bytes | Artifact bytes |
| --- | --- | --- | --- | --- |
| logistic_edge | 31.377838 | 0.014715 | CPU | 975 |
| xgboost_edge | 4.797086 | 0.107843 | 90177536 | 9113358 |
| catboost_edge | 13.649027 | 0.014390 | 14933819392 | 2067880 |
| tabm_edge | 35.305858 | 0.230508 | 290577920 | 128165 |
| tabm_mini_edge | 30.714968 | 0.035028 | 322007040 | 326578 |
| ft_transformer_edge | 131.815173 | 0.255240 | 806851072 | 932168 |
| tabpfn3_edge | 1302.369088 | 232.530763 | 10403276800 | 1372 |
| tabm_mini_edge_plain | 54.034098 | 0.017365 | 156257280 | 87610 |
| tabm_mini_edge_distilled | 56.550984 | 0.015268 | 156307456 | 87726 |

The TabPFN artifact size is its 1,372-byte specification; its separate licensed checkpoint is 212,804,803 bytes. VRAM methods differ (CUDA allocator versus `nvidia-smi` sampling), and timings are WSL experiment measurements, not physical-device or production latency.

**Point-estimate leader:** CatBoost EDGE AP 0.191319. CatBoost minus TabPFN-3 AP 0.010382, paired 95% CI [-0.003963, 0.025244]. **Statistically supported decision:** `INCONCLUSIVE_EDGE`; the interval crosses zero.

**Distillation:** distilled AP 0.171816 versus plain 0.170727; difference 0.001089, paired 95% CI [-0.001217, 0.003420]. Decision `INCONCLUSIVE_DISTILLATION`.

**FULL versus EDGE:** V4 FULL AP 0.579795 versus V5 CatBoost EDGE 0.191319; descriptive difference 0.388476. The cohorts and protocols differ, so this is neither a paired ablation nor a causal feature effect.

`LOCKED_FUTURE_V5` was historically exposed by V4; it is a prespecified public-data temporal reanalysis, not a virgin holdout. TabPFN-3 is a non-commercial external baseline.

## Prose reconciliation

26 machine-checked substantive number/decision bindings passed across the sealed reports, status, and existing portfolio summary. `README.md` has no V5 headline numerical claim. The sealed `FINAL_STATUS_V5.md` retains a stale appended paragraph saying final quality gates and commit/tag are pending; `RUN_STATE_V5.json` says `PASS_COMPLETE`, and the annotated tag exists. The sealed file was not edited. Existing operational calibration uses a separate 10-bin equal-width ECE, so its values must not replace canonical ECE.
