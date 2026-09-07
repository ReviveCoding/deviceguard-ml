# Final Status v2

Overall state: `V2_OPEN_CORE_COMPLETE_EXTERNAL_BLOCKED_USER_ACTION`

v1 tag: `v1-open-core-locked`  
v1 immutable decision: `BLOCK_DEPLOYMENT`  
v2 branch: `v2-advanced-external`  
v2 protocol: `deviceguard-v2-advanced-external-20260907-r2`  
v2 decision: `RETAIN_XGBOOST`  
selected model: `xgboost`

An earlier frozen attempt is preserved under `reports/v2/attempt1/` as
`INVALID_MATCHED_FRICTION_PROTOCOL`; isotonic ties collapsed its policy budgets,
so none of its locked outcomes support r2 claims.

## Executed advanced models

TabM (two bounded configurations), TabM-mini (k=32/16/8), FT-Transformer
(two bounded configurations), FULL TabM teacher, EDGE TabM-mini distilled
students, compact temporal bipartite GraphSAGE, and DeviceGuard-v2 ablations
were executed on CUDA. XGBoost, CatBoost, logistic, rules, compact MLP, and GRU
were re-executed on new v2 data.

TabR: `PASS` as an offline retrieval teacher; not edge-eligible.  
TabPFN-3: `BLOCKED_USER_ACTION` because explicit license acceptance/token is absent.  
IEEE-CIS: `BLOCKED_USER_ACTION` because Kaggle credentials/rule acceptance are absent.

## Matched-friction results

| model | average_precision | roc_auc | recall_at_fpr_1pct | fraud_capture | novel_capture | known_capture | legitimate_friction | brier | ece | parameter_count | artifact_size_bytes | training_seconds | inference_seconds | peak_vram_bytes | feature_tier | calibrator | threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tabm_full_teacher | 0.2181 | 0.7204 | 0.2621 | 0.2124 | 0.0905 | 0.2633 | 0.0027 | 0.0067 | 0.0036 | 120480.0000 | 487525.0000 | 8.6422 | 0.0241 | 1887436800.0000 | FULL | beta | 0.0294 |
| xgboost | 0.1715 | 0.5960 | 0.1820 | 0.1820 | 0.0082 | 0.2547 | 0.0090 | 0.0068 | 0.0021 | nan | 1882293.0000 | 1.3424 | 0.0041 | 364904448.0000 | EDGE | beta | 0.0085 |
| tabm_mini_distilled_a05 | 0.1605 | 0.7098 | 0.2646 | 0.1966 | 0.1852 | 0.2014 | 0.0021 | 0.0072 | 0.0047 | 20720.0000 | 87713.0000 | 11.3952 | 0.0643 | 1887436800.0000 | EDGE | beta | 0.0507 |
| ft_transformer_d64 | 0.1595 | 0.7230 | 0.2148 | 0.2027 | 0.0700 | 0.2582 | 0.0054 | 0.0072 | 0.0041 | 68821.0000 | 291341.0000 | 8.1913 | 0.0337 | 1881145344.0000 | EDGE | platt | 0.0326 |
| catboost | 0.1486 | 0.6004 | 0.1845 | 0.1808 | 0.0082 | 0.2530 | 0.0082 | 0.0070 | 0.0020 | nan | 861048.0000 | 4.1016 | 0.0059 | 15237906432.0000 | EDGE | beta | 0.0119 |
| tabm_d256 | 0.1340 | 0.7190 | 0.2451 | 0.1748 | 0.0823 | 0.2134 | 0.0023 | 0.0075 | 0.0053 | 118752.0000 | 480421.0000 | 6.5178 | 0.0232 | 1876951040.0000 | EDGE | beta | 0.0595 |
| tabm_mini_distilled_a025 | 0.1330 | 0.7108 | 0.2488 | 0.1881 | 0.0905 | 0.2289 | 0.0039 | 0.0074 | 0.0048 | 20720.0000 | 87726.0000 | 8.9798 | 0.0622 | 1887436800.0000 | EDGE | beta | 0.0354 |
| tabm_d128 | 0.1326 | 0.7151 | 0.2585 | 0.1917 | 0.1152 | 0.2238 | 0.0028 | 0.0076 | 0.0051 | 43232.0000 | 178277.0000 | 8.1921 | 0.0171 | 1069547520.0000 | EDGE | beta | 0.0469 |
| tabr_offline_teacher | 0.1273 | 0.7018 | 0.1578 | 0.1177 | 0.0041 | 0.1652 | 0.0018 | 0.0074 | 0.0051 | 55745.0000 | 1826657.0000 | 1.0870 | 0.0247 | 3521118208.0000 | FULL | platt | 0.0314 |
| ft_transformer_d128 | 0.1256 | 0.7085 | 0.1930 | 0.1869 | 0.0247 | 0.2547 | 0.0074 | 0.0075 | 0.0044 | 268457.0000 | 1089976.0000 | 8.3116 | 0.0339 | 1887436800.0000 | EDGE | beta | 0.0209 |
| tabm_mini_k8 | 0.1211 | 0.7111 | 0.2379 | 0.1833 | 0.0741 | 0.2289 | 0.0042 | 0.0076 | 0.0048 | 19576.0000 | 82834.0000 | 5.8552 | 0.0255 | 1876951040.0000 | EDGE | beta | 0.0439 |
| tabm_mini_k32 | 0.1191 | 0.7071 | 0.2379 | 0.1820 | 0.0658 | 0.2306 | 0.0038 | 0.0077 | 0.0053 | 23008.0000 | 96607.0000 | 6.2576 | 0.0139 | 1876951040.0000 | EDGE | beta | 0.0406 |
| compact_mlp | 0.1145 | 0.6958 | 0.2269 | 0.1481 | 0.0494 | 0.1893 | 0.0022 | 0.0074 | 0.0049 | 1521.0000 | 11525.0000 | 5.0353 | 0.0024 | 346030080.0000 | EDGE | platt | 0.0583 |
| tabm_mini_k16 | 0.1113 | 0.6962 | 0.2209 | 0.1638 | 0.0453 | 0.2134 | 0.0025 | 0.0076 | 0.0052 | 20720.0000 | 87455.0000 | 5.1430 | 0.0291 | 1876951040.0000 | EDGE | beta | 0.0469 |
| deviceguard_v2_minus_isolation | 0.0978 | 0.7544 | 0.2718 | 0.3034 | 0.3580 | 0.2806 | 0.0128 | 0.0079 | 0.0038 | nan | 22064561.0000 | nan | 0.0141 | 1069547520.0000 | EDGE | beta | 0.0461 |
| gru | 0.0911 | 0.6754 | 0.1347 | 0.0862 | 0.0041 | 0.1205 | 0.0009 | 0.0075 | 0.0055 | 2905.0000 | 15677.0000 | 3.0813 | 0.0114 | 404750336.0000 | EDGE | beta | 0.0556 |
| logistic | 0.0668 | 0.6928 | 0.1432 | 0.0631 | 0.0082 | 0.0861 | 0.0010 | 0.0076 | 0.0053 | 15.0000 | 1841.0000 | 0.3719 | 0.0027 | 0.0000 | EDGE | platt | 0.0533 |
| rules | 0.0502 | 0.7481 | 0.0182 | 0.4430 | 0.5720 | 0.3890 | 0.0473 | 0.0082 | 0.0046 | nan | nan | nan | nan | nan | EDGE | beta | 0.0073 |

## Model-specific calibrators

| model | method | brier | ece | minimum_budget_utilization | selection_split |
|---|---|---|---|---|---|
| rules | beta | 0.0056 | 0.0007 | 0.3077 | CHRONOLOGICAL_LAST_30_PERCENT |
| logistic | platt | 0.0060 | 0.0017 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |
| xgboost | beta | 0.0051 | 0.0004 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |
| catboost | beta | 0.0049 | 0.0008 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |
| compact_mlp | platt | 0.0057 | 0.0022 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |
| gru | beta | 0.0057 | 0.0032 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |
| tabm_d128 | beta | 0.0051 | 0.0017 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |
| tabm_d256 | beta | 0.0050 | 0.0022 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |
| tabm_mini_k32 | beta | 0.0052 | 0.0015 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |
| tabm_mini_k16 | beta | 0.0052 | 0.0027 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |
| tabm_mini_k8 | beta | 0.0052 | 0.0015 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |
| ft_transformer_d64 | platt | 0.0050 | 0.0012 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |
| ft_transformer_d128 | beta | 0.0048 | 0.0013 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |
| tabm_full_teacher | beta | 0.0051 | 0.0009 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |
| tabm_mini_distilled_a025 | beta | 0.0051 | 0.0022 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |
| tabm_mini_distilled_a05 | beta | 0.0052 | 0.0020 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |
| tabr_offline_teacher | platt | 0.0058 | 0.0015 | 1.0000 | CHRONOLOGICAL_LAST_30_PERCENT |

## DeviceGuard-v2 and other evidence

Selected DeviceGuard variant: `deviceguard_v2_minus_isolation` with
`supervised, kmeans, autoencoder, velocity, confirmed_history, model_disagreement`. Graph result, distillation,
DP accounting, paired day-block intervals, and release gates are in the linked
reports and canonical warehouse.

The same-seed frozen distillation supplement found an AP difference of +0.02443
(95% day-block CI +0.01471 to +0.03067). It is secondary simulated evidence and
did not change the main v2 decision.

DP privacy units are CUSTOMER-DAY and a separate WHOLE SIMULATED CUSTOMER
relation clipped to seven customer-days for one vector release. No unrestricted
whole-user guarantee is claimed.

Core ML v1 exports remain preserved. v2 export status is
`PASS_STRUCTURAL_EXPORT`. Core ML runtime and physical Apple-device
qualification are `BLOCKED_EXTERNAL`.

## Reproduction and blocked-extension commands

```bash
cd /mnt/c/Users/bjw-0/Downloads/deviceguard-ml
DEVICEGUARD_REPO=$PWD DEVICEGUARD_RUNTIME_ROOT=/home/bjw-0/.local/share/deviceguard-ml-runtime DEVICEGUARD_DATA_ROOT=/home/bjw-0/.local/share/deviceguard-ml-runtime/data DEVICEGUARD_MODEL_CACHE=/home/bjw-0/.local/share/deviceguard-ml-runtime/models /home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python -m deviceguard.v2_pipeline --resume
```

IEEE-CIS and TabPFN resume instructions are in `reports/v2/IEEE_CIS_REPORT.md`
and `reports/v2/TABPFN3_HANDOFF.md`. Physical-device handoff remains in
`COREML_HANDOFF.md`.

## Claim limitations

All v2 Open-Core model results are SIMULATED and offline. No IEEE-CIS, TabPFN-3,
Apple data, production impact, Core ML runtime, Neural Engine placement,
physical-device latency, or multi-node claim is supported.
