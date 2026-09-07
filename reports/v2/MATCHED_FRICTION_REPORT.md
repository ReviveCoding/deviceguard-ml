# Matched-Friction Report

This report corrects the v1 policy-comparison limitation. Each model has its
own calibrator, selected only on CALIBRATION rows, and its own threshold for
each target, derived only from POLICY rows. The numerical thresholds are not
shared. Frozen thresholds target 0.1%, 0.25%, 0.5%, 1%, and 2% development
legitimate friction; observed locked friction is reported rather than forced.

At the primary 1% target, `xgboost` captured 18.20%
of fraud at 0.90% observed legitimate
friction. XGBoost captured 18.20% at
0.90%. DeviceGuard-v2 (`deviceguard_v2_minus_isolation`) captured
30.34%, including 35.80% of controlled
novel fraud, at 1.28% friction.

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

Paired day-block differences versus XGBoost (candidate minus baseline):

| candidate | baseline | replicates | ap_estimate | ap_ci_low | ap_ci_high | capture_estimate | capture_ci_low | capture_ci_high | novel_capture_estimate | novel_capture_ci_low | novel_capture_ci_high | brier_estimate | brier_ci_low | brier_ci_high | ece_estimate | ece_ci_low | ece_ci_high | estimate | ci_low | ci_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deviceguard_v2_minus_isolation | xgboost | 500.00000 | -0.07371 | -0.09708 | -0.04947 | 0.12136 | 0.07980 | 0.15893 | 0.34979 | 0.25782 | 0.45385 | 0.00106 | 0.00087 | 0.00125 | 0.00166 | 0.00126 | 0.00236 | 0.12136 | 0.07980 | 0.15893 |
| ft_transformer_d64 | xgboost | 500.00000 | -0.01205 | -0.03287 | 0.00783 | 0.02063 | 0.00238 | 0.03915 | 0.06173 | 0.03018 | 0.10298 | 0.00032 | 0.00013 | 0.00053 | 0.00199 | 0.00153 | 0.00264 | 0.02063 | 0.00238 | 0.03915 |
| catboost | xgboost | 500.00000 | -0.02296 | -0.03488 | -0.01224 | -0.00121 | -0.01340 | 0.01139 | 0.00000 | -0.01132 | 0.01227 | 0.00022 | 0.00012 | 0.00031 | -0.00011 | -0.00025 | 0.00007 | -0.00121 | -0.01340 | 0.01139 |

![Matched capture](figures/matched_friction_capture.png)

![Novel capture](figures/matched_friction_novel_capture.png)

![Frontiers](figures/friction_frontiers.png)
