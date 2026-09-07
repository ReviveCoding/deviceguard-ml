# Advanced Model Report

Protocol: `deviceguard-v2-advanced-external-20260907`. Evidence class: **SIMULATED**.

The official `tabm==0.0.3` package supplied TabM and TabM-mini. The official
`rtdl-revisiting-models==0.0.2` package supplied FT-Transformer. Every heavy
neural fit used the single qualified CUDA GPU sequentially. Configuration,
license, package hashes, model hashes, training time, inference time, and VRAM
measurements are preserved in the freeze manifest and canonical warehouse.

| model | average_precision | roc_auc | recall_at_fpr_1pct | fraud_capture | novel_capture | known_capture | legitimate_friction | brier | ece | parameter_count | artifact_size_bytes | training_seconds | inference_seconds | peak_vram_bytes | feature_tier | calibrator | threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tabm_full_teacher | 0.1665 | 0.6796 | 0.2121 | 0.1837 | 0.0392 | 0.2500 | 0.0038 | 0.0067 | 0.0028 | 120480.0000 | 487525.0000 | 7.8312 | 0.0243 | 1887436800.0000 | FULL | isotonic | 0.0353 |
| xgboost | 0.1309 | 0.5609 | 0.1393 | 0.1393 | 0.0000 | 0.2032 | 0.0004 | 0.0068 | 0.0012 | nan | 1998598.0000 | 1.5092 | 0.0050 | 364904448.0000 | EDGE | isotonic | 0.0087 |
| deviceguard_v2_minus_isolation | 0.1068 | 0.7518 | 0.2688 | 0.2688 | 0.3216 | 0.2446 | 0.0072 | 0.0070 | 0.0025 | nan | 23666113.0000 | nan | 0.0116 | 364904448.0000 | EDGE | isotonic | 0.0290 |
| tabr_offline_teacher | 0.0880 | 0.6969 | 0.1344 | 0.1270 | 0.0392 | 0.1673 | 0.0075 | 0.0072 | 0.0031 | 55745.0000 | 1772705.0000 | 1.4904 | 0.0281 | 3521118208.0000 | FULL | isotonic | 0.0444 |
| gru | 0.0863 | 0.7033 | 0.1319 | 0.0715 | 0.0118 | 0.0989 | 0.0010 | 0.0073 | 0.0043 | nan | 15677.0000 | 2.8836 | 0.0117 | 404750336.0000 | EDGE | isotonic | 0.0661 |
| ft_transformer_d128 | 0.0847 | 0.7259 | 0.1184 | 0.2491 | 0.2745 | 0.2374 | 0.0121 | 0.0078 | 0.0034 | 268457.0000 | 1089976.0000 | 9.0649 | 0.0374 | 1887436800.0000 | EDGE | isotonic | 0.0330 |
| tabm_d128 | 0.0827 | 0.6927 | 0.1973 | 0.1406 | 0.0667 | 0.1745 | 0.0034 | 0.0076 | 0.0045 | 43232.0000 | 178277.0000 | 8.3929 | 0.0147 | 1069547520.0000 | EDGE | isotonic | 0.0407 |
| tabm_mini_k32 | 0.0816 | 0.6753 | 0.1800 | 0.1221 | 0.0588 | 0.1511 | 0.0027 | 0.0073 | 0.0045 | 23008.0000 | 96607.0000 | 7.1413 | 0.0149 | 1876951040.0000 | EDGE | isotonic | 0.0571 |
| tabm_mini_distilled_a025 | 0.0801 | 0.6984 | 0.1948 | 0.1344 | 0.0784 | 0.1601 | 0.0034 | 0.0074 | 0.0036 | 20720.0000 | 87726.0000 | 11.7586 | 0.0307 | 1887436800.0000 | EDGE | isotonic | 0.0556 |
| tabm_d256 | 0.0794 | 0.7070 | 0.1874 | 0.1430 | 0.0667 | 0.1781 | 0.0037 | 0.0077 | 0.0040 | 118752.0000 | 480357.0000 | 5.0961 | 0.0231 | 1876951040.0000 | EDGE | isotonic | 0.0636 |
| tabm_mini_k16 | 0.0793 | 0.6710 | 0.1652 | 0.1307 | 0.0549 | 0.1655 | 0.0030 | 0.0075 | 0.0041 | 20720.0000 | 87455.0000 | 6.9004 | 0.0280 | 1876951040.0000 | EDGE | isotonic | 0.0641 |
| ft_transformer_d64 | 0.0775 | 0.7279 | 0.1603 | 0.1603 | 0.0471 | 0.2122 | 0.0041 | 0.0086 | 0.0063 | 68821.0000 | 291341.0000 | 8.0624 | 0.0300 | 1881145344.0000 | EDGE | isotonic | 0.0294 |
| compact_mlp | 0.0765 | 0.6895 | 0.1480 | 0.1480 | 0.1333 | 0.1547 | 0.0043 | 0.0073 | 0.0036 | nan | 11525.0000 | 5.7563 | 0.0033 | 346030080.0000 | EDGE | isotonic | 0.0444 |
| tabm_mini_k8 | 0.0753 | 0.6604 | 0.1406 | 0.1406 | 0.0549 | 0.1799 | 0.0040 | 0.0076 | 0.0036 | 19576.0000 | 82834.0000 | 7.8728 | 0.0275 | 1876951040.0000 | EDGE | isotonic | 0.0261 |
| tabm_mini_distilled_a05 | 0.0672 | 0.6797 | 0.1726 | 0.0863 | 0.0627 | 0.0971 | 0.0017 | 0.0074 | 0.0034 | 20720.0000 | 87713.0000 | 7.8189 | 0.0625 | 1887436800.0000 | EDGE | isotonic | 0.1075 |
| catboost | 0.0671 | 0.5657 | 0.1171 | 0.1171 | 0.0078 | 0.1673 | 0.0077 | 0.0073 | 0.0010 | nan | 861064.0000 | 4.6152 | 0.0065 | 15237906432.0000 | EDGE | isotonic | 0.0142 |
| rules | 0.0471 | 0.7402 | 0.0284 | 0.3847 | 0.5059 | 0.3291 | 0.0411 | 0.0084 | 0.0053 | nan | nan | nan | nan | nan | EDGE | isotonic | 0.0412 |
| logistic | 0.0453 | 0.7070 | 0.1430 | 0.0358 | 0.0118 | 0.0468 | 0.0010 | 0.0075 | 0.0042 | nan | 1841.0000 | 0.5901 | 0.0023 | 0.0000 | EDGE | isotonic | 0.0543 |

TabR ran as an offline FULL-feature retrieval teacher through the pinned official checkout. Its bounded retrieval rows, memory footprint, latency, revision, and artifact are recorded; it is not an edge candidate. TabPFN-3 was not accessed because explicit weight-license
acceptance was absent.

![Advanced AP](figures/advanced_model_ap.png)

![TabM widths](figures/tabm_ensemble_width.png)
