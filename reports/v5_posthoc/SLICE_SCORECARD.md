# Supported slice robustness scorecard

**POSTHOC_DIAGNOSTIC**. Sealed controlled EDGE decision: `INCONCLUSIVE_EDGE`. Sealed distillation decision: `INCONCLUSIVE_DISTILLATION`. No model selection, threshold, or model artifact changed.

Re-analysis of the already validated 8-window/ POLICY-bin aggregate Parquet only. Primary support: n ≥ 2,000 and fraud positives ≥ 50. Marginal families are temporal, amount, ProductCD, card4, card6, email pattern, and missingness. Families overlap; these percentiles describe reported slice values, not an independent population or a model-ranking score.

## Average precision

| Model | Slices | Overall | Median | P10 | P90 | Worst | Worst cohort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_edge | 26 | 0.120487 | 0.124740 | 0.036837 | 0.170859 | 0.031444 | ProductCD=S (n=2437, fraud=113) |
| xgboost_edge | 26 | 0.172421 | 0.183171 | 0.104614 | 0.257755 | 0.066578 | ProductCD=W (n=45426, fraud=900) |
| catboost_edge | 26 | 0.191319 | 0.195511 | 0.102398 | 0.274028 | 0.047901 | ProductCD=W (n=45426, fraud=900) |
| tabm_edge | 26 | 0.173591 | 0.177172 | 0.062908 | 0.258980 | 0.029883 | ProductCD=W (n=45426, fraud=900) |
| tabm_mini_edge | 26 | 0.175591 | 0.180822 | 0.073022 | 0.256829 | 0.027879 | ProductCD=W (n=45426, fraud=900) |
| ft_transformer_edge | 26 | 0.168560 | 0.169620 | 0.085023 | 0.259912 | 0.028038 | ProductCD=W (n=45426, fraud=900) |
| tabpfn3_edge | 26 | 0.180937 | 0.187606 | 0.090410 | 0.251355 | 0.074625 | ProductCD=S (n=2437, fraud=113) |
| tabm_mini_edge_plain | 26 | 0.170727 | 0.162038 | 0.064070 | 0.253316 | 0.029300 | ProductCD=W (n=45426, fraud=900) |
| tabm_mini_edge_distilled | 26 | 0.171816 | 0.164250 | 0.067325 | 0.254771 | 0.030158 | ProductCD=W (n=45426, fraud=900) |

## Frozen-policy fraud capture

| Model | Slices | Overall | Median | P10 | P90 | Worst | Worst cohort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_edge | 26 | 0.050610 | 0.050510 | 0.003267 | 0.095849 | 0.000000 | ProductCD=S (n=2437, fraud=113) |
| xgboost_edge | 26 | 0.123814 | 0.121613 | 0.041904 | 0.202843 | 0.026549 | ProductCD=S (n=2437, fraud=113) |
| catboost_edge | 26 | 0.135563 | 0.132360 | 0.027162 | 0.236910 | 0.003333 | ProductCD=W (n=45426, fraud=900) |
| tabm_edge | 26 | 0.102576 | 0.092310 | 0.009406 | 0.190668 | 0.000000 | ProductCD=S (n=2437, fraud=113) |
| tabm_mini_edge | 26 | 0.107998 | 0.099421 | 0.012861 | 0.198252 | 0.000000 | ProductCD=S (n=2437, fraud=113) |
| ft_transformer_edge | 26 | 0.128333 | 0.133742 | 0.021902 | 0.218060 | 0.000000 | ProductCD=S (n=2437, fraud=113) |
| tabpfn3_edge | 26 | 0.118843 | 0.116217 | 0.059742 | 0.172889 | 0.035398 | ProductCD=S (n=2437, fraud=113) |
| tabm_mini_edge_plain | 26 | 0.103931 | 0.097184 | 0.007372 | 0.195871 | 0.000000 | ProductCD=S (n=2437, fraud=113) |
| tabm_mini_edge_distilled | 26 | 0.101672 | 0.097698 | 0.006151 | 0.192958 | 0.000000 | ProductCD=S (n=2437, fraud=113) |

## Legitimate friction

| Model | Slices | Overall | Median | P10 | P90 | Worst | Worst cohort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_edge | 26 | 0.009078 | 0.008431 | 0.001970 | 0.027843 | 0.075588 | ProductCD=C (n=6481, fraud=951) |
| xgboost_edge | 26 | 0.010204 | 0.010016 | 0.002154 | 0.032911 | 0.078662 | ProductCD=C (n=6481, fraud=951) |
| catboost_edge | 26 | 0.010380 | 0.009720 | 0.001558 | 0.036402 | 0.092043 | ProductCD=C (n=6481, fraud=951) |
| tabm_edge | 26 | 0.008269 | 0.007735 | 0.000345 | 0.030891 | 0.079024 | ProductCD=C (n=6481, fraud=951) |
| tabm_mini_edge | 26 | 0.008814 | 0.007910 | 0.000546 | 0.032406 | 0.081917 | ProductCD=C (n=6481, fraud=951) |
| ft_transformer_edge | 26 | 0.010186 | 0.009764 | 0.002349 | 0.032359 | 0.072694 | ProductCD=C (n=6481, fraud=951) |
| tabpfn3_edge | 26 | 0.009289 | 0.009315 | 0.004399 | 0.023479 | 0.050271 | ProductCD=C (n=6481, fraud=951) |
| tabm_mini_edge_plain | 26 | 0.008867 | 0.007740 | 0.000383 | 0.033111 | 0.084629 | ProductCD=C (n=6481, fraud=951) |
| tabm_mini_edge_distilled | 26 | 0.008462 | 0.007107 | 0.000286 | 0.031813 | 0.081917 | ProductCD=C (n=6481, fraud=951) |

## 10-bin equal-width ECE

| Model | Slices | Overall | Median | P10 | P90 | Worst | Worst cohort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_edge | 26 | 0.004671 | 0.008133 | 0.002865 | 0.018499 | 0.025687 | ProductCD=R (n=2938, fraud=137) |
| xgboost_edge | 26 | 0.001971 | 0.008099 | 0.003359 | 0.021225 | 0.041005 | ProductCD=C (n=6481, fraud=951) |
| catboost_edge | 26 | 0.004265 | 0.008211 | 0.003841 | 0.018373 | 0.032028 | ProductCD=C (n=6481, fraud=951) |
| tabm_edge | 26 | 0.005251 | 0.006629 | 0.003125 | 0.014034 | 0.023191 | ProductCD=C (n=6481, fraud=951) |
| tabm_mini_edge | 26 | 0.004814 | 0.006362 | 0.004654 | 0.015437 | 0.020032 | ProductCD=C (n=6481, fraud=951) |
| ft_transformer_edge | 26 | 0.003598 | 0.007368 | 0.003425 | 0.019835 | 0.027943 | ProductCD=C (n=6481, fraud=951) |
| tabpfn3_edge | 26 | 0.001851 | 0.006999 | 0.003705 | 0.017859 | 0.033613 | ProductCD=C (n=6481, fraud=951) |
| tabm_mini_edge_plain | 26 | 0.003865 | 0.006543 | 0.002471 | 0.013972 | 0.022868 | ProductCD=C (n=6481, fraud=951) |
| tabm_mini_edge_distilled | 26 | 0.003701 | 0.006796 | 0.003040 | 0.014577 | 0.022902 | ProductCD=C (n=6481, fraud=951) |

For AP/capture, low is adverse; for friction/ECE, high is adverse. Overall ECE in this table uses the same operational 10-bin estimator as the slices, not the sealed ECE estimator. Existing temporal AP/capture intervals live in `temporal_slice_metrics.parquet`; this dashboard does not imply that the worst point estimate is significantly worse. Requested FIT-derived and 10-window dashboards remain blocked.

## Existing predefined intersections

Under the same primary support gate, CatBoost has 10 reportable rows among the three requested intersection families represented by the old diagnostic definitions: 0 time × amount, 6 ProductCD × amount, and 4 card4 × card6. The highest observed legitimate friction is 8.019% in `C × AMTQ_00` (n=2,912, fraud=393). Legacy lower-support intersections were suppressed under their earlier rule, so the requested exploratory 500/20 tier cannot be restored from aggregate tables. Missingness × amount and OOD × time require row-level evidence.
