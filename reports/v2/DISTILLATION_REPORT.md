# Distillation Report

The FULL teacher used the FULL feature contract. Both students used EDGE only;
teacher-only coordinates and profile parameters never entered student inference.
Distillation temperature and weights were selected before freeze from development
validation evidence. A positive or negative transfer result is retained.

| model | feature_tier | average_precision | fraud_capture | novel_capture | brier | artifact_size_bytes |
|---|---|---|---|---|---|---|
| tabm_mini_k16 | EDGE | 0.1113 | 0.1638 | 0.0453 | 0.0076 | 87455.0000 |
| tabm_full_teacher | FULL | 0.2181 | 0.2124 | 0.0905 | 0.0067 | 487525.0000 |
| tabm_mini_distilled_a025 | EDGE | 0.1330 | 0.1881 | 0.0905 | 0.0074 | 87726.0000 |
| tabm_mini_distilled_a05 | EDGE | 0.1605 | 0.1966 | 0.1852 | 0.0072 | 87713.0000 |

## Same-seed frozen supplement

The initial table below is architecturally matched but seed-confounded, so it is
not used for causal attribution. The supplement fixes architecture,
initialization seed, batching, data, calibrator selection, and policy procedure;
only the distillation loss differs. It was frozen before generating a new locked
stream and cannot alter the main v2 decision.

| model | calibrator | average_precision | fraud_capture | novel_capture | legitimate_friction | brier | ece |
|---|---|---|---|---|---|---|---|
| plain_same_seed | beta | 0.1345 | 0.1925 | 0.1525 | 0.0035 | 0.0075 | 0.0051 |
| distilled_same_seed | beta | 0.1590 | 0.2126 | 0.2466 | 0.0030 | 0.0071 | 0.0046 |

Distilled minus plain AP was 0.02443 (95% day-block CI
0.01471 to 0.03067); capture
difference was 0.02013
(0.00244 to 0.03546), and
novel-capture difference was 0.09417
(0.05155 to
0.14292). Result:
`DISTILLATION_IMPROVED_AP`.

![Same-seed distillation](figures/distillation_same_seed.png)


![Teacher/student](figures/teacher_student.png)
