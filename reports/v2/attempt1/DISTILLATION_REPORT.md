# Distillation Report

The FULL teacher used the FULL feature contract. Both students used EDGE only;
teacher-only coordinates and profile parameters never entered student inference.
Distillation temperature and weights were selected before freeze from development
validation evidence. A positive or negative transfer result is retained.

| model | feature_tier | average_precision | fraud_capture | novel_capture | brier | artifact_size_bytes |
|---|---|---|---|---|---|---|
| tabm_mini_k16 | EDGE | 0.0793 | 0.1307 | 0.0549 | 0.0075 | 87455.0000 |
| tabm_full_teacher | FULL | 0.1665 | 0.1837 | 0.0392 | 0.0067 | 487525.0000 |
| tabm_mini_distilled_a025 | EDGE | 0.0801 | 0.1344 | 0.0784 | 0.0074 | 87726.0000 |
| tabm_mini_distilled_a05 | EDGE | 0.0672 | 0.0863 | 0.0627 | 0.0074 | 87713.0000 |

![Teacher/student](figures/teacher_student.png)
