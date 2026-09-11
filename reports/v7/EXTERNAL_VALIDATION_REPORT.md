# External public method validation

OpenML dataset 42175 version 1
(`CreditCardFraudDetection`, license `Public`) was selected
from metadata before downloading outcomes. Exact ARFF SHA-256:
`62416dc7dc34cf7abda5db818e8db92e91152fb2085340f7681bd6f0fe6130ce` (156437875 bytes). Provenance is the
Worldline/ULB European-card research dataset. The evaluation block has
42722 rows and
52 fraud examples.

| Model | AP | ROC-AUC | Brier | ECE | Capture | Friction | Review precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic | 0.712632 | 0.973814 | 0.000451 | 0.000255 | 0.807692 | 0.004054 | 0.195349 |
| compact_neural | 0.705404 | 0.969450 | 0.000452 | 0.000409 | 0.807692 | 0.003117 | 0.240000 |
| xgboost | 0.694577 | 0.952863 | 0.000425 | 0.000258 | 0.750000 | 0.000234 | 0.795918 |

Chronological `Time` splits were used. Calibration was selected only on the calibration
block and thresholds only on the policy block. The 500-replicate contiguous time-block
intervals are sealed with the results and are appropriately broad. This is
`EXTERNAL_PUBLIC_METHOD_VALIDATION`, not direct model transfer; anonymized PCA features
were never mapped to IEEE_EDGE semantics.
