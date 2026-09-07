# Final Portfolio Decision

The v4 external decision is **CONFIRM_XGBOOST**. Retain **XGBoost IEEE_FULL** as the best external/offline candidate and **FT-Transformer IEEE_EDGE** as the best measured edge-oriented candidate for research comparison. This does not approve deployment: IEEE-CIS is a public benchmark, EDGE semantics are conservative rather than hardware-proven, and no Apple runtime was measured.

Existing v1/v2 structural Core ML evidence remains intact. No v4 export was scientifically necessary because the external winner is still XGBoost and conversion should not dictate model selection. Core ML execution and physical Mac/iPhone latency remain `BLOCKED_EXTERNAL`.

TabPFN-3 remains a non-commercial, unevaluated foundation-model baseline pending explicit weight-license acceptance. GitHub push remains `BLOCKED_USER_ACTION` because no origin exists.
