# V5 vs V6 Matched Diagnostics

> `DESCRIPTIVE_POSTHOC` / `EXPLORATORY_POSTHOC` / `OPERATIONAL_WHAT_IF`. Cross-generation rows are `DESCRIPTIVE_CROSS_GENERATION_POSTHOC`. These findings do not alter canonical V5 or V6 decisions.

`DESCRIPTIVE_CROSS_GENERATION_POSTHOC` only. V5 motivated V6, so the comparison is neither confirmatory nor causal.

- V5 CatBoost: AP 0.1913, capture 0.1356, friction 0.0104, Brier 0.0331, ECE 0.0043, FP 590, FN 1913, amount-weighted descriptive capture 0.0794.
- V6 compact distilled: AP 0.1661, capture 0.0836, friction 0.0071, Brier 0.0756, ECE 0.1429, FP 405, FN 2028, amount-weighted descriptive capture 0.0682.
- Temporal AP volatility: V5 0.0543; V6 0.0589.

No causal V6 improvement is claimed. Review policies differ, and the data were historically exposed.
