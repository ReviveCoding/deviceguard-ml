# V6 Post-Hoc Executive Summary

> `DESCRIPTIVE_POSTHOC` / `EXPLORATORY_POSTHOC` / `OPERATIONAL_WHAT_IF`. Cross-generation rows are `DESCRIPTIVE_CROSS_GENERATION_POSTHOC`. These findings do not alter canonical V5 or V6 decisions.

The canonical compact V6 model had AP 0.1661, capture 0.0836, friction 0.0071, Brier 0.0756, and ECE 0.1429. Adding the frozen novelty queue increased descriptive capture to 0.0931 and amount-weighted descriptive capture to 0.1052, while friction rose to 0.0119. The novelty queue contained 21 recovered labeled false negatives and 274 novelty-only false positives.

The strongest supported V6 slice by AP was `dist2_bin=Q0_Q25` (n=1003, fraud=140, AP=0.4801); slice-conditioned friction was 0.0382, so this is diagnostic rather than a fairness or deployment claim.
