# Metric Rationale

Average precision is the primary rank-quality summary because fraud is rare;
ROC AUC remains diagnostic. Recall at 1% FPR describes low-false-positive
operation. Brier score, fixed-bin ECE, adaptive ECE, and reliability plots
separate probability quality from ranking.

The product-style objective maximizes fraud capture subject to legitimate-user
friction. Thresholds are selected from POLICY rows and evaluated without
retuning on CANDIDATE_SELECTION and LOCKED_FUTURE. Review rate, count, and
precision represent finite review capacity. The frozen primary budget is 1%
with a locked maximum of 1.10%.

Known and novel mechanism capture are reported separately. Weekly metrics,
worst windows, label-delay sensitivity, adaptive degradation, and paired
day-block bootstrap intervals preserve temporal structure. Millions of rows
would not be treated as independent replicates; this study resamples whole
days. GPU systems claims use fresh-fit/run measurements, while CatBoost reports
two nondeterministic fit replicates.
