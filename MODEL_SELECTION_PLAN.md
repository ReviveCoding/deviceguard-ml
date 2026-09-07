# Model Selection Plan

Models are selected on temporal development roles. The best validation
supervised model supplies DeviceGuard's supervised component. Fusion is
eligible only when candidate-selection AP is no worse than baseline by 0.015
and qualification novel capture is no worse by 0.02. Calibration is chosen by
candidate-selection Brier after calibrators are fitted only on CALIBRATION.
The policy threshold comes only from POLICY.

XGBoost was the strongest eligible supervised baseline. Candidate-selection AP
was 0.2383; CatBoost replicates were 0.2345 and 0.2280, MLP 0.1265, GRU 0.1012,
unweighted logistic 0.0841, weighted logistic 0.0564, and the rule baseline
0.1771. DeviceGuard reached 0.2542 and improved qualification novel capture
from 0.55% to 8.24%, so it entered E30 as challenger.

Platt calibration was frozen. The policy budget was 1%; the resulting score
threshold was 0.0234438515. No choice was revisited after locked outcomes were
exposed.
