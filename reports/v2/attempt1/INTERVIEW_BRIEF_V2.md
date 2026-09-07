# Interview Brief v2

The project asks whether modern tabular deep learning and compact fusion improve
fraud detection under temporal drift at equal customer-friction cost. v1 exposed
a policy error: one shared numerical threshold made model capture incomparable.
v2 preserved that locked result and introduced per-model calibration and policy
thresholds selected from separate temporal roles.

The strongest deployable selection was `xgboost` and the release outcome was
`RETAIN_XGBOOST`. At the frozen 1% target its locked simulated AP was
0.1309, fraud capture 13.93%,
novel capture 0.00%, and observed friction
0.04%. The largest engineering limitation is
that IEEE-CIS, TabPFN-3 weights, and physical Apple hardware require external user
action. The graph model also exposed an identity-transfer limitation: learned
entity tables are not valid across independently generated customer populations.

Production work would require authorized realistic data, stable entity and label
semantics, prospective evaluation, abuse review, calibrated operational budgets,
privacy governance, monitoring, and physical-device runtime qualification.
