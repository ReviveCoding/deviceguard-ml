# Privacy Boundary

The conceptual boundary is raw local history to deterministic local feature
state to local model to risk output. EDGE uses 14 transaction-local or
past-state features; MIN uses five. FULL adds generated coordinates and profile
values for offline comparison. No identifier is a model feature.

Privacy minimization has a measurable cost in this simulation. On candidate
selection, cost-sensitive logistic AP was 0.0661 for FULL, 0.0564 for EDGE,
and 0.0168 for MIN. These uncalibrated linear-model results isolate feature
contract effects; they do not quantify legal privacy risk or production value.

DP telemetry releases daily high-risk customer counts. Each stable simulated
customer contributes at most one indicator per day. A Gaussian mechanism uses
L2 sensitivity 1, target epsilon 2, delta 1e-6, and an independent Opacus RDP
calculation. The guarantee applies only to this aggregate simulated-identity
experiment. Transaction scores do not receive DP noise, and no claim of formal
user-level DP is made for an external dataset.
