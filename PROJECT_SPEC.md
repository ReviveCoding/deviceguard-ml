# DeviceGuard-ML Project Specification

DeviceGuard-ML asks whether a compact, privacy-minimized transaction-risk
system can improve controlled emerging-fraud detection under temporal shift
and delayed labels while satisfying independent quality, legitimate-friction,
calibration, robustness, privacy, systems, and deployability gates.

The work is an independent public-source and simulated-data study. It is not an
Apple project and contains no Apple Pay, Wallet, device, customer, or internal
architecture data. The product-style actions ALLOW, STEP_UP, and
HIGH_RISK_REVIEW are offline policy labels, not deployed transaction blocks.

The primary evidence domain is a simulator adapted from the open Fraud
Detection Handbook geometry/profile design at pinned commit
`81cf7d1714bb7b2f5b496407d9055d91dc68dc25`, with DeviceGuard mechanisms in a
separate extension function. Development, qualification, and locked future use
independent seeds. IEEE-CIS and Sparkov remain an optional authorized extension.

The release decision is gate-based. A weighted composite is prohibited. The
valid outcomes are PROMOTE_DEVICEGUARD, RETAIN_XGBOOST, RETAIN_CATBOOST,
RETAIN_COMPACT_MLP, RETAIN_LOGISTIC, and BLOCK_DEPLOYMENT. The frozen Open-Core
protocol resolved to `BLOCK_DEPLOYMENT` because the challenger violated its
legitimate-friction limit in locked future data.
