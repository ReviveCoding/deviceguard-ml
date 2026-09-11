# Federated and Privacy Diagnostics

> `DESCRIPTIVE_POSTHOC` / `EXPLORATORY_POSTHOC` / `OPERATIONAL_WHAT_IF`. Cross-generation rows are `DESCRIPTIVE_CROSS_GENERATION_POSTHOC`. These findings do not alter canonical V5 or V6 decisions.

All units are `SYNTHETIC_CLIENT_PARTITIONS`, never users or devices.

- `IID_LIKE`, noise 0.0: AP 0.1500, client AP std 0.0311, communication 8192800 bytes.
- `NON_IID_TEMPORAL_CATEGORY`, noise 0.0: AP 0.1120, client AP std 0.0529, communication 8192800 bytes.
- `NON_IID_TEMPORAL_CATEGORY`, noise 0.5: AP 0.1027, client AP std 0.0516, communication 8192800 bytes.
- `NON_IID_TEMPORAL_CATEGORY`, noise 1.0: AP 0.0948, client AP std 0.0503, communication 8192800 bytes.
- `NON_IID_TEMPORAL_CATEGORY`, noise 1.5: AP 0.0698, client AP std 0.0401, communication 8192800 bytes.

No formal epsilon exists for these runs. Delta 1e-5 is target-only. The DP epsilon/utility frontier is `NOT_AVAILABLE_NO_FORMAL_ACCOUNTANT`. SecAgg+ overhead is `NOT_AVAILABLE_AUTHENTICATED_SECAGGPLUS_BLOCKED`; secure aggregation is not DP. Centralized/federated row error cohorts are `NOT_RUN_CANONICAL_FEDERATED_SCORES_NOT_PERSISTED_AND_POSTHOC_FREEZE_PROHIBITS_REGENERATION`.
