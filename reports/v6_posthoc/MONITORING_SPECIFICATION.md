# V6 Post-Hoc Monitoring Specification

> `DESCRIPTIVE_POSTHOC` / `EXPLORATORY_POSTHOC` / `OPERATIONAL_WHAT_IF`. Cross-generation rows are `DESCRIPTIVE_CROSS_GENERATION_POSTHOC`. These findings do not alter canonical V5 or V6 decisions.

- Input health: schema, missingness, unseen categories, feature drift.
- Supervised model: score drift, calibration, review rate, supported slice metrics.
- Novelty model: anomaly-score drift, novelty queue size, novelty-only yield, supervised overlap.
- Deployment: package size, host surrogate, Core ML conversion hash integrity.
- Federated: round convergence, participating synthetic clients, update norms, client dispersion, communication.
- Privacy: clipping fraction, accountant availability, epsilon/delta only when formal, SecAgg+ status.
- Outcomes: AP, fraud capture, legitimate friction, amount-weighted descriptive capture, false-negative recovery.

Alerts require investigation; they are not automatic causal diagnoses or production thresholds.
