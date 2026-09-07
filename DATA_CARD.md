# Data Card

The development dataset contains 146,516 simulated transactions, 2,498
customers, 900 terminals, and 830 fraud labels (0.566%). The independent locked
dataset contains 99,233 transactions, 2,495 customers, 900 terminals, and 862
fraud labels (0.869%). Both have zero missing values by construction. The
locked dataset contains 601 known-family and 261 controlled novel-family fraud
rows. Amount spans 0.50 to 1,299.28 in arbitrary currency units in development.

Rows contain stable simulated customer/terminal IDs, event and observation
times, a semi-synthetic label-availability time, amount, generated geometry,
profile values, fraud label/family, and derived past-only state. They contain no
people, demographic attributes, real merchants, real cards, or real device
identifiers.

The base generator adapts ideas and GPL-3.0 code structure from the official
[Fraud Detection Handbook repository](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook),
pinned at `81cf7d1714bb7b2f5b496407d9055d91dc68dc25`. DeviceGuard extensions are
implemented separately. Dataset manifests in `data/manifests/` contain hashes,
schema, row counts, timestamps, terms, and claim boundaries.

Permitted uses are offline method comparison, temporal leakage tests,
controlled robustness, contribution-bounded telemetry, and local systems
measurement. Prohibited uses include claims about real fraud prevalence,
customer behavior, authentic chargeback delay, Apple data, production impact,
or demographic effects.
