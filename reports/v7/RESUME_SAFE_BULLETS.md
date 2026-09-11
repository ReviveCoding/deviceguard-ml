# Wallet-resume-safe bullets

- Evidence: historical public IEEE-CIS prespecified reanalysis, not a new holdout.
- Compact calibration: Brier 0.075590 -> 0.033624; ECE
  0.142876 -> 0.002476; isotonic selected on CALIBRATION only.
- Portable candidate: XGBoost 1.7.6 -> Core ML static artifact; runtime remains macOS-blocked.
- DP: Flower RDP, delta 1e-5, no amplification, full 20/20 uniform synthetic partitions;
  noise=1: epsilon=12.301691, noise=2: epsilon=5.377728, noise=4: epsilon=2.451506, noise=8: epsilon=1.143151.
- SecAgg+: actual aggregate and all matched runs completed; it does not provide epsilon.
- External: OpenML 42175 v1, Public, SHA-256 `62416dc7dc34cf7abda5db818e8db92e91152fb2085340f7681bd6f0fe6130ce`;
  chronological public-method validation, not direct transfer.
- Dashboard is read-only; consult `evidence/v7/DASHBOARD_RUNTIME_SMOKE.json` for runtime status.
