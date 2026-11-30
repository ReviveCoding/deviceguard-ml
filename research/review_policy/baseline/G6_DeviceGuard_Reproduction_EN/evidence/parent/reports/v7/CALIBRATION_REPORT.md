# Calibration closure

Identity, temperature, Platt, and isotonic candidates were fitted and selected only on
`CALIBRATION`. Isotonic won the frozen Brier/ECE hierarchy. The 1% legitimate-friction
threshold was then defined only on `POLICY` at 0.221929818392.

On the canonical historical locked block, Brier changed from 0.075590115 to
0.033623903; ECE changed from 0.142876094 to
0.002475528. AP changed from 0.166082437 to
0.152015342; isotonic can change ranking through ties, so this
is reported descriptively and not as a discrimination-improvement claim.

Calibration slope/intercept changed from 0.703722/
-2.300904 to 1.016343/
0.013767. Reliability tables and block-bootstrap
intervals are sealed in `artifacts/v7/CANONICAL_RESULTS.json`.

Evidence class: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`. This is neither a virgin holdout nor prospective validation.
