# Calibration and policy contract

Both frozen candidates use separately serialized isotonic calibrators fitted only on
CALIBRATION. Apply the correct calibrator to the scalar fraud probability, then compare to:

- compact threshold: `0.22192981839179995`
- XGBoost threshold: `0.33536586165428167`

Do not interpolate or substitute one candidate's calibration contract for the other.
