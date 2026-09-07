# Feature Contract

All contracts exclude `is_fraud`, `fraud_family`, IDs, and future state. The
feature-store implementation is in `src/deviceguard/features.py`.

MIN has amount, log amount, cyclic hour, and prior customer count. EDGE adds
prior amount mean/std, deviation, one-hour and 24-hour velocity, terminal prior
count/newness, confirmed-fraud rate, and distance from generated home. FULL adds
generated customer/terminal coordinates and customer profile mean/std.

Rolling state uses stable event ordering and shift-before-aggregation. A label
contributes only when `t_label_available(j) < t_event(i)`. Future-mutation tests
change later amounts and labels and require exact equality of all past EDGE
features. An equality-time test verifies that a label available exactly at an
event is excluded.

The EDGE contract hash frozen for E30 is
`deaa36d0c2f1b4a0e234905f47b55a108b25220499e3ba49f7c01a5798615a51`.
Generated distance is plausible as a local behavioral feature in this study;
it is not evidence of any Apple signal.
