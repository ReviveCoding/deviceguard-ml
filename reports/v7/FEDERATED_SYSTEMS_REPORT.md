# Federated systems report

Fourteen five-round Flower runs completed: two baselines, eight DP grid points, two
SecAgg+ points, and two joint DP+SecAgg+ points. Every run used 20 deterministic
`SYNTHETIC_CLIENT_PARTITIONS`; none represents people, phones, customers, or Apple devices.

Each run moved a measured lower bound of 24,000 serialized model-update bytes. Wall-clock
and matched ratios are reported in the joint and frontier reports. Flower Simulation
Engine did not expose complete protocol/share byte telemetry, so total wire communication
is explicitly unavailable rather than estimated as measured fact.
