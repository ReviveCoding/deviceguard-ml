# Formal differential privacy report

Flower 1.36.0 executed `DifferentialPrivacyClientSideFixedClipping(FedAvg)` with
`fixedclipping_mod`. The population and sample are both 20
`SYNTHETIC_CLIENT_PARTITIONS`, aggregation weight is exactly one per partition, five
releases were made, clipping norm is 1.0, neighboring relation is
`ADD_OR_REMOVE_ONE`, sampling is conservatively `NO_AMPLIFICATION`, and delta is 1e-5.

The exact serialized Gaussian event ledgers replay through Flower `RdpAccountant`:
{epsilon_text}. No epsilon is reported outside these assumptions.
