# Limitations

> Evidence: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`. Host timings are `HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME`. No Apple production, Core ML runtime, physical-device, Neural Engine, real-user FL, or currency/loss claim.

- IEEE-CIS and the historical V5 result were already exposed.
- Synthetic partitions do not establish user/device identity.
- DP-noise utility runs have no formal epsilon.
- SecAgg+ authenticated execution was blocked.
- Core ML conversion is static Linux evidence only.
- Host latency does not estimate Apple hardware.
- Novelty recovery uses known labels descriptively and does not discover a new fraud class.
- `TransactionAmt` is neither asserted currency nor loss.
- External validation was not run because no outcome-independent auth-free dataset selection was frozen before readout.
