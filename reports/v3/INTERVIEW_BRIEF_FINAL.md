# DeviceGuard-ML Interview Brief

## What was built

DeviceGuard-ML is an independent, simulated fraud-research portfolio focused on
temporal drift, delayed labels, privacy-minimized transaction-time features,
calibration, matched review friction, and deployment cost. The model ladder
includes boosted trees, compact sequence and tabular networks, TabM,
FT-Transformer, an official TabR retrieval teacher, compact GraphSAGE, and
teacher/student distillation.

## The decision

V1 correctly blocked deployment. V2 corrected the shared-threshold comparison,
ran model-specific calibrators and policy thresholds, and retained XGBoost.
Some neural candidates improved capture, but not enough to pass the complete
frozen quality/resource gates. The same-seed distillation supplement produced a
promising simulated AP improvement of `+0.0244`.

## What did not happen

IEEE-CIS rules/credentials, TabPFN-3 weight authorization, and physical Apple
hardware were unavailable. Those tracks failed closed. No external benchmark,
Apple data, production impact, Core ML runtime, or device-latency claim is made.

## Engineering judgment

The strongest aspect is not a forced model win; it is the governance path:
chronological roles, pre-readout freezes, model-specific calibration,
matched-friction policies, paired temporal uncertainty, invalid-attempt
retention, evidence-class separation, and explicit negative results.
