# Source Compression Frontier

> Evidence: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`. Host timings are `HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME`. No Apple production, Core ML runtime, physical-device, Neural Engine, real-user FL, or currency/loss claim.

Accuracy comes from runnable source models, not Core ML packages. The frozen source choice was `fp16_cuda`.

- `fp32`: RUNNABLE_SOURCE, AP 0.16692443156807332, Brier 0.1482383151220867, flips 0.0, bytes 43825.
- `weight_int8_fakequant`: RUNNABLE_SOURCE, AP 0.16713395434846992, Brier 0.14863168113365155, flips 0.00016933653943848004, bytes 44349.
- `weight_int4_fakequant`: RUNNABLE_SOURCE, AP 0.15543222443993268, Brier 0.14415751824249054, flips 0.0034205980966572967, bytes 44349.
- `unstructured_prune_50`: RUNNABLE_SOURCE, AP 0.113747091775528, Brier 0.251935387669272, flips 0.011176211602939683, bytes 44349.
- `structured_prune_25`: RUNNABLE_SOURCE, AP 0.1444787397049021, Brier 0.16928087595097546, flips 0.005351034646255969, bytes 44325.
- `clustered_weight_8bit`: RUNNABLE_SOURCE, AP 0.16723166903275413, Brier 0.14830988205485132, flips 0.00023707115521387205, bytes 44349.
- `int8_plus_unstructured_prune_50`: RUNNABLE_SOURCE, AP 0.11395396851271936, Brier 0.2526266708128198, flips 0.011311680834490466, bytes 44597.
- `fp16_cuda`: RUNNABLE_SOURCE, AP 0.16671412173365313, Brier 0.14823899443036417, flips 3.386730788769601e-05, bytes 23317.
- `dynamic_int8_cpu`: NOT_SUPPORTED, AP NA, Brier NA, flips NA, bytes NA.
