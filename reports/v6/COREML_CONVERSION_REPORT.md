# Core ML Conversion Report

> Evidence: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`. Host timings are `HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME`. No Apple production, Core ML runtime, physical-device, Neural Engine, real-user FL, or currency/loss claim.

`COREML_CONVERSION_STATIC = AVAILABLE`.

`COREML_RUNTIME_EXECUTION = BLOCKED_EXTERNAL_MACOS_REQUIRED`.

`PHYSICAL_APPLE_DEVICE = BLOCKED_EXTERNAL`.

## Successful static artifacts

- `compact_mlp_fp16_ios15`: `/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v6-wallet/artifacts/v6/coreml/CompactMLP_FP16_iOS15.mlpackage`, 24983 bytes, SHA256 `af288652ee6f75c8c98128a8dcf21dc863685a419a3f4482a74582bd0c1ddd63`, mlProgram, iOS15/macOS12.
- `compact_mlp_fp32_ios15`: `/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v6-wallet/artifacts/v6/coreml/CompactMLP_FP32_iOS15.mlpackage`, 44607 bytes, SHA256 `5c46ca32d9facc1662ae3b27ee7c328f88819edde9b82a237409c91767235a9b`, mlProgram, iOS15/macOS12.
- `compact_mlp_joint_sparse_int8_ios18`: `/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v6-wallet/artifacts/v6/coreml/CompactMLP_Sparse_INT8_iOS18.mlpackage`, 13387 bytes, SHA256 `0c7965f35247e233ea1d091fbf1a5cd146351467514714763619e69c13cf43ce`, mlProgram, iOS18/macOS15.
- `compact_mlp_palettized_4bit_ios16`: `/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v6-wallet/artifacts/v6/coreml/CompactMLP_Palette4_iOS16.mlpackage`, 10221 bytes, SHA256 `e95482dffe946d550d5b0cf208e12b6a50c386fc10cd58c8ddcd60078889b666`, mlProgram, iOS16/macOS13.
- `compact_mlp_palettized_8bit_ios16`: `/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v6-wallet/artifacts/v6/coreml/CompactMLP_Palette8_iOS16.mlpackage`, 16592 bytes, SHA256 `f9e99f65d1e05867d05e25c68e1c516dee9322dc250924aa5f105c431e102ac3`, mlProgram, iOS16/macOS13.
- `compact_mlp_sparse_ios16`: `/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v6-wallet/artifacts/v6/coreml/CompactMLP_Sparse_iOS16.mlpackage`, 16277 bytes, SHA256 `b17a387c9c8c6d345a6dca6b206a0c2fb4f3d24d9c0ff3d7405fdab169e904a6`, mlProgram, iOS16/macOS13.
- `compact_mlp_weight_int4_ios18`: `/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v6-wallet/artifacts/v6/coreml/CompactMLP_INT4_iOS18.mlpackage`, 13411 bytes, SHA256 `086e8a820b3cf18318b050858002a10855505938468302083f5d1f69b2c2bcc4`, mlProgram, iOS18/macOS15.
- `compact_mlp_weight_int8_ios16`: `/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v6-wallet/artifacts/v6/coreml/CompactMLP_INT8_iOS16.mlpackage`, 15828 bytes, SHA256 `49b66ed00aa1bd0e488094bc24d66dfefa59175213faba9ce128c1e855e8960c`, mlProgram, iOS16/macOS13.
- `logistic_regression_official_sklearn`: `/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v6-wallet/artifacts/v6/coreml/LogisticEdge.mlmodel`, 1419 bytes, SHA256 `1e96db72f45d0ccb79e47b8e4274c0c9d92431bbe7a9e5504438a116d47dba22`, pipelineClassifier, converter_native_neuralnetwork.

The scientific XGBoost 3.2 UBJ failed in the official isolated XGBoost 1.4.2 converter; the exact failure is retained in the manifest. Linux static inspection is not Core ML runtime execution.
