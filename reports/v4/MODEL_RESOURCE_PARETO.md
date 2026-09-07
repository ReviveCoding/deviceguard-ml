# Model Resource Pareto

| Model | Fit seconds | Peak VRAM | Artifact MiB | Inference rows/s | Path qualification |
|---|---:|---:|---:|---:|---|
| XGBoost (FULL) | 12.19 | 0.57 GiB | 9.804 | 120827 | xgboost_cuda_booster_dmatrix_transfer_inclusive;native_cuda_resident_timing_blocked_missing_cupy |
| CatBoost (FULL) | 17.46 | 13.89 GiB | 4.883 | 857266 | catboost_default_prediction_device_unverified |
| FT-Transformer (EDGE) | 60.65 | 0.66 GiB | 1.040 | 301316 | torch_cuda |
| TabM-mini (EDGE) | 39.32 | 0.44 GiB | 0.318 | 915355 | torch_cuda |
| TabM (EDGE) | 44.14 | 0.76 GiB | 0.458 | 204412 | torch_cuda |
| Logistic (MIN) | 3.21 | n/a | 0.001 | 43116799 | sklearn_cpu |
| Rules (MIN) | 0.00 | n/a | 0.000 | 72081590 | numpy_cpu |

XGBoost timing includes DMatrix transfer and is not native CUDA-resident throughput because CuPy was absent. CatBoost prediction-device locality was not verified. PyTorch neural timings are CUDA timings. These Linux measurements are not Apple-device latency.
