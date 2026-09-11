# Host Resource Report

> Evidence: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`. Host timings are `HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME`. No Apple production, Core ML runtime, physical-device, Neural Engine, real-user FL, or currency/loss claim.

Every value below is `HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME`; it is not an iPhone, Mac, Neural Engine, energy, or production measurement.

- `logistic_regression` / `CPU`: p50 0.0550 ms, p95 0.1935 ms, p99 0.5410 ms, throughput 7181542.6 rows/s.
- `xgboost_edge` / `CPU`: p50 0.5204 ms, p95 0.7567 ms, p99 0.8420 ms, throughput 133103.0 rows/s.
- `compact_mlp_plain` / `CPU`: p50 0.0212 ms, p95 0.0263 ms, p99 0.0436 ms, throughput 709158.6 rows/s.
- `compact_mlp_plain` / `CUDA_HOST_SURROGATE`: p50 0.1450 ms, p95 0.4613 ms, p99 1.0360 ms, throughput 176004.1 rows/s.
- `compact_mlp_distilled` / `CPU`: p50 0.0205 ms, p95 0.0231 ms, p99 0.0425 ms, throughput 1554479.3 rows/s.
- `compact_mlp_distilled` / `CUDA_HOST_SURROGATE`: p50 0.1642 ms, p95 0.2893 ms, p99 0.3845 ms, throughput 10770331.1 rows/s.

The frozen deployment model measured CPU p50 0.0205 ms and CUDA-host p50 0.1642 ms on this host. Workloads and dispatch overhead differ, so the two values are not device forecasts.
