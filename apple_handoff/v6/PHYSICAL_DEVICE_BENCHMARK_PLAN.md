# Physical Device Benchmark Plan

Currently `BLOCKED_EXTERNAL`. On named physical Mac/iPhone hardware, measure cold model load; warm batch-1 p50/p95/p99; separate throughput; process/model memory; thermal behavior over repeated inference; package size; and source/Core ML prediction parity. Run `CPU_ONLY`, `CPU_AND_GPU`, and `ALL` / Neural-Engine-eligible paths independently. Record OS, chip, device, power/thermal state, repetitions, warm-up, and compute-unit configuration. Never translate current host surrogates into these measurements.
