# Physical-device benchmark plan

On an explicitly identified Apple device, warm up 100 predictions and measure at least
1,000 single-row and batched predictions using `.all`, `.cpuOnly`, and available compute-unit
settings. Record p50/p95/p99 latency, throughput, peak memory, energy instrumentation,
thermal state, OS/app build, numerical parity, and failure logs. Run airplane-mode and
background/foreground checks. Until executed, physical-device and Neural Engine status stay
`BLOCKED_EXTERNAL`.
