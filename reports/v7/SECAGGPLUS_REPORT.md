# SecAgg+ report

Actual Flower Simulation Engine execution completed setup, key sharing, masked vector
collection, unmasking, and aggregation. The five-client qualification recovered
`[3.0000000000000004, 6.000000000000001]` against `[3.0, 6.0]` with maximum absolute
error 8.88e-16. All four matched DeviceGuard secure runs
completed five rounds with zero failures.

Frozen DeviceGuard settings: 20 synthetic partitions, 15 shares, reconstruction threshold
11, dropout tolerance 3, clipping range 8, quantization range 4,194,304, modulus
4,294,967,296. SecAgg+ does not itself provide epsilon.
