# Privacy contract

The model artifact itself supplies no differential privacy or secure aggregation. Formal
V7 DP applies only to five full-population releases over 20 synthetic partitions with
uniform FedAvg, norm-1 client clipping, Gaussian noise, no amplification, add/remove-one
neighboring, and delta 1e-5. SecAgg+ does not provide epsilon. Deployment with different
sampling, weighting, rounds, clipping, or population requires a new accountant analysis.
