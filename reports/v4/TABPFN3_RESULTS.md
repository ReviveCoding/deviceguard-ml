# TabPFN-3 Results

Status: **BLOCKED_EXTERNAL_LICENSE_ACCEPTANCE**. Evaluated: `false`.

Official `tabpfn` 8.5.0 was installed only in `envs/tabpfn-v4`. The cached Prior Labs API token passed validity checking, but the official API returned `weight_license_accepted=False` for TabPFN-3. Consequently no checkpoint was downloaded and no IEEE prediction or metric was generated.

The pre-outcome handoff freezes the supported 14-feature IEEE_EDGE contract, all development roles, an unlabeled LOCKED_FUTURE matrix, environment hash, intended CUDA/low-memory configuration, and `ignore_pretraining_limits=False`. Installed documentation says TabPFN-3 supports envelopes including 1,000,000x200; IEEE_FULL at 432 features and 295k FIT rows was not forced through. The weights are documented as non-commercial, so commercial deployability is not established even if access is later accepted.
