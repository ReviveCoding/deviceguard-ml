# DeviceGuard-ML Repository Instructions

## Workspace

Windows Git/source/report repository:

C:\Users\bjw-0\Downloads\deviceguard-ml

WSL repository path:

/mnt/c/Users/bjw-0/Downloads/deviceguard-ml

WSL-native large scientific runtime:

/home/bjw-0/.local/share/deviceguard-ml-runtime

Keep source, configs, compact evidence, figures, documentation and final
reports in the Git repository.

Keep large raw/staged/curated data, virtual environments, model caches and
temporary experiment data under the WSL-native runtime root.

## GPU-first execution

Detected physical CUDA GPU count at bootstrap:

1

GPU inventory:

0, NVIDIA GeForce RTX 4090 Laptop GPU, 16376, 610.62

Re-qualify CUDA and framework GPU support during E00.

For every scientifically relevant model family with a supported GPU backend,
use and qualify the GPU path.

Never silently replace a failed GPU experiment with CPU and describe it as
equivalent.

If one physical GPU is available:

- one VRAM-heavy independent training/tuning process at a time;
- maximize intra-model CUDA parallelism through batching, kernels,
  Tensor Cores and AMP when valid;
- overlap CPU preprocessing, Spark/Ray CPU work, statistics and reporting
  where safe.

If multiple physical GPUs are available:

- at most one heavy worker per GPU by default;
- isolate with CUDA_VISIBLE_DEVICES or framework resource controls;
- never oversubscribe VRAM.

XGBoost:
prefer device="cuda", tree_method="hist" when supported.

CatBoost:
use task_type="GPU" with explicit devices.

PyTorch:
require torch.cuda.is_available().
Use BF16 only if torch.cuda.is_bf16_supported().
Otherwise use an appropriate supported precision.

CPU worker budget from bootstrap:

24

## GPU stability gates

The scientific model-selection protocol is unchanged by these execution gates.
Never run multiple heavy GPU frameworks concurrently:
`MAX_HEAVY_GPU_JOBS = 1`.

Use a separate, short-lived heavy GPU process for XGBoost, CatBoost, PyTorch
neural models, and TabPFN whenever feasible. Let each process exit and verify
GPU idle before starting the next framework. Do not run synthetic mixed-framework
GPU stress tests.

Before each new heavy GPU process, run `nvidia-smi`. Require exactly one physical
GPU, no unexpected compute process, and sufficient free VRAM. After it exits,
run `nvidia-smi` again. Require that the intended process is gone, VRAM has
returned to idle, and no unexpected `python` or `python3.11` process remains.
For an unexpected process, identify its PID, executable, command line, working
directory, and parent. Resolve it before starting another heavy GPU job.

When practical from WSL, query Windows System events after each major GPU
phase against the clean baseline established after the NVIDIA driver update.
If a new `nvlddmkm` Event ID 13 Graphics FECS Exception appears, stop all
further heavy GPU work even if the process exited successfully. Record the
protocol phase, model/job, PID, command, start/end times, CUDA/framework
versions, and latest scientific artifacts; mark the phase
`BLOCKED_GPU_STABILITY`.

Use only the WSL runtime environment `envs/tabpfn-v4` for TabPFN. Recheck
official token validity, weight-license acceptance, checkpoint existence/hash,
and current authorization without exposing credentials. Ensure its
`python3.11` GPU process exits before any other heavy GPU job begins.

## Scientific integrity

Do not fabricate or imply:

- Apple proprietary data
- Apple internal fraud architecture
- production Apple Pay/Wallet impact
- physical Apple-device latency without measurement
- Core ML runtime execution from conversion alone
- GPU use without CUDA evidence
- multi-GPU scaling without physical measurement
- authentic chargeback delay where delays are imposed synthetically
- formal user-level DP where dataset identity semantics do not support it

Negative results are valid evidence.

Do not tune against locked evidence.

Every headline numerical claim must trace to validated canonical artifacts.

## External blockers

Kaggle authentication/rule acceptance and physical Mac/iPhone availability may
remain explicitly blocked without stopping independent experiments.
