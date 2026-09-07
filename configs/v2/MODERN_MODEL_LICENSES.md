# Modern Model License and Dependency Ledger

| Model | Official project | Pin | License | Distribution boundary |
|---|---|---|---|---|
| TabM / TabM-mini | https://github.com/yandex-research/tabm | PyPI `tabm==0.0.3`, wheel SHA-256 `6cabed3cb436fef5e8a45f46097fd745f51b3e16be16d555b9af16cffda7f944` | Apache-2.0 | Package dependency; source not vendored |
| FT-Transformer | https://github.com/yandex-research/rtdl-revisiting-models | PyPI `rtdl-revisiting-models==0.0.2`, wheel SHA-256 `12c9cc1fc7a950cececd977ed810ec336fb8354cab96cd858855ce8e8cbe6e0a` | Apache-2.0 | Package dependency; source not vendored |
| TabR | https://github.com/yandex-research/tabular-dl-tabr | `17baa9082506f8e7a0f8d11bb1e08212926a1507` | MIT | Pinned runtime checkout; source not vendored |
| TabPFN-3 | https://github.com/PriorLabs/TabPFN | not installed | code: Prior Labs modified Apache terms; weights: TabPFN-3 non-commercial license | Explicit acceptance/token absent; benchmark blocked |

The repository remains GPL-3.0-only. Package dependencies and the isolated TabR checkout are not copied into the repository. TabPFN-3 weight access is not automated.

## TabR isolated runtime boundary

The official checkout documents `faiss-gpu=1.7.2`, `delu==0.0.15`,
`loguru=0.6.0`, and `tensorboard=2.12.0`. The active CUDA 13 runtime used the
installed `faiss-gpu-cu12==1.14.1.post1` compatibility build because the old
Conda CUDA build is not compatible with the qualified environment. A CUDA
`GpuIndexFlatL2` smoke and the official model-class run both passed on one
physical GPU. `delu`, `loguru`, and `tensorboard` retain the checkout's pins and
are runtime-only dependencies; no TabR source or weight is distributed here.

This compatibility substitution is explicitly part of the measured benchmark
boundary and is not represented as an exact reproduction of the paper's 2023
environment.
