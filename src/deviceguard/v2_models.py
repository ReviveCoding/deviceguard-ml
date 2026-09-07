"""GPU adapters for the v2 advanced tabular and temporal graph models."""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import tabm
import torch
from rtdl_revisiting_models import FTTransformer
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ModelKind = Literal["tabm", "tabm-mini", "ft-transformer"]


@dataclass(frozen=True)
class AdvancedConfig:
    kind: ModelKind
    feature_count: int
    ensemble_members: int = 1
    d_block: int = 128
    n_blocks: int = 2
    dropout: float = 0.1
    seed: int = 20260907


@dataclass
class AdvancedAdapter:
    name: str
    config: AdvancedConfig
    model: nn.Module
    mean: np.ndarray
    scale: np.ndarray
    fit_seconds: float
    peak_vram_bytes: int
    best_validation_ap: float
    inference_seconds: float = 0.0

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.model.parameters())

    def score(self, x: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        device = next(self.model.parameters()).device
        normalized = ((x - self.mean) / self.scale).astype(np.float32)
        outputs: list[np.ndarray] = []
        self.model.eval()
        with torch.inference_mode():
            for offset in range(0, len(normalized), batch_size):
                batch = torch.from_numpy(normalized[offset : offset + batch_size]).to(device)
                logits = _forward(self.model, self.config.kind, batch)
                if logits.ndim == 2:
                    probability = torch.sigmoid(logits).mean(dim=1)
                else:
                    probability = torch.sigmoid(logits)
                outputs.append(probability.float().cpu().numpy())
        return np.concatenate(outputs)

    def benchmark(self, x: np.ndarray, repeats: int = 5) -> float:
        device = next(self.model.parameters()).device
        self.score(x[: min(len(x), 8192)])
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings: list[float] = []
        for _ in range(repeats):
            started = time.perf_counter()
            self.score(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)
        self.inference_seconds = float(np.median(timings))
        return self.inference_seconds

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "name": self.name,
                "config": asdict(self.config),
                "state_dict": self.model.state_dict(),
                "mean": self.mean,
                "scale": self.scale,
                "fit_seconds": self.fit_seconds,
                "peak_vram_bytes": self.peak_vram_bytes,
                "best_validation_ap": self.best_validation_ap,
                "inference_seconds": self.inference_seconds,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> AdvancedAdapter:
        payload = torch.load(path, map_location=device, weights_only=False)
        config = AdvancedConfig(**payload["config"])
        model = _make_model(config).to(device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return cls(
            payload["name"],
            config,
            model,
            payload["mean"],
            payload["scale"],
            payload["fit_seconds"],
            payload["peak_vram_bytes"],
            payload["best_validation_ap"],
            payload.get("inference_seconds", 0.0),
        )


def _make_model(config: AdvancedConfig) -> nn.Module:
    if config.kind in {"tabm", "tabm-mini"}:
        return tabm.TabM.make(
            n_num_features=config.feature_count,
            cat_cardinalities=[],
            d_out=1,
            k=config.ensemble_members,
            arch_type=config.kind,
            n_blocks=config.n_blocks,
            d_block=config.d_block,
            dropout=config.dropout,
        )
    if config.kind == "ft-transformer":
        heads = 8 if config.d_block % 8 == 0 else 4
        return FTTransformer(
            n_cont_features=config.feature_count,
            cat_cardinalities=[],
            d_out=1,
            n_blocks=config.n_blocks,
            d_block=config.d_block,
            attention_n_heads=heads,
            attention_dropout=config.dropout,
            ffn_d_hidden_multiplier=4 / 3,
            ffn_dropout=config.dropout,
            residual_dropout=0.0,
        )
    raise ValueError(f"Unsupported model kind: {config.kind}")


def _forward(model: nn.Module, kind: ModelKind, x: torch.Tensor) -> torch.Tensor:
    if kind in {"tabm", "tabm-mini"}:
        return model(x).squeeze(-1)
    return model(x, None).squeeze(-1)


def fit_advanced_cuda(
    name: str,
    config: AdvancedConfig,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    *,
    epochs: int = 14,
    patience: int = 4,
    batch_size: int = 2048,
    soft_targets: np.ndarray | None = None,
    distillation_alpha: float = 0.4,
    temperature: float = 2.0,
) -> AdvancedAdapter:
    """Train a pinned official architecture, using independent TabM member loss."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for v2 advanced neural models")
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    mean = x_train.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x_train.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    train_x = ((x_train - mean) / scale).astype(np.float32)
    tensors: list[torch.Tensor] = [
        torch.from_numpy(train_x),
        torch.from_numpy(y_train.astype(np.float32)),
    ]
    if soft_targets is not None:
        tensors.append(torch.from_numpy(soft_targets.astype(np.float32)))
    loader = DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=True)
    model = _make_model(config).cuda()
    negative, positive = np.bincount(y_train.astype(np.int64), minlength=2)
    pos_weight = torch.tensor(float(negative / max(positive, 1)), device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    use_bf16 = torch.cuda.is_bf16_supported()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    best_ap = -np.inf
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    for _ in range(epochs):
        model.train()
        for batch in loader:
            batch_x = batch[0].cuda(non_blocking=True)
            batch_y = batch[1].cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = _forward(model, config.kind, batch_x)
                expanded_y = batch_y[:, None].expand_as(logits) if logits.ndim == 2 else batch_y
                supervised = nn.functional.binary_cross_entropy_with_logits(
                    logits, expanded_y, pos_weight=pos_weight
                )
                if soft_targets is None:
                    loss = supervised
                else:
                    batch_soft = batch[2].cuda(non_blocking=True)
                    expanded_soft = (
                        batch_soft[:, None].expand_as(logits) if logits.ndim == 2 else batch_soft
                    )
                    distill = (
                        nn.functional.binary_cross_entropy_with_logits(
                            logits / temperature,
                            expanded_soft.clamp(1e-5, 1 - 1e-5),
                        )
                        * temperature**2
                    )
                    loss = (1 - distillation_alpha) * supervised + distillation_alpha * distill
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
        temporary = AdvancedAdapter(name, config, model, mean, scale, 0, 0, 0)
        validation_score = temporary.score(x_validation)
        validation_ap = float(average_precision_score(y_validation, validation_score))
        if validation_ap > best_ap + 1e-5:
            best_ap = validation_ap
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - started
    peak = int(torch.cuda.max_memory_allocated())
    if best_state is None:
        raise RuntimeError("Advanced model training produced no checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    return AdvancedAdapter(name, config, model, mean, scale, fit_seconds, peak, best_ap)


class BipartiteGraphSAGE(nn.Module):
    """Compact static GraphSAGE teacher over the FIT-only bipartite graph."""

    def __init__(self, customers: int, terminals: int, features: int, width: int = 32) -> None:
        super().__init__()
        self.customer = nn.Embedding(customers, width)
        self.terminal = nn.Embedding(terminals, width)
        self.edge = nn.Sequential(
            nn.Linear(width * 4 + features, 96),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(96, 1),
        )

    def forward(
        self,
        customer: torch.Tensor,
        terminal: torch.Tensor,
        customer_neighbor: torch.Tensor,
        terminal_neighbor: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        joined = torch.cat(
            [
                self.customer(customer),
                self.terminal(terminal),
                customer_neighbor[customer],
                terminal_neighbor[terminal],
                x,
            ],
            dim=1,
        )
        return self.edge(joined).squeeze(-1)


@dataclass
class GraphAdapter:
    model: BipartiteGraphSAGE
    customer_neighbor: torch.Tensor
    terminal_neighbor: torch.Tensor
    mean: np.ndarray
    scale: np.ndarray
    fit_seconds: float
    peak_vram_bytes: int
    inference_seconds: float = 0.0

    def score(
        self, customers: np.ndarray, terminals: np.ndarray, x: np.ndarray, batch_size: int = 8192
    ) -> np.ndarray:
        device = next(self.model.parameters()).device
        normalized = ((x - self.mean) / self.scale).astype(np.float32)
        result: list[np.ndarray] = []
        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(x), batch_size):
                stop = start + batch_size
                logits = self.model(
                    torch.from_numpy(customers[start:stop].astype(np.int64)).to(device),
                    torch.from_numpy(terminals[start:stop].astype(np.int64)).to(device),
                    self.customer_neighbor,
                    self.terminal_neighbor,
                    torch.from_numpy(normalized[start:stop]).to(device),
                )
                result.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(result)


def fit_graphsage_cuda(
    customers: np.ndarray,
    terminals: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    customer_count: int,
    terminal_count: int,
    seed: int = 20260907,
) -> GraphAdapter:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the graph extension")
    torch.manual_seed(seed)
    device = torch.device("cuda")
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    normalized = ((x - mean) / scale).astype(np.float32)
    model = BipartiteGraphSAGE(customer_count, terminal_count, x.shape[1]).to(device)
    c = torch.from_numpy(customers.astype(np.int64)).to(device)
    t = torch.from_numpy(terminals.astype(np.int64)).to(device)

    def aggregate_fit_neighbors() -> tuple[torch.Tensor, torch.Tensor]:
        """Recompute the one-hop FIT graph from the current learned embeddings."""
        customer_sum = torch.zeros(customer_count, 32, device=device)
        terminal_sum = torch.zeros(terminal_count, 32, device=device)
        customer_sum.index_add_(0, c, model.terminal(t))
        terminal_sum.index_add_(0, t, model.customer(c))
        customer_degree = torch.bincount(c, minlength=customer_count).clamp_min(1)[:, None]
        terminal_degree = torch.bincount(t, minlength=terminal_count).clamp_min(1)[:, None]
        return customer_sum / customer_degree, terminal_sum / terminal_degree

    # Only FIT adjacency contributes to aggregation; later rows are never added.
    with torch.no_grad():
        customer_neighbor, terminal_neighbor = aggregate_fit_neighbors()
    dataset = TensorDataset(
        torch.from_numpy(customers.astype(np.int64)),
        torch.from_numpy(terminals.astype(np.int64)),
        torch.from_numpy(normalized),
        torch.from_numpy(y.astype(np.float32)),
    )
    loader = DataLoader(dataset, batch_size=2048, shuffle=True)
    negative, positive = np.bincount(y.astype(np.int64), minlength=2)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(float(negative / max(positive, 1)), device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model.train()
    for _ in range(8):
        with torch.no_grad():
            customer_neighbor, terminal_neighbor = aggregate_fit_neighbors()
        for batch_c, batch_t, batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                batch_c.to(device),
                batch_t.to(device),
                customer_neighbor,
                terminal_neighbor,
                batch_x.to(device),
            )
            loss = loss_fn(logits, batch_y.to(device))
            loss.backward()
            optimizer.step()
    torch.cuda.synchronize()
    with torch.no_grad():
        customer_neighbor, terminal_neighbor = aggregate_fit_neighbors()
    return GraphAdapter(
        model.eval(),
        customer_neighbor.detach(),
        terminal_neighbor.detach(),
        mean,
        scale,
        time.perf_counter() - started,
        int(torch.cuda.max_memory_allocated()),
    )


@dataclass(frozen=True)
class TabRConfig:
    """Bounded official-implementation configuration for the offline teacher."""

    feature_count: int
    checkout: str
    revision: str
    d_main: int = 64
    context_size: int = 32
    retrieval_rows: int = 12_000
    seed: int = 20260987


def _load_official_tabr_class(checkout: Path) -> type[nn.Module]:
    source = checkout / "bin/tabr.py"
    if not source.is_file():
        raise RuntimeError(f"Official TabR source absent at {source}")
    os.environ.setdefault("PROJECT_DIR", str(checkout))
    checkout_string = str(checkout)
    if checkout_string not in sys.path:
        sys.path.insert(0, checkout_string)
    specification = importlib.util.spec_from_file_location("deviceguard_official_tabr", source)
    if specification is None or specification.loader is None:
        raise RuntimeError("Could not load the pinned official TabR module")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module.Model


def _make_tabr_model(config: TabRConfig) -> nn.Module:
    model_class = _load_official_tabr_class(Path(config.checkout))
    return model_class(
        n_num_features=config.feature_count,
        n_bin_features=0,
        cat_cardinalities=[],
        n_classes=2,
        num_embeddings=None,
        d_main=config.d_main,
        d_multiplier=2.0,
        encoder_n_blocks=1,
        predictor_n_blocks=1,
        mixer_normalization=True,
        context_dropout=0.1,
        dropout0=0.1,
        dropout1="dropout0",
        normalization="LayerNorm",
        activation="ReLU",
        memory_efficient=False,
        candidate_encoding_batch_size=None,
    )


@dataclass
class TabRAdapter:
    """Adapter around the pinned official TabR model and its retrieval memory."""

    model: nn.Module
    config: TabRConfig
    mean: np.ndarray
    scale: np.ndarray
    candidate_x: np.ndarray
    candidate_y: np.ndarray
    fit_seconds: float
    peak_vram_bytes: int
    best_validation_ap: float
    inference_seconds: float = 0.0

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.model.parameters())

    @property
    def retrieval_memory_bytes(self) -> int:
        return int(self.candidate_x.nbytes + self.candidate_y.nbytes)

    def score(self, x: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        device = next(self.model.parameters()).device
        normalized = ((x - self.mean) / self.scale).astype(np.float32)
        candidates = torch.from_numpy(self.candidate_x).to(device)
        candidate_y = torch.from_numpy(self.candidate_y.astype(np.int64)).to(device)
        outputs: list[np.ndarray] = []
        self.model.eval()
        with torch.inference_mode():
            for offset in range(0, len(normalized), batch_size):
                batch = torch.from_numpy(normalized[offset : offset + batch_size]).to(device)
                logits = self.model(
                    x_={"num": batch},
                    y=None,
                    candidate_x_={"num": candidates},
                    candidate_y=candidate_y,
                    context_size=configured_context(self.config, len(candidate_y)),
                    is_train=False,
                )
                outputs.append(torch.sigmoid(logits.squeeze(-1)).cpu().numpy())
        return np.concatenate(outputs)

    def benchmark(self, x: np.ndarray, repeats: int = 3) -> float:
        self.score(x[: min(len(x), 4096)])
        torch.cuda.synchronize()
        timings: list[float] = []
        for _ in range(repeats):
            started = time.perf_counter()
            self.score(x)
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)
        self.inference_seconds = float(np.median(timings))
        return self.inference_seconds

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(self.config),
                "state_dict": self.model.state_dict(),
                "mean": self.mean,
                "scale": self.scale,
                "candidate_x": self.candidate_x,
                "candidate_y": self.candidate_y,
                "fit_seconds": self.fit_seconds,
                "peak_vram_bytes": self.peak_vram_bytes,
                "best_validation_ap": self.best_validation_ap,
                "inference_seconds": self.inference_seconds,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> TabRAdapter:
        payload = torch.load(path, map_location=device, weights_only=False)
        config = TabRConfig(**payload["config"])
        model = _make_tabr_model(config).to(device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return cls(
            model=model,
            config=config,
            mean=payload["mean"],
            scale=payload["scale"],
            candidate_x=payload["candidate_x"],
            candidate_y=payload["candidate_y"],
            fit_seconds=payload["fit_seconds"],
            peak_vram_bytes=payload["peak_vram_bytes"],
            best_validation_ap=payload["best_validation_ap"],
            inference_seconds=payload.get("inference_seconds", 0.0),
        )


def configured_context(config: TabRConfig, candidate_count: int) -> int:
    if candidate_count < 2:
        raise ValueError("TabR retrieval memory requires at least two candidates")
    return min(config.context_size, candidate_count - 1)


def fit_tabr_cuda(
    config: TabRConfig,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    *,
    epochs: int = 4,
    patience: int = 2,
    batch_size: int = 2048,
) -> TabRAdapter:
    """Train the pinned official TabR class with a frozen bounded memory sample."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the official TabR experiment")
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    mean = x_train.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x_train.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    normalized = ((x_train - mean) / scale).astype(np.float32)
    if len(normalized) > config.retrieval_rows:
        # Fixed, time-order-spanning sample chosen without labels or outcomes.
        sample = np.linspace(0, len(normalized) - 1, config.retrieval_rows, dtype=np.int64)
        normalized = normalized[sample]
        sampled_y = y_train[sample]
    else:
        sampled_y = y_train
    candidate_x = torch.from_numpy(normalized).cuda()
    candidate_y = torch.from_numpy(sampled_y.astype(np.int64)).cuda()
    model = _make_tabr_model(config).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    negative, positive = np.bincount(sampled_y.astype(np.int64), minlength=2)
    positive_weight = torch.tensor(float(negative / max(positive, 1)), device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(config.seed)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    best_ap = -np.inf
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(candidate_y), generator=generator, device="cuda")
        for batch_indices in order.split(batch_size):  # type: ignore[no-untyped-call]
            keep = torch.ones(len(candidate_y), dtype=torch.bool, device="cuda")
            keep[batch_indices] = False
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                x_={"num": candidate_x[batch_indices]},
                y=candidate_y[batch_indices],
                candidate_x_={"num": candidate_x[keep]},
                candidate_y=candidate_y[keep],
                context_size=configured_context(config, int(keep.sum())),
                is_train=True,
            )
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits.squeeze(-1),
                candidate_y[batch_indices].float(),
                pos_weight=positive_weight,
            )
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
        temporary = TabRAdapter(
            model=model,
            config=config,
            mean=mean,
            scale=scale,
            candidate_x=normalized,
            candidate_y=sampled_y.astype(np.int64),
            fit_seconds=0.0,
            peak_vram_bytes=0,
            best_validation_ap=0.0,
        )
        validation_score = temporary.score(x_validation)
        validation_ap = float(average_precision_score(y_validation, validation_score))
        if validation_ap > best_ap + 1e-5:
            best_ap = validation_ap
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - started
    peak = int(torch.cuda.max_memory_allocated())
    if best_state is None:
        raise RuntimeError("TabR training produced no checkpoint")
    model.load_state_dict(best_state)
    return TabRAdapter(
        model=model.eval(),
        config=config,
        mean=mean,
        scale=scale,
        candidate_x=normalized,
        candidate_y=sampled_y.astype(np.int64),
        fit_seconds=fit_seconds,
        peak_vram_bytes=peak,
        best_validation_ap=best_ap,
    )
