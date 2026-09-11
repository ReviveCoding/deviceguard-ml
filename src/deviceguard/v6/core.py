"""Outcome-independent primitives for DeviceGuard V6."""

from __future__ import annotations

import copy
import hashlib
import io
import math
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import nn

EVIDENCE_CLASS = "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT"
HOST_LABEL = "HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME"
SEED = 20260910


class CompactMLP(nn.Module):
    """Small batch-1-friendly binary classifier."""

    def __init__(self, features: int = 14, hidden: tuple[int, int] = (64, 32)) -> None:
        super().__init__()
        self.hidden = hidden
        self.network = nn.Sequential(
            nn.Linear(features, hidden[0]),
            nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Linear(hidden[1], 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


class CompactAutoencoder(nn.Module):
    """Frozen compact novelty autoencoder."""

    def __init__(self, features: int = 14) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(features, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU(),
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, features),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_calibration_error(labels: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    y = np.asarray(labels, dtype=np.int8)
    p = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    ids = np.minimum((p * bins).astype(int), bins - 1)
    value = 0.0
    for index in range(bins):
        mask = ids == index
        if mask.any():
            value += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(value)


def stable_budget(
    scores: np.ndarray, fraction: float, eligible: np.ndarray | None = None
) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    permitted = np.ones(len(values), dtype=bool) if eligible is None else np.asarray(eligible, bool)
    indices = np.flatnonzero(permitted)
    count = min(len(indices), max(1, math.floor(fraction * len(values))))
    order = np.lexsort((indices, -values[indices]))
    selected = np.zeros(len(values), dtype=bool)
    selected[indices[order[:count]]] = True
    return selected


def metric_summary(labels: np.ndarray, scores: np.ndarray, decision: np.ndarray) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int8)
    p = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    chosen = np.asarray(decision, dtype=bool)
    fraud = y == 1
    legitimate = ~fraud
    return {
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "fraud_capture": float(chosen[fraud].mean()),
        "legitimate_friction": float(chosen[legitimate].mean()),
        "review_precision": float(y[chosen].mean()) if chosen.any() else None,
        "queue_size": int(chosen.sum()),
        "fraud_count": int(fraud.sum()),
        "legitimate_count": int(legitimate.sum()),
    }


def standardize_fit(x_fit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(x_fit.mean(axis=0), dtype=np.float32)
    std = np.asarray(x_fit.std(axis=0), dtype=np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def standardized(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.nan_to_num((np.asarray(x, dtype=np.float32) - mean) / std, copy=False)


def train_mlp(
    x: np.ndarray,
    y: np.ndarray,
    hidden: tuple[int, int],
    epochs: int,
    *,
    teacher: np.ndarray | None = None,
    distillation_weight: float = 0.35,
    device: str = "cuda",
) -> tuple[CompactMLP, dict[str, Any]]:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA required by frozen V6 protocol")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = CompactMLP(x.shape[1], hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    positives = max(1, int(np.asarray(y).sum()))
    pos_weight = torch.tensor((len(y) - positives) / positives, device=device)
    hard_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    generator = torch.Generator().manual_seed(SEED + 1)
    batch_size = 4096
    started = time.perf_counter()
    updates = 0
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(y), generator=generator).numpy()
        for begin in range(0, len(order), batch_size):
            idx = order[begin : begin + batch_size]
            xb = torch.from_numpy(x[idx]).to(device)
            yb = torch.from_numpy(np.asarray(y[idx], dtype=np.float32)).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = hard_loss(logits, yb)
            if teacher is not None:
                soft = torch.from_numpy(np.asarray(teacher[idx], dtype=np.float32)).to(device)
                soft_loss = nn.functional.binary_cross_entropy_with_logits(logits / 2.0, soft)
                loss = (1.0 - distillation_weight) * loss + distillation_weight * 4.0 * soft_loss
            loss.backward()
            optimizer.step()
            updates += 1
    peak = int(torch.cuda.max_memory_allocated()) if device == "cuda" else None
    model.eval()
    return model, {
        "epochs": epochs,
        "updates": updates,
        "seconds": time.perf_counter() - started,
        "peak_cuda_allocation_bytes": peak,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }


def predict_mlp(
    model: nn.Module, x: np.ndarray, device: str = "cuda", batch: int = 16384
) -> np.ndarray:
    model = model.to(device).eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for begin in range(0, len(x), batch):
            logits = model(torch.from_numpy(x[begin : begin + batch]).to(device))
            chunks.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(chunks)


def serialize_state(model: nn.Module, path: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "metadata": metadata}, path)
    return {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def quantized_clone(model: CompactMLP, bits: int) -> CompactMLP:
    clone = copy.deepcopy(model).cpu()
    levels = (2 ** (bits - 1)) - 1
    with torch.no_grad():
        for parameter in clone.parameters():
            if parameter.ndim < 2:
                continue
            scale = parameter.abs().max() / max(levels, 1)
            if float(scale) > 0:
                parameter.copy_(torch.round(parameter / scale).clamp(-levels, levels) * scale)
    return clone


def pruned_clone(model: CompactMLP, fraction: float, structured: bool = False) -> CompactMLP:
    clone = copy.deepcopy(model).cpu()
    with torch.no_grad():
        for parameter in clone.parameters():
            if parameter.ndim != 2:
                continue
            if structured:
                count = math.floor(parameter.shape[0] * fraction)
                norms = parameter.abs().sum(dim=1)
                parameter[torch.argsort(norms)[:count], :] = 0
            else:
                count = math.floor(parameter.numel() * fraction)
                flat = parameter.view(-1)
                flat[torch.argsort(flat.abs())[:count]] = 0
    return clone


def clustered_clone(model: CompactMLP, clusters: int = 256) -> CompactMLP:
    clone = copy.deepcopy(model).cpu()
    with torch.no_grad():
        for parameter in clone.parameters():
            if parameter.ndim < 2:
                continue
            low, high = float(parameter.min()), float(parameter.max())
            if high > low:
                palette = torch.linspace(low, high, clusters)
                ids = torch.round((parameter - low) / (high - low) * (clusters - 1)).long()
                parameter.copy_(palette[ids])
    return clone


def correlation_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    return {
        "score_correlation": float(np.corrcoef(reference, candidate)[0, 1]),
        "ranking_correlation": float(np.corrcoef(rankdata(reference), rankdata(candidate))[0, 1]),
    }


def state_bytes(model: nn.Module) -> int:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return len(buffer.getvalue())


def block_bootstrap(
    labels: np.ndarray,
    scores: np.ndarray,
    times: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    replicates: int = 500,
    blocks: int = 24,
) -> dict[str, float | int]:
    order = np.argsort(times, kind="stable")
    parts = [part for part in np.array_split(order, blocks) if len(part)]
    rng = np.random.default_rng(SEED)
    values: list[float] = []
    for _ in range(replicates):
        sample = np.concatenate([parts[index] for index in rng.integers(0, len(parts), len(parts))])
        values.append(float(metric(labels[sample], scores[sample])))
    return {
        "replicates": len(values),
        "ci_low": float(np.quantile(values, 0.025)),
        "ci_high": float(np.quantile(values, 0.975)),
    }


def parameter_vector(model: nn.Module) -> np.ndarray:
    return np.concatenate([value.detach().cpu().numpy().ravel() for value in model.parameters()])


def load_parameter_vector(model: nn.Module, vector: np.ndarray) -> None:
    offset = 0
    with torch.no_grad():
        for parameter in model.parameters():
            count = parameter.numel()
            parameter.copy_(
                torch.from_numpy(vector[offset : offset + count].reshape(parameter.shape))
            )
            offset += count


def weighted_average(vectors: Iterable[tuple[np.ndarray, int]]) -> np.ndarray:
    rows = list(vectors)
    total = sum(weight for _, weight in rows)
    if not rows or total <= 0:
        raise ValueError("at least one positive-weight vector is required")
    result = np.zeros_like(rows[0][0], dtype=float)
    for vector, weight in rows:
        result += vector * (weight / total)
    return result
