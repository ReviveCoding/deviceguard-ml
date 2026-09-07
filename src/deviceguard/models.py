"""Strong supervised and anomaly model implementations."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from catboost import CatBoostClassifier
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier


@dataclass
class FitResult:
    name: str
    model: Any
    fit_seconds: float
    device: str
    details: dict[str, Any]


def fit_logistic(x: np.ndarray, y: np.ndarray, weighted: bool = True) -> FitResult:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.5,
            class_weight="balanced" if weighted else None,
            max_iter=1000,
            solver="lbfgs",
            random_state=20260907,
        ),
    )
    started = time.perf_counter()
    model.fit(x, y)
    return FitResult(
        "logistic_weighted" if weighted else "logistic_unweighted",
        model,
        time.perf_counter() - started,
        "CPU",
        {"class_weight": "balanced" if weighted else "none"},
    )


def fit_xgboost_cuda(x: np.ndarray, y: np.ndarray, seed: int = 20260907) -> FitResult:
    negative, positive = np.bincount(y.astype(np.int64), minlength=2)
    model = XGBClassifier(
        n_estimators=450,
        max_depth=6,
        learning_rate=0.055,
        subsample=0.85,
        colsample_bytree=0.9,
        min_child_weight=3,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        device="cuda",
        scale_pos_weight=float(negative / max(positive, 1)),
        random_state=seed,
        n_jobs=4,
    )
    started = time.perf_counter()
    model.fit(x, y, verbose=False)
    return FitResult(
        "xgboost_cuda",
        model,
        time.perf_counter() - started,
        "CUDA",
        {"device_parameter": model.get_params()["device"], "tree_method": "hist"},
    )


def fit_catboost_gpu(x: np.ndarray, y: np.ndarray, seed: int) -> FitResult:
    model = CatBoostClassifier(
        iterations=400,
        depth=7,
        learning_rate=0.075,
        loss_function="Logloss",
        eval_metric="PRAUC",
        auto_class_weights="Balanced",
        task_type="GPU",
        devices="0",
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
    )
    started = time.perf_counter()
    model.fit(x, y)
    return FitResult(
        f"catboost_gpu_seed_{seed}",
        model,
        time.perf_counter() - started,
        "CUDA",
        {"task_type": "GPU", "devices": "0", "seed": seed},
    )


class CompactMLP(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(features, 48),
            nn.ReLU(),
            nn.Dropout(0.08),
            nn.Linear(48, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs).squeeze(-1)


def fit_mlp_cuda(x: np.ndarray, y: np.ndarray, seed: int = 20260907, epochs: int = 10) -> FitResult:
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is required for compact MLP")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    normalized = (x - mean) / scale
    dataset = TensorDataset(torch.from_numpy(normalized), torch.from_numpy(y.astype(np.float32)))
    loader = DataLoader(dataset, batch_size=4096, shuffle=True, num_workers=0)
    model = CompactMLP(x.shape[1]).to(device)
    positives = max(float(y.sum()), 1.0)
    pos_weight = torch.tensor([(len(y) - positives) / positives], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    use_bf16 = torch.cuda.is_bf16_supported()
    started = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
    torch.cuda.synchronize()
    return FitResult(
        "compact_mlp_cuda",
        {"model": model.eval(), "mean": mean, "scale": scale},
        time.perf_counter() - started,
        "CUDA",
        {"epochs": epochs, "batch_size": 4096, "amp": "BF16" if use_bf16 else "FP32"},
    )


def predict_probability(result: FitResult, x: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    if result.name.startswith("compact_mlp"):
        bundle = result.model
        normalized = (x - bundle["mean"]) / bundle["scale"]
        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for offset in range(0, len(x), batch_size):
                batch = torch.from_numpy(normalized[offset : offset + batch_size]).cuda()
                outputs.append(torch.sigmoid(bundle["model"](batch)).float().cpu().numpy())
        return np.concatenate(outputs)
    return np.asarray(result.model.predict_proba(x)[:, 1], dtype=float)


def fit_anomaly_models(
    x_legitimate: np.ndarray, seed: int = 20260907
) -> tuple[FitResult, FitResult]:
    scaler = StandardScaler().fit(x_legitimate)
    normalized = scaler.transform(x_legitimate)
    kmeans = MiniBatchKMeans(n_clusters=32, batch_size=4096, random_state=seed, n_init=5)
    started = time.perf_counter()
    kmeans.fit(normalized)
    cluster_result = FitResult(
        "minibatch_kmeans",
        {"scaler": scaler, "model": kmeans},
        time.perf_counter() - started,
        "CPU",
        {"clusters": 32},
    )
    forest = IsolationForest(
        n_estimators=240,
        max_samples=min(8192, len(normalized)),
        contamination="auto",
        n_jobs=4,
        random_state=seed,
    )
    started = time.perf_counter()
    forest.fit(normalized)
    forest_result = FitResult(
        "isolation_forest",
        {"scaler": scaler, "model": forest},
        time.perf_counter() - started,
        "CPU",
        {"trees": 240},
    )
    return cluster_result, forest_result


def anomaly_scores(result: FitResult, x: np.ndarray) -> np.ndarray:
    normalized = result.model["scaler"].transform(x)
    if result.name == "minibatch_kmeans":
        distances = result.model["model"].transform(normalized)
        return distances.min(axis=1)
    return -result.model["model"].score_samples(normalized)


class Autoencoder(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        hidden = max(4, features // 2)
        self.network = nn.Sequential(
            nn.Linear(features, hidden), nn.ReLU(), nn.Linear(hidden, features)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def fit_autoencoder_cuda(
    x_legitimate: np.ndarray, seed: int = 20260907, epochs: int = 8
) -> FitResult:
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is required for autoencoder")
    torch.manual_seed(seed)
    mean = x_legitimate.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x_legitimate.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    normalized = (x_legitimate - mean) / scale
    loader = DataLoader(TensorDataset(torch.from_numpy(normalized)), batch_size=4096, shuffle=True)
    model = Autoencoder(x_legitimate.shape[1]).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    started = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for (batch,) in loader:
            batch = batch.cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(batch), batch)
            loss.backward()
            optimizer.step()
    torch.cuda.synchronize()
    return FitResult(
        "autoencoder_cuda",
        {"model": model.eval(), "mean": mean, "scale": scale},
        time.perf_counter() - started,
        "CUDA",
        {"epochs": epochs, "batch_size": 4096},
    )


def autoencoder_scores(result: FitResult, x: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    bundle = result.model
    normalized = (x - bundle["mean"]) / bundle["scale"]
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for offset in range(0, len(x), batch_size):
            batch = torch.from_numpy(normalized[offset : offset + batch_size]).cuda()
            error = torch.mean((bundle["model"](batch) - batch) ** 2, dim=1)
            outputs.append(error.cpu().numpy())
    return np.concatenate(outputs)


class CompactGRU(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.gru = nn.GRU(features, 24, batch_first=True)
        self.output = nn.Linear(24, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.gru(inputs)
        return self.output(sequence[:, -1]).squeeze(-1)


def build_customer_sequences(
    x: np.ndarray, customer_ids: np.ndarray, sequence_length: int = 6
) -> np.ndarray:
    """Build current-plus-past sequences without crossing customer identities."""
    sequences = np.zeros((len(x), sequence_length, x.shape[1]), dtype=np.float32)
    history: dict[int, list[np.ndarray]] = {}
    for index, (row, customer_id) in enumerate(zip(x, customer_ids, strict=True)):
        customer_history = history.setdefault(int(customer_id), [])
        available = [*customer_history[-(sequence_length - 1) :], row]
        sequences[index, -len(available) :] = np.asarray(available)
        customer_history.append(row)
    return sequences


def fit_gru_cuda(
    sequences: np.ndarray, y: np.ndarray, seed: int = 20260907, epochs: int = 6
) -> FitResult:
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is required for temporal GRU")
    torch.manual_seed(seed)
    mean = (
        sequences.reshape(-1, sequences.shape[-1]).mean(axis=0, dtype=np.float64).astype(np.float32)
    )
    scale = (
        sequences.reshape(-1, sequences.shape[-1]).std(axis=0, dtype=np.float64).astype(np.float32)
    )
    scale[scale < 1e-6] = 1.0
    normalized = (sequences - mean) / scale
    loader = DataLoader(
        TensorDataset(torch.from_numpy(normalized), torch.from_numpy(y.astype(np.float32))),
        batch_size=2048,
        shuffle=True,
    )
    model = CompactGRU(sequences.shape[-1]).cuda()
    positives = max(float(y.sum()), 1.0)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([(len(y) - positives) / positives], device="cuda")
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    started = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.cuda(), batch_y.cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
    torch.cuda.synchronize()
    return FitResult(
        "compact_gru_cuda",
        {"model": model.eval(), "mean": mean, "scale": scale},
        time.perf_counter() - started,
        "CUDA",
        {"epochs": epochs, "sequence_length": sequences.shape[1], "batch_size": 2048},
    )


def gru_scores(result: FitResult, sequences: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    bundle = result.model
    normalized = (sequences - bundle["mean"]) / bundle["scale"]
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for offset in range(0, len(sequences), batch_size):
            batch = torch.from_numpy(normalized[offset : offset + batch_size]).cuda()
            outputs.append(torch.sigmoid(bundle["model"](batch)).cpu().numpy())
    return np.concatenate(outputs)
