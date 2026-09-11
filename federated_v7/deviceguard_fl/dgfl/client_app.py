"""NumPy logistic client with official Flower DP and SecAgg+ modifiers."""

from __future__ import annotations

import numpy as np
from flwr.app.message_type import MessageType
from flwr.client import ClientApp, NumPyClient
from flwr.client.mod import fixedclipping_mod, secaggplus_mod
from flwr.common import Context, NDArrays, Scalar
from flwr.compat.common import recorddict_compat as compat
from flwr.supercore.differential_privacy import KEY_CLIPPING_NORM

from dgfl.data import client_data


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


class FraudClient(NumPyClient):
    def __init__(
        self, partition_id: int, design: str, learning_rate: float, batch_size: int
    ) -> None:
        self.partition_id = partition_id
        self.design = design
        self.learning_rate = learning_rate
        self.batch_size = batch_size

    def fit(
        self, parameters: NDArrays, config: dict[str, Scalar]
    ) -> tuple[NDArrays, int, dict[str, Scalar]]:
        del config
        vector = np.asarray(parameters[0], dtype=np.float64).copy()
        x, y = client_data(self.partition_id, self.design)
        positives = max(1.0, float(y.sum()))
        positive_weight = float((len(y) - positives) / positives)
        weights = np.where(y == 1, positive_weight, 1.0)
        rng = np.random.default_rng(20260911 + self.partition_id)
        order = rng.permutation(len(y))
        for begin in range(0, len(order), self.batch_size):
            take = order[begin : begin + self.batch_size]
            xb = x[take]
            yb = y[take]
            wb = weights[take]
            error = (sigmoid(xb @ vector[:-1] + vector[-1]) - yb) * wb
            vector[:-1] -= self.learning_rate * (xb.T @ error) / float(wb.sum())
            vector[-1] -= self.learning_rate * float(error.sum() / wb.sum())
        # A unit aggregation weight is required by the frozen formal client-level
        # sensitivity model. Local row counts remain private partition metadata.
        return (
            [vector],
            1,
            {
                "partition": self.partition_id,
                "local_rows": len(y),
                "update_bytes": int(vector.nbytes),
            },
        )

    def evaluate(
        self, parameters: NDArrays, config: dict[str, Scalar]
    ) -> tuple[float, int, dict[str, Scalar]]:
        del parameters, config
        return 0.0, 0, {}


def conditional_fixedclipping_mod(msg, ctxt, call_next):  # type: ignore[no-untyped-def]
    if msg.metadata.message_type != MessageType.TRAIN:
        return call_next(msg, ctxt)
    fit_ins = compat.recorddict_to_fitins(msg.content, keep_input=True)
    if KEY_CLIPPING_NORM not in fit_ins.config:
        return call_next(msg, ctxt)
    return fixedclipping_mod(msg, ctxt, call_next)


def conditional_secaggplus_mod(msg, ctxt, call_next):  # type: ignore[no-untyped-def]
    """Apply SecAgg+ only to messages emitted by SecAggPlusWorkflow."""
    if "secaggplus_configs" not in msg.content.config_records:
        return call_next(msg, ctxt)
    return secaggplus_mod(msg, ctxt, call_next)


def client_fn(context: Context):  # type: ignore[no-untyped-def]
    return FraudClient(
        int(context.node_config["partition-id"]),
        str(context.run_config["design"]),
        float(context.run_config["learning-rate"]),
        int(context.run_config["local-batch-size"]),
    ).to_client()


app = ClientApp(
    client_fn=client_fn,
    mods=[conditional_secaggplus_mod, conditional_fixedclipping_mod],
)
