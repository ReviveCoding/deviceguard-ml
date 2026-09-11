"""Synthetic-vector SecAgg+ qualification client."""

from __future__ import annotations

import numpy as np
from flwr.client import ClientApp, NumPyClient
from flwr.client.mod import secaggplus_mod
from flwr.common import Context, NDArrays, Scalar


class VectorClient(NumPyClient):
    def __init__(self, partition_id: int) -> None:
        self.partition_id = partition_id

    def fit(
        self, parameters: NDArrays, config: dict[str, Scalar]
    ) -> tuple[NDArrays, int, dict[str, Scalar]]:
        del parameters, config
        value = float(self.partition_id + 1)
        return (
            [np.asarray([value, 2.0 * value], dtype=np.float64)],
            1,
            {"partition": self.partition_id},
        )

    def evaluate(
        self, parameters: NDArrays, config: dict[str, Scalar]
    ) -> tuple[float, int, dict[str, Scalar]]:
        del parameters, config
        return 0.0, 1, {}


def client_fn(context: Context):  # type: ignore[no-untyped-def]
    return VectorClient(int(context.node_config["partition-id"])).to_client()


app = ClientApp(client_fn=client_fn, mods=[secaggplus_mod])
