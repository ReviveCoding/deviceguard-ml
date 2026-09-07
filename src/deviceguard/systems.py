"""Same-machine backend parity and scale measurements."""

from __future__ import annotations

import json
import time
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import polars as pl

from .config import Paths
from .governance import append_jsonl, experiment_record, write_json


def _pandas_score(frame: pd.DataFrame) -> np.ndarray:
    linear = (
        0.08 * frame["log_amount"].to_numpy()
        + 0.12 * frame["amount_deviation"].to_numpy()
        + 0.20 * frame["customer_velocity_1h"].to_numpy()
        + 1.5 * frame["confirmed_fraud_rate"].to_numpy()
        + 0.01 * frame["distance_from_home"].to_numpy()
        - 3.0
    )
    return 1.0 / (1.0 + np.exp(-np.clip(linear, -60, 60)))


def _parity(reference: pd.DataFrame, candidate: pd.DataFrame) -> dict[str, Any]:
    left = reference.sort_values("transaction_id").reset_index(drop=True)
    right = candidate.sort_values("transaction_id").reset_index(drop=True)
    if not np.array_equal(left["transaction_id"], right["transaction_id"]):
        return {
            "rows_equal": False,
            "score_max_abs_error": None,
            "ranking_equal": False,
            "decision_equal": False,
        }
    error = np.max(np.abs(left["score"].to_numpy() - right["score"].to_numpy()))
    threshold = float(np.quantile(left["score"], 0.99))
    return {
        "rows_equal": True,
        "score_max_abs_error": float(error),
        "ranking_equal": bool(
            np.array_equal(
                np.argsort(left["score"].to_numpy(), kind="stable"),
                np.argsort(right["score"].to_numpy(), kind="stable"),
            )
        ),
        "decision_equal": bool(
            np.array_equal(
                left["score"].to_numpy() >= threshold, right["score"].to_numpy() >= threshold
            )
        ),
    }


def run_systems(paths: Paths) -> None:
    parquet = paths.data / "curated" / "open_core_locked_final_features.parquet"
    columns = [
        "transaction_id",
        "log_amount",
        "amount_deviation",
        "customer_velocity_1h",
        "confirmed_fraud_rate",
        "distance_from_home",
    ]
    measurements: list[dict[str, Any]] = []

    started = time.perf_counter()
    pandas_frame = pd.read_parquet(parquet, columns=columns)
    parity_input = paths.runtime / "tmp" / "backend_parity_input.parquet"
    pandas_frame.to_parquet(parity_input, index=False)
    reference = pandas_frame.loc[:, ["transaction_id"]].copy()
    reference["score"] = _pandas_score(pandas_frame)
    measurements.append(
        {
            "backend": "pandas_reference",
            "workers": 1,
            "seconds": time.perf_counter() - started,
            "rows": len(reference),
            **_parity(reference, reference),
        }
    )

    started = time.perf_counter()
    expression = (
        0.08 * pl.col("log_amount")
        + 0.12 * pl.col("amount_deviation")
        + 0.20 * pl.col("customer_velocity_1h")
        + 1.5 * pl.col("confirmed_fraud_rate")
        + 0.01 * pl.col("distance_from_home")
        - 3.0
    ).clip(-60, 60)
    polars_frame = (
        pl.scan_parquet(parquet)
        .select("transaction_id", (1.0 / (1.0 + (-expression).exp())).alias("score"))
        .collect()
        .to_pandas()
    )
    measurements.append(
        {
            "backend": "polars",
            "workers": 4,
            "seconds": time.perf_counter() - started,
            "rows": len(polars_frame),
            **_parity(reference, polars_frame),
        }
    )

    started = time.perf_counter()
    duck = duckdb.connect()
    duck_frame = duck.execute(
        """
        SELECT transaction_id,
               1.0 / (1.0 + exp(-least(greatest((0.08 * log_amount
                    + 0.12 * amount_deviation
                    + 0.20 * customer_velocity_1h
                    + 1.5 * confirmed_fraud_rate
                    + 0.01 * distance_from_home - 3.0), -60.0), 60.0))) AS score
        FROM read_parquet(?)
        """,
        [str(parity_input)],
    ).fetch_df()
    duck.close()
    measurements.append(
        {
            "backend": "duckdb",
            "workers": 4,
            "seconds": time.perf_counter() - started,
            "rows": len(duck_frame),
            **_parity(reference, duck_frame),
        }
    )

    spark_failures: dict[str, str] = {}
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as sf

        for workers in (1, 2, 4):
            started = time.perf_counter()
            spark = (
                SparkSession.builder.master(f"local[{workers}]")
                .appName(f"deviceguard-parity-{workers}")
                .config("spark.ui.enabled", "false")
                .config("spark.driver.memory", "2g")
                .config("spark.sql.shuffle.partitions", str(workers * 2))
                .getOrCreate()
            )
            try:
                source = spark.read.parquet(str(parity_input))
                linear = (
                    sf.lit(0.08) * sf.col("log_amount")
                    + sf.lit(0.12) * sf.col("amount_deviation")
                    + sf.lit(0.20) * sf.col("customer_velocity_1h")
                    + sf.lit(1.5) * sf.col("confirmed_fraud_rate")
                    + sf.lit(0.01) * sf.col("distance_from_home")
                    - sf.lit(3.0)
                )
                linear = sf.least(sf.greatest(linear, sf.lit(-60.0)), sf.lit(60.0))
                spark_frame = source.select(
                    "transaction_id", (sf.lit(1.0) / (sf.lit(1.0) + sf.exp(-linear))).alias("score")
                ).toPandas()
                measurements.append(
                    {
                        "backend": "spark_local",
                        "workers": workers,
                        "seconds": time.perf_counter() - started,
                        "rows": len(spark_frame),
                        **_parity(reference, spark_frame),
                    }
                )
            finally:
                spark.stop()
    except Exception as error:
        spark_failures["spark"] = repr(error)

    ray_failure: str | None = None
    try:
        import ray

        started = time.perf_counter()
        ray.init(
            num_cpus=4,
            include_dashboard=False,
            ignore_reinit_error=True,
            log_to_driver=False,
            _temp_dir="/tmp/dg-ray",
        )

        def score_batch(batch: pd.DataFrame) -> pd.DataFrame:
            result = batch.loc[:, ["transaction_id"]].copy()
            result["score"] = _pandas_score(batch)
            return result

        ray_frame = (
            ray.data.read_parquet(str(parity_input), columns=columns)
            .map_batches(score_batch, batch_format="pandas", batch_size=16_384)
            .to_pandas()
        )
        measurements.append(
            {
                "backend": "ray_data_cpu",
                "workers": 4,
                "seconds": time.perf_counter() - started,
                "rows": len(ray_frame),
                **_parity(reference, ray_frame),
            }
        )
        ray.shutdown()
    except Exception as error:
        ray_failure = repr(error)

    result = {
        "scope": "same-machine backend comparison; not multi-node scaling",
        "reference_formula": "fixed deterministic parity score over canonical EDGE features",
        "measurements": measurements,
        "spark_failures": spark_failures,
        "ray_failure": ray_failure,
    }
    table = pd.DataFrame(measurements)
    table.to_parquet(paths.canonical_evidence / "backend_parity.parquet", index=False)
    write_json(paths.repo / "artifacts" / "systems_parity.json", result)
    parity_pass = bool(
        len(measurements) >= 3
        and table["rows_equal"].all()
        and (table["score_max_abs_error"] <= 1e-12).all()
        and table["decision_equal"].all()
    )
    record = experiment_record(
        "E27",
        "PASS" if parity_pass else "FAIL",
        "ANALYSIS",
        paths.repo,
        ["artifacts/systems_parity.json", str(paths.canonical_evidence / "backend_parity.parquet")],
        result,
        None if parity_pass else "Backend parity tolerance or coverage failed",
    )
    append_jsonl(paths.repo / "EXPERIMENT_LEDGER.jsonl", record)
    if not parity_pass:
        append_jsonl(paths.repo / "FAILURE_LEDGER.jsonl", record)
    print(json.dumps(result, indent=2))
