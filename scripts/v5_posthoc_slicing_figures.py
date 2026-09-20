"""Plot incremental, aggregate-only V5 post-hoc figures."""

# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "artifacts/v5_posthoc/AGGREGATE_FAILURE_AUDIT.json"
FIGURES = REPO / "reports/v5_posthoc/figures"
MANIFEST = REPO / "artifacts/v5_posthoc/POSTHOC_SLICING_FIGURE_MANIFEST.json"
NAMES = ("fn_fp_productcd_pareto", "count_vs_amount_capture")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def draw(data: dict[str, Any]) -> None:
    product = data["catboost_product_error_partition"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)
    for axis, label, field, color in (
        (axes[0], "False positives", "share_of_all_false_positives", "#bf5c3d"),
        (axes[1], "False negatives", "share_of_all_false_negatives", "#365d8d"),
    ):
        ordered = sorted(product, key=lambda item: item[field], reverse=True)
        positions = list(range(len(ordered)))
        axis.barh(positions, [item[field] * 100 for item in ordered], color=color)
        axis.set_yticks(
            positions,
            [
                str(item["slice"]) + ("*" if item["support"] != "PRIMARY" else "")
                for item in ordered
            ],
        )
        axis.invert_yaxis()
        axis.set_xlabel("Share of all CatBoost errors (%)")
        axis.set_title(label)
        axis.set_xlim(0, 100)
        for position, item in zip(positions, ordered, strict=True):
            axis.text(
                item[field] * 100 + 1,
                position,
                str(
                    item["false_positives"]
                    if field.endswith("positives")
                    else item["false_negatives"]
                ),
                va="center",
                fontsize=8,
            )
    fig.suptitle(
        "ProductCD error concentration at frozen 1% policy\nPosthoc diagnostic; no causal interpretation"
    )
    fig.supxlabel("* exploratory support (below n=2,000 primary gate)", fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"fn_fp_productcd_pareto.{suffix}", dpi=180)
    plt.close(fig)

    amount = data["catboost_amount_at_frozen_1pct_policy"]
    fig, axis = plt.subplots(figsize=(6.4, 4.6), constrained_layout=True)
    values = [amount["count_weighted_capture"] * 100, amount["amount_weighted_capture"] * 100]
    axis.bar(
        ["Fraud transaction count", "Fraud TransactionAmt"], values, color=["#365d8d", "#bf5c3d"]
    )
    axis.set_ylabel("Fraud captured at frozen 1% policy (%)")
    axis.set_ylim(0, max(values) * 1.3)
    for index, value in enumerate(values):
        axis.text(index, value + 0.2, f"{value:.2f}%", ha="center")
    axis.set_title("Count and amount-weighted capture\nTransactionAmt is not observed loss")
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"count_vs_amount_capture.{suffix}", dpi=180)
    plt.close(fig)


def record() -> dict[str, Any]:
    return {
        "analysis_class": "POSTHOC_DIAGNOSTIC",
        "source": str(SOURCE.relative_to(REPO)),
        "source_sha256": sha256(SOURCE),
        "figures": {
            str(path.relative_to(REPO)): {"sha256": sha256(path), "size_bytes": path.stat().st_size}
            for name in NAMES
            for suffix in ("png", "pdf")
            for path in [FIGURES / f"{name}.{suffix}"]
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.write:
        draw(json.loads(SOURCE.read_text()))
        MANIFEST.write_text(json.dumps(record(), indent=2, sort_keys=True) + "\n")
    else:
        manifest = json.loads(MANIFEST.read_text())
        if manifest != record():
            raise RuntimeError("figure or source hash mismatch")
    print(json.dumps({"status": "PASS", "figures": len(record()["figures"])}))


if __name__ == "__main__":
    main()
