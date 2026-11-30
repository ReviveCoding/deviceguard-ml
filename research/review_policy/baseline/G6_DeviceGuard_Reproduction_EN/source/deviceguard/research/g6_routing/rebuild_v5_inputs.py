"""Re-run the archived V4 staging and V5 encoder without touching their original runtime."""

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]


def main():
    sys.path.insert(0, str(REPO / "src"))
    from deviceguard.config import Paths
    from deviceguard.governance import sha256_file, write_json
    from deviceguard.v4_data import _stage_one
    from deviceguard.v5_protocol import ROLE_NAMES, _boundaries, _build_source_ordered_matrices

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = args.out.resolve()
    historical = json.loads((REPO / "FREEZE_MANIFEST_V5_EDGE_PROTOCOL.json").read_text())
    source = json.loads((REPO / "artifacts/v4/IEEE_CIS_SOURCE_MANIFEST.json").read_text())
    contracts = json.loads((REPO / "FREEZE_MANIFEST_V4_IEEE_PROTOCOL.json").read_text())[
        "feature_contracts"
    ]
    expected = historical["preprocessing"]
    if root == Path(expected["edge_matrix_path"]).parents[3]:
        raise ValueError("The historical runtime cannot be used as the output directory.")
    data = root / "data"
    new_curated = data / "curated/v5"
    if new_curated.exists():
        raise FileExistsError(f"Use a fresh reconstruction directory: {new_curated}")
    root.mkdir(parents=True, exist_ok=True)
    checked_zip = sha256_file(args.archive)
    assert checked_zip == historical["source_hashes"]["ieee-fraud-detection.zip"]["sha256"]
    stage_hashes = {}
    with zipfile.ZipFile(args.archive) as archive:
        for name in ("train_transaction", "train_identity"):
            raw = data / "raw" / (name + ".csv")
            raw.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(raw.name) as src, raw.open("wb") as dest:
                shutil.copyfileobj(src, dest)
            assert sha256_file(raw) == historical["source_hashes"][raw.name]["sha256"]
            staged = data / "staged/v4" / (name + ".parquet")
            validated = data / "validated/v4" / staged.name
            info = _stage_one(raw, staged, validated)
            archived = source["staging"][name]
            assert (
                info["row_count"] == archived["row_count"] and info["schema"] == archived["schema"]
            )
            stage_hashes[name] = {
                "observed": info["parquet_sha256"],
                "archived": archived["parquet_sha256"],
                "row_count": info["row_count"],
                "schema_matched": True,
            }
    core = (
        pl.scan_parquet(data / "validated/v4/train_transaction.parquet")
        .select("TransactionDT")
        .collect(engine="streaming")
    )
    dt = core["TransactionDT"].to_numpy().astype(np.int64)
    limits = _boundaries(dt)
    assert (
        dict(zip(ROLE_NAMES[:-1], limits, strict=True))
        == historical["temporal_protocol"]["role_boundaries"]
    )
    mask = np.searchsorted(np.asarray(limits), dt, side="left") == 0
    assert mask.sum() == historical["temporal_protocol"]["roles"]["FIT"]["row_count"]
    paths = Paths(
        REPO, root, data, root / "models", root / "runs", root / "raw", root / "canonical"
    )
    matrix = _build_source_ordered_matrices(
        paths, contracts["IEEE_FULL"], contracts["IEEE_EDGE"], mask
    )
    comparisons = {
        key: {"observed": matrix[key + "_sha256"], "archived": expected[key + "_sha256"]}
        for key in (
            "edge_matrix",
            "full_matrix",
            "labels",
            "transaction_id",
            "transaction_dt",
            "encoder",
        )
    }
    assert all(
        comparisons[k]["observed"] == comparisons[k]["archived"]
        for k in ("labels", "transaction_id", "transaction_dt")
    )
    audit = {
        "archive_sha256": checked_zip,
        "versions": {"numpy": np.__version__, "polars": pl.__version__},
        "rows": len(dt),
        "fit_rows": int(mask.sum()),
        "staging": stage_hashes,
        "artifacts": comparisons,
        "source_code_sha256": {
            n: sha256_file(REPO / "src/deviceguard" / n) for n in ("v4_data.py", "v5_protocol.py")
        },
        "edge_rules": {name: matrix["encoders"][name] for name in contracts["IEEE_EDGE"]},
        "encoder_metadata": "The encoder JSON includes the creation time and absolute paths.",
    }
    write_json(root / "reconstruction.json", audit)
    print(
        json.dumps({"rows": len(dt), "staging": stage_hashes, "artifacts": comparisons}, indent=2)
    )


if __name__ == "__main__":
    main()
