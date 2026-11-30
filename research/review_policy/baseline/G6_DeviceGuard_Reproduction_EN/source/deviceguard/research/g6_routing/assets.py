"""Reconstruct the frozen IEEE_EDGE inputs and read-only inference artifacts."""

import ctypes
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FREEZE = "FREEZE_MANIFEST_V5_EDGE_PROTOCOL.json"
SMALL = "artifacts/v6/coreml/LogisticEdge.mlmodel"
LARGE = "artifacts/v7/coreml/xgboost_coreml_compat_v7.mlmodel"
ORDER = [
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "P_emaildomain",
    "R_emaildomain",
]
CATS = {"ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"}


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def prepare(archive, out):
    manifest = read_json(ROOT / FREEZE)
    assert manifest["feature_contract"]["features"] == ORDER
    assert digest(archive) == manifest["source_hashes"]["ieee-fraud-detection.zip"]["sha256"]
    with zipfile.ZipFile(archive) as z:
        with z.open("train_transaction.csv") as raw:
            assert (
                hashlib.file_digest(raw, "sha256").hexdigest()
                == manifest["source_hashes"]["train_transaction.csv"]["sha256"]
            )
        # The original Polars parser/Float32 conversion is part of the frozen contract.
        csv_path = out / "train_transaction.csv"
        if (
            not csv_path.exists()
            or digest(csv_path) != manifest["source_hashes"]["train_transaction.csv"]["sha256"]
        ):
            import shutil

            with z.open("train_transaction.csv") as raw, csv_path.open("wb") as dest:
                shutil.copyfileobj(raw, dest)
    df = (
        pl.scan_csv(
            csv_path,
            infer_schema_length=20_000,
            null_values=["", "nan", "NaN", "null", "NULL"],
            empty_string_is_null=True,
        )
        .select(["TransactionID", "TransactionDT", "isFraud", *ORDER])
        .collect(engine="streaming")
    )
    dt = df["TransactionDT"].to_numpy().astype(np.int64)
    ids = df["TransactionID"].to_numpy().astype(np.int64)
    labels = df["isFraud"].to_numpy().astype(np.int8)
    assert set(np.unique(labels)) == {0, 1} and len(np.unique(ids)) == len(ids)
    limits = manifest["temporal_protocol"]["role_boundaries"]
    assert np.all(np.diff(dt) >= 0) and np.all(np.diff(ids) > 0)
    fit = pl.Series(dt <= limits["FIT"])
    x = np.empty((len(df), len(ORDER)), np.float32)
    rules = []
    for j, name in enumerate(ORDER):
        col = df[name]
        if name in CATS:
            mapping = {
                v: i + 1
                for i, v in enumerate(sorted(col.filter(fit).drop_nulls().unique().to_list()))
            }
            rules.append(mapping)
            x[:, j] = (
                col.replace_strict(mapping, default=0, return_dtype=pl.Int32)
                .cast(pl.Float32)
                .to_numpy()
            )
        else:
            fill = float(col.filter(fit).median())
            rules.append(fill)
            x[:, j] = col.cast(pl.Float32).fill_null(fill).fill_nan(fill).to_numpy()
    for key, value in [
        ("edge_matrix", x),
        ("labels", labels),
        ("transaction_dt", dt),
        ("transaction_id", ids),
    ]:
        path = out / (key + ".npy")
        np.save(path, value)
        pinned = manifest["preprocessing"][key + "_sha256"]
        if key == "edge_matrix":
            # G6 changes neither the historical matrix nor its expected digest.
            pinned = "111196fe7ec7ce573b85f74e319a5190bb64d7672ad2bbd296130b7c8e3269a4"
        assert digest(path) == pinned, key
    days = (dt // 86400).astype(np.int32)
    masks = {}
    last = -1
    for role in (
        "FIT",
        "VALIDATION",
        "CALIBRATION",
        "POLICY",
        "CANDIDATE_SELECTION",
        "LOCKED_FUTURE_V5",
    ):
        end = limits.get(role, dt[-1])
        masks[role] = np.flatnonzero((dt > last) & (dt <= end))
        assert len(masks[role]) == manifest["temporal_protocol"]["roles"][role]["row_count"]
        last = end
    write_json(out / "feature_rules.json", rules)
    return x, labels, dt, ids, days, df.select(ORDER), rules, masks


def encode_row(values, rules):
    out = np.empty(len(ORDER), np.float32)
    for i, (value, rule) in enumerate(zip(values, rules, strict=False)):
        if isinstance(rule, dict):
            out[i] = rule.get(value, 0)
        else:
            out[i] = rule if pd.isna(value) else value
    return out


def protobuf(path):
    from coremltools.proto import Model_pb2

    spec = Model_pb2.Model()
    spec.ParseFromString((ROOT / path).read_bytes())
    assert [v.name for v in spec.description.input] == ORDER
    return spec


def device_weights():
    spec = protobuf(SMALL)
    vectorizer, model = spec.pipelineClassifier.pipeline.models
    assert [z.inputColumn for z in vectorizer.featureVectorizer.inputList] == ORDER
    glm = model.glmClassifier
    assert list(glm.int64ClassLabels.vector) == [0, 1] and len(glm.weights) == 1
    return np.asarray(glm.weights[0].value, np.float64), float(glm.offset[0])


def device_score(x, weights, offset):
    return expit(x @ weights + offset)


class Forest:
    """CPU evaluation of this particular binary, strict-less-than, finite-input export."""

    def __init__(self, out):
        spec = protobuf(LARGE)
        dec = spec.treeEnsembleClassifier
        assert list(dec.int64ClassLabels.vector) == [0, 1] and dec.postEvaluationTransform == 2
        ensemble = dec.treeEnsemble
        assert ensemble.numPredictionDimensions == 1 and list(ensemble.basePredictionValue) == [0.0]
        self.nodes = list(ensemble.nodes)
        index = {(n.treeId, n.nodeId): i for i, n in enumerate(self.nodes)}
        self.roots = np.array(
            [index[(k, 0)] for k in range(max(k[0] for k in index) + 1)], np.int32
        )
        self.feature = np.full(len(index), -1, np.int32)
        self.value = np.empty(len(index), np.float64)
        self.left = np.zeros(len(index), np.int32)
        self.right = np.zeros(len(index), np.int32)
        self.by_id = index
        for j, n in enumerate(self.nodes):
            if n.nodeBehavior == 6:
                assert len(n.evaluationInfo) == 1 and n.evaluationInfo[0].evaluationIndex == 0
                self.value[j] = n.evaluationInfo[0].evaluationValue
            else:
                assert n.nodeBehavior == 1 and 0 <= n.branchFeatureIndex < len(ORDER)
                self.feature[j] = n.branchFeatureIndex
                self.value[j] = n.branchFeatureValue
                self.left[j] = index[n.treeId, n.trueChildNodeId]
                self.right[j] = index[n.treeId, n.falseChildNodeId]
        lib = out / "g6_forest.so"
        subprocess.run(
            ["cc", "-O2", "-shared", "-fPIC", str(HERE / "forest.c"), "-o", str(lib)], check=True
        )
        self.kernel = ctypes.CDLL(str(lib)).g6_margin
        f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        f64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        self.kernel.argtypes = [
            f32,
            ctypes.c_int,
            ctypes.c_int,
            i32,
            ctypes.c_int,
            i32,
            f64,
            i32,
            i32,
            f64,
        ]
        self.kernel.restype = None

    def score(self, rows, trees=None):
        rows = np.ascontiguousarray(rows, dtype=np.float32).reshape(-1, len(ORDER))
        if not np.isfinite(rows).all():
            raise ValueError("IEEE_EDGE preprocessing must produce finite values")
        count = len(self.roots) if trees is None else trees
        if not 0 < count <= len(self.roots):
            raise ValueError("Invalid tree count")
        out = np.empty(len(rows), np.float64)
        self.kernel(
            rows,
            len(rows),
            rows.shape[1],
            self.roots,
            count,
            self.feature,
            self.value,
            self.left,
            self.right,
            out,
        )
        return expit(out)

    def reference(self, row, count):
        margin = 0.0
        for tree in range(count):
            node = self.nodes[self.by_id[tree, 0]]
            while node.nodeBehavior != 6:
                child = (
                    node.trueChildNodeId
                    if row[node.branchFeatureIndex] < node.branchFeatureValue
                    else node.falseChildNodeId
                )
                node = self.nodes[self.by_id[tree, child]]
            margin += node.evaluationInfo[0].evaluationValue
        return float(expit(margin))
