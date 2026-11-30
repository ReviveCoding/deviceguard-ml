"""Numeric HGB tree export, encoder binding and independent decision parity."""
import numpy as np
from scipy.special import expit
from .config import FLOOR,FIELDS
from .storage import file_hash

def trees(scorer):
    if scorer.model is None or scorer.heads or not hasattr(scorer.model,"_predictors"):
        raise ValueError("Export requires a fitted single HGB head")
    if scorer.arm in ("A1","A3"):
        bitsets=True
    else:
        bitsets=False
    out=[]
    for predictors in scorer.model._predictors:
        tree=predictors[0]
        nodes=[]
        for n in tree.nodes:
            categories=None
            if bitsets and n["is_categorical"]:
                bits=tree.raw_left_cat_bitsets[n["bitset_idx"]]
                categories=[i for i in range(len(bits)*32) if (int(bits[i//32])>>(i%32))&1]
            nodes.append(dict(leaf=bool(n["is_leaf"]),value=float(n["value"]),feature=int(n["feature_idx"]),
                              threshold=float(n["num_threshold"]),left=int(n["left"]),right=int(n["right"]),
                              missing_left=bool(n["missing_go_to_left"]),categories=categories))
        out.append(nodes)
    return dict(arm=scorer.arm,rounds=len(out),bias=float(scorer.model._baseline_prediction.item()),
                trees=out,calibration=list(scorer.cal),threshold=FLOOR,operator=">",dtype="float32")

def portable(export,matrix):
    out=np.full(len(matrix),export["bias"])
    for nodes in export["trees"]:
        for j,row in enumerate(matrix):
            i=0
            while not nodes[i]["leaf"]:
                n=nodes[i];v=row[n["feature"]]
                if np.isnan(v):
                    left=n["missing_left"]
                elif n["categories"] is not None:
                    left=v in n["categories"]
                else:
                    left=v<=n["threshold"]
                i=n["left"] if left else n["right"]
            out[j]+=nodes[i]["value"]
    return out

def decision(probability, threshold, operator):
    if operator not in (">",">="):
        raise ValueError("Unknown decision convention")
    return np.greater_equal(probability,threshold) if operator==">=" else np.greater(probability,threshold)

def parity(raw,actual,slope,intercept,threshold=FLOOR,inclusive=False):
    raw,actual=np.asarray(raw),np.asarray(actual)
    if not len(raw) or raw.shape!=actual.shape or not (np.isfinite(raw)&np.isfinite(actual)).all():
        raise ValueError("Missing export fixtures")
    p,q=expit(slope*raw+intercept),expit(slope*actual+intercept)
    cmp=np.greater_equal if inclusive else np.greater
    if not np.allclose(raw,actual,rtol=0,atol=1e-6) or not np.array_equal(cmp(p,threshold),decision(q,threshold,">=" if inclusive else ">")):
        raise ValueError("Encoder/model/calibration decision parity failure")
    # The production comparison operator is also exercised on the exactly representable probability.
    boundary=np.array([np.nextafter(threshold,0.),threshold,np.nextafter(threshold,1.)])
    if decision(boundary,threshold,">=" if inclusive else ">").tolist()!=[False,inclusive,True]:
        raise ValueError("Threshold convention changed")
    return dict(rows=len(p),max_raw_error=float(np.max(abs(actual-raw))),
                above=int(cmp(p,threshold).sum()),below=int((p<threshold).sum()),
                equality_is_review=inclusive,flips=0)

def coreml_schema():
    """Load just the installed protobuf definitions, independent of any device runtime."""
    import importlib,sys,types
    from importlib.metadata import distribution
    name="_g6_coreml_schema"
    if name not in sys.modules:
        package=types.ModuleType(name)
        package.__path__=[str(distribution("coremltools").locate_file("coremltools/proto"))]
        sys.modules[name]=package
    return importlib.import_module(name+".Model_pb2").Model

def export_coreml(bundle,n_features,destination):
    spec=coreml_schema()()
    spec.specificationVersion=1
    field=spec.description.input.add()
    field.name="features"
    array=field.type.multiArrayType
    array.shape.append(n_features)
    array.dataType=array.FLOAT32
    output=spec.description.output.add()
    output.name=spec.description.predictedFeatureName="margin"
    output.type.doubleType.SetInParent()
    tree=spec.treeEnsembleRegressor.treeEnsemble
    tree.numPredictionDimensions=1
    tree.basePredictionValue.append(bundle["bias"])
    for tid,nodes in enumerate(bundle["trees"]):
        next_id=len(nodes)
        for index,n in enumerate(nodes):
            node=tree.nodes.add(treeId=tid,nodeId=index)
            if n["leaf"]:
                node.nodeBehavior=node.LeafNode
                node.evaluationInfo.add(evaluationIndex=0,evaluationValue=n["value"])
                continue
            cats=n["categories"]
            tests=cats if cats is not None else [n["threshold"]]
            for j,value in enumerate(tests):
                if j:
                    node=tree.nodes.add(treeId=tid,nodeId=next_id)
                    next_id+=1
                node.nodeBehavior=node.BranchOnValueLessThanEqual if cats is None else node.BranchOnValueEqual
                node.branchFeatureIndex=n["feature"]
                node.branchFeatureValue=value
                node.trueChildNodeId=n["left"]
                node.falseChildNodeId=n["right"] if j==len(tests)-1 else next_id
                node.missingValueTracksTrueChild=n["missing_left"]
    with destination.open("xb") as f:
        f.write(spec.SerializeToString())

def serialized_prediction(path,matrix):
    spec=coreml_schema()()
    spec.ParseFromString(path.read_bytes())
    forest=spec.treeEnsembleRegressor.treeEnsemble
    mapping={(n.treeId,n.nodeId):n for n in forest.nodes}
    roots=sorted(k for k,i in mapping if i==0)
    out=np.full(len(matrix),forest.basePredictionValue[0])
    for i,row in enumerate(matrix):
        for tree in roots:
            node=mapping[tree,0]
            while node.nodeBehavior!=node.LeafNode:
                value=row[node.branchFeatureIndex]
                if np.isnan(value):
                    left=node.missingValueTracksTrueChild
                elif node.nodeBehavior==node.BranchOnValueLessThanEqual:
                    left=value<=node.branchFeatureValue
                elif node.nodeBehavior==node.BranchOnValueEqual:
                    left=value==node.branchFeatureValue
                else:
                    raise ValueError("Unsupported serialized branch")
                node=mapping[tree,node.trueChildNodeId if left else node.falseChildNodeId]
            out[i]+=node.evaluationInfo[0].evaluationValue
    return out

def export_bundle(scorer,fixtures,writer,write_model=False):
    bundle=trees(scorer)
    matrix=scorer.encoder.transform(fixtures)
    preprocessor=getattr(scorer.model,"_preprocessor",None)
    if preprocessor is not None:
        matrix=preprocessor.transform(matrix)
    check=parity(scorer.raw(fixtures),portable(bundle,matrix),*scorer.cal)
    writer.model("encoder",scorer.encoder)
    writer.json("trees",bundle)
    files=["encoder.joblib","trees.json"]
    if preprocessor is not None:
        writer.model("categorical_preprocessor",preprocessor)
        files.append("categorical_preprocessor.joblib")
    proto_check=None
    if write_model:
        export_coreml(bundle,matrix.shape[1],writer.path/"scorer.mlmodel")
        proto_check=parity(scorer.raw(fixtures),serialized_prediction(writer.path/"scorer.mlmodel",matrix),*scorer.cal)
        if min(proto_check["above"],proto_check["below"])==0:
            raise ValueError("Export fixtures must cover both sides of the deployed threshold")
        files.append("scorer.mlmodel")
    missing_rows=int(fixtures[FIELDS].isna().any(axis=1).sum())
    unseen_rows=int(scorer.encoder.unknown_mask(fixtures).sum())
    if write_model and (not missing_rows or not unseen_rows):
        raise ValueError("Export fixtures require both missing and previously unseen nominal values")
    meta=dict(fixture_missing=missing_rows,fixture_unseen=unseen_rows,fields=FIELDS,arm=scorer.arm,rounds=bundle["rounds"],calibration=scorer.cal,
              threshold=FLOOR,operator=">",serialized=proto_check,files={k:file_hash(writer.path/k) for k in files},portable=check)
    writer.json("export",meta)
    return meta

def native_check(directory,fixtures,predict=None):
    import json,joblib
    meta=json.loads((directory/"export.json").read_bytes())
    for filename,digest in meta["files"].items():
        if file_hash(directory/filename)!=digest:
            raise ValueError("Deployment binding differs: "+filename)
    matrix=joblib.load(directory/"encoder.joblib").transform(fixtures)
    if "categorical_preprocessor.joblib" in meta["files"]:
        matrix=joblib.load(directory/"categorical_preprocessor.joblib").transform(matrix)
    bundle=json.loads((directory/"trees.json").read_bytes())
    if (bundle["rounds"]!=meta["rounds"] or bundle["calibration"]!=meta["calibration"]
            or meta["threshold"]!=bundle["threshold"] or meta["operator"]!=bundle["operator"]):
        raise ValueError("Deployment version mismatch")
    host_runtime=predict is None
    if host_runtime:
        import coremltools as ct
        if "scorer.mlmodel" not in meta["files"]:
            raise ValueError("Native model missing from export binding")
        native=ct.models.MLModel(str(directory/"scorer.mlmodel"),compute_units=ct.ComputeUnit.CPU_ONLY)
        def predict(row):
            return native.predict({"features":row})["margin"]
    import time
    predictions=[];times=[]
    for row in matrix:
        begin=time.perf_counter() if host_runtime else 0.
        predictions.append(predict(row))
        if host_runtime:
            times.append((time.perf_counter()-begin)*1000)
    if meta["operator"]!=">" or meta["threshold"]!=FLOOR:
        raise ValueError("Unexpected deployed decision threshold or equality convention")
    check=parity(portable(bundle,matrix),predictions,*meta["calibration"],
                 threshold=meta["threshold"],inclusive=meta["operator"]==">=")
    if min(check["above"],check["below"])==0:
        raise ValueError("Native fixtures must cover both sides of the deployed threshold")
    return dict(parity=check,timing_scope="host_CoreML_predict" if host_runtime else "synthetic",
                latency_ms=np.quantile(times,[.5,.95]).tolist() if times else None,observations=len(times))

def device_recount(directory,fixtures,trace):
    """Validate an externally recorded raw-feature-to-action trace against its frozen bundle."""
    import json
    if "fixture_id" not in fixtures or (fixtures.fixture_id.isna().any() or fixtures.fixture_id.duplicated().any()):
        raise ValueError("Device fixtures require unique IDs")
    required={"fixture_id","export_sha256","device","os_version","margin","action","elapsed_ms","scope"}
    if required-set(trace) or trace[list(required)].isna().any().any() or trace.fixture_id.duplicated().any():
        raise ValueError("Incomplete or duplicate physical trace")
    if set(trace.fixture_id)!=set(fixtures.fixture_id) or not len(trace):
        raise ValueError("Device fixture cohort changed")
    rows=trace.set_index("fixture_id").loc[fixtures.fixture_id]
    if any(rows[k].nunique()!=1 for k in ("device","os_version","scope","export_sha256")) or (
            rows.scope.iloc[0]!="raw_features_to_action" or rows.export_sha256.iloc[0]!=file_hash(directory/"export.json")):
        raise ValueError("Device or export binding mismatch")
    meta=json.loads((directory/"export.json").read_bytes())
    # native_check also verifies the encoder, calibrator, every model binding,
    # both threshold sides and raw margins. The predictions are the recorded values.
    supplied=iter(rows.margin.to_numpy())
    check=native_check(directory,fixtures,predict=lambda _: next(supplied))
    slope,offset=meta["calibration"]
    expected=decision(expit(slope*rows.margin.to_numpy()+offset),meta["threshold"],meta["operator"])
    if not rows.action.isin([0,1]).all() or not np.array_equal(expected,rows.action):
        raise ValueError("Physical action differs from deployed threshold")
    elapsed=rows.elapsed_ms.to_numpy()
    if not np.isfinite(elapsed).all() or (elapsed<0).any():
        raise ValueError("Invalid device timing")
    return dict(rows=len(rows),device=rows.device.iloc[0],os=rows.os_version.iloc[0],
                timing_scope=rows.scope.iloc[0],latency_ms=np.quantile(elapsed,[.5,.95]).tolist(),
                parity=check["parity"],action_flips=0)
