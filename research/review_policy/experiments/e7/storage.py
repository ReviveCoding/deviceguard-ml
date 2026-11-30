"""Exclusive, private attempt directories. A missing terminal receipt counts as incomplete."""
import hashlib,json,os,platform,sys,tempfile
from pathlib import Path
from datetime import datetime,timezone
from importlib.metadata import version
import numpy as np

def serial(obj):
    if isinstance(obj,np.ndarray):
        return obj.tolist()
    if isinstance(obj,np.generic):
        return obj.item()
    if isinstance(obj,Path):
        return str(obj)
    raise TypeError(str(type(obj)))

def encode(value):
    return json.dumps(value,default=serial,allow_nan=False,sort_keys=True).encode()

def file_hash(path):
    with open(path,"rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

class Writer:
    def __init__(self,root):
        root=Path(root)
        root.mkdir(mode=0o700,parents=True,exist_ok=True)
        self.path=Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-"),dir=root))
    def open(self,name):
        return open(self.path/name,"xb",opener=lambda p,f:os.open(p,f,0o600))
    def json(self,name,value):
        with self.open(name+".json") as stream:
            stream.write(encode(value)+b"\n")
    def arrays(self,name,**columns):
        with self.open(name+".npz") as stream:
            np.savez_compressed(stream,**columns)
    def table(self,name,frame):
        with self.open(name+".csv") as stream:
            frame.to_csv(stream,index=False)
    def model(self,name,value):
        import joblib
        with self.open(name+".joblib") as stream:
            joblib.dump(value,stream,compress=3)

def source_manifest():
    root=Path(__file__).resolve().parents[2]
    files=[*sorted((root/"experiments/e7").glob("*.py")),root/"scripts/control.py",root/"scripts/start.sh",root/"scripts/e7_bind.py",root/"docs/E7_INPUTS.json",
           *(root/"experiments"/name for name in ("e6.py","decision_ledger.py","verify_e6_ledger.py","review_routing.py","review_coreml.py")),
           root/"docs/E7_PROTOCOL_EN.md",root/"docs/E7_PROTOCOL_KO.md",
           root/"analysis/rank_complement.py",root/"analysis/g6_paths.py",*sorted((root/"tests").glob("test_e7*.py")),
           root/"baseline/G6_DeviceGuard_Reproduction_EN/evidence/E4/reproduce/core.py",
           root/"baseline/G6_DeviceGuard_Reproduction_EN/source/deviceguard/research/g6_routing/e3_history/history_inputs.py"]
    return {str(f.relative_to(root)):file_hash(f) for f in files}

def git_revision(project):
    """Read HEAD from a checkout, including packed refs and linked worktrees."""
    for parent in (project, *project.parents):
        marker = parent / ".git"
        if marker.is_dir() or marker.is_file():
            break
    else:
        return None, None
    if marker.is_file():
        pointer = marker.read_text().strip()
        if not pointer.startswith("gitdir: "):
            return None, None
        marker = (parent / pointer[8:]).resolve()
    head = (marker / "HEAD").read_text().strip()
    if not head.startswith("ref: "):
        return head, None
    ref = head[5:]
    common = marker
    if (marker / "commondir").is_file():
        common = (marker / (marker / "commondir").read_text().strip()).resolve()
    for directory in (marker, common):
        loose = directory / ref
        if loose.is_file():
            return loose.read_text().strip(), ref
    packed = common / "packed-refs"
    if packed.is_file():
        for line in packed.read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0], ref
    return None, ref


def environment():
    meta=dict(python=sys.version,platform=" ".join(os.uname()[i] for i in (0,2,4)),processor=platform.machine(),
              packages={k:version(k) for k in ("numpy","pandas","scikit-learn","scipy","joblib")},
              threads={k:os.environ.get(k) for k in ("PYTHONHASHSEED","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")})
    project = Path(__file__).resolve().parents[2]
    head, branch = git_revision(project)
    if head:
        meta["git_head"] = head
        meta["git_branch"] = branch
    return dict(values=meta,sha256=hashlib.sha256(encode(meta)).hexdigest())
