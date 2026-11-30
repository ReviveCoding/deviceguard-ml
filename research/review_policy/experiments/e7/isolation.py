"""Process-local guards and measured entry counts for offline verification."""
import os
import sys
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
_active=ContextVar("e7_offline",default=None)
_counts=ContextVar("e7_counters",default=None)
_installed=False
SENSITIVE=(ROOT/"data", ROOT/"results", ROOT/"archive", Path.home()/"g6/runs",Path.home()/"g6/reference")

@contextmanager
def measurement():
    counts=dict(real_transaction_loads=0,real_experiments=0,submissions=0)
    token=_counts.set(counts)
    try:
        yield counts
    finally:
        _counts.reset(token)

def boundary(kind):
    counts=_counts.get()
    if counts is not None:
        counts[kind]+=1
    if _active.get() is not None:
        raise RuntimeError("Offline boundary crossed: "+kind)

def audit(event,args):
    state=_active.get()
    if state is None:
        return
    sensitive,report=state
    if event in ("socket.connect","socket.bind","subprocess.Popen","os.system","os.posix_spawn","os.exec"):
        report["forbidden_calls"]+=1
        raise RuntimeError("External process/network call in offline E7: "+event)
    if event not in ("open","os.listdir","os.scandir") or not args or not isinstance(args[0],(str,bytes,Path)):
        return
    path=Path(os.path.realpath(os.fsdecode(args[0])))
    if (any(path.is_relative_to(p) for p in sensitive) or
            path.is_relative_to(ROOT/"baseline") and event=="open" and path.suffix not in (".py",".pyc")):
        report["forbidden_reads"]+=1
        raise RuntimeError("Real input access in offline E7")

@contextmanager
def isolation(output=None):
    global _installed
    if not _installed:
        sys.addaudithook(audit)
        _installed=True
    base=Path(output).resolve() if output else None
    temp=Path(tempfile.gettempdir()).resolve() if base else None
    if base and (base==temp or not base.is_relative_to(temp)):
        raise ValueError("Synthetic outputs require a dedicated temporary directory")
    report=dict(forbidden_calls=0,forbidden_reads=0)
    protected=[*SENSITIVE]
    for key in ("G6_RUN_ROOT","G6_DATA","G6_REPO"):
        if os.environ.get(key):
            protected.append(Path(os.environ[key]))
    sensitive=tuple(path.resolve() for path in protected)
    if base and any(base.is_relative_to(path) or path.is_relative_to(base)
                    for path in (ROOT, *sensitive)):
        raise ValueError("Temporary output overlaps a protected source")
    token=_active.set((sensitive,report))
    try:
        yield report
    finally:
        _active.reset(token)
