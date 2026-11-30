"""Append-only dependency-bound receipts. Reuse successful attempts after checking all files."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import process_time, perf_counter
from e8.runner import read, write, sha, sources as e8_sources
from .config import ROOT, PROTOCOL, E8

DEPS=dict(baseline=(), history=('baseline',), freeze=('baseline','history'), synthetic=('freeze',),
          historical=('freeze','synthetic','history'), verify=('freeze','historical','history'),
          cost=('historical','verify'), systems=(), report=('baseline','history','freeze','synthetic','historical','verify','cost','systems'))
FILES=dict(baseline=['baseline'],history=['history'],freeze=['policy','audit','config','history','synthetic','baseline'],
           synthetic=['synthetic','policy'],historical=['policy','history'],verify=['audit'],cost=['cost'],systems=['systems'],report=['report'])
OUT = ROOT/'results/e9'


def dispatch(stage,path,deps):
    if stage=='baseline':
        from .baseline import run
        return run()
    if stage=='history':
        from .history import build
        return build(path)
    if stage=='freeze':
        from .baseline import parents
        from e8.runner import freeze
        base=freeze()
        from e7.data import binding, manifest_from
        raw=binding(manifest_from(ROOT/'docs/E7_INPUTS.json'),'ieee')
        original=OUT/'checkout-before.json'
        return dict(protocol=PROTOCOL,environment=base['environment'],branch=base['branch'],head=base['head'],
                    status=base['status'],dirty=base['preexisting_uncommitted_files'],diff_sha256=base['tracked_diff_sha256'],
                    initial_checkout=read(original) if original.exists() else None,
                    e8={s:dict(path=str(p),terminal=sha(p/'terminal.json'),outputs=read(p/'terminal.json')['outputs']) for s,p in parents().items()},
                    e7=base['inputs'],raw=dict(path=str(raw),sha256=sha(raw)),confirmation=base['confirmation'],
                    system=dict(gpu_used=False,memory=Path('/proc/meminfo').read_text().splitlines()[0],
                                distribution=Path('/etc/os-release').read_text()),out=str(path))
    if stage=='synthetic':
        from .synthetic import exercise
        return exercise()
    if stage=='historical':
        from .policy import historical_run
        return historical_run(path,deps)
    if stage=='verify':
        from .audit import audit
        return audit(path,deps)
    if stage=='cost':
        from .cost import measure
        return measure(deps)
    if stage=='systems':
        from .systems import check
        return check()
    from .report import make
    return make(path,deps)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def run(stage,root,resolved):
    if stage in resolved:
        return resolved[stage]
    deps={s:run(s,root,resolved) for s in DEPS[stage]}
    pins=e8_sources()
    for k in {'runner','config',*FILES[stage]}:
        p=ROOT/'experiments/e9'/(k+'.py')
        pins[str(p.relative_to(ROOT))]=sha(p)
    protocol=ROOT/'docs/SLOT_VALUE.md'
    pins[str(protocol.relative_to(ROOT))]=sha(protocol)
    evidence=dict(sources=pins,dependencies={k:dict(path=str(p.resolve()),terminal_sha256=sha(p/'terminal.json')) for k,p in deps.items()})
    fingerprint=digest(evidence)
    prior=[]
    for old in sorted(root.glob(stage+'-*')):
        reg=old/'registered.json'
        if not reg.is_file():
            prior.append(dict(attempt=old.name,status='incomplete_registration'))
            continue
        previous=read(reg)
        terminal=old/'terminal.json'
        status=read(terminal) if terminal.exists() else dict(status='incomplete',reason='no terminal after exclusive lock released')
        if status['status']=='complete' and previous['fingerprint']==fingerprint:
            if not all(sha(old/k)==v for k,v in status['outputs'].items()):
                raise ValueError('published file digest mismatch '+str(old))
            resolved[stage]=old
            print(f'{stage} reused {old}',flush=True)
            return old
        if stage=='historical' and status['status']=='complete':
            raise ValueError('historical outcomes already opened under different bindings')
        prior.append(dict(attempt=old.name,status=status['status'],reason=status.get('reason','bindings changed'),
                          old_fingerprint=previous['fingerprint'],changed_sources=[k for k,v in pins.items() if previous['sources'].get(k)!=v],
                          changed_dependencies=[k for k,v in evidence['dependencies'].items() if previous['dependencies'].get(k)!=v]))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    path=Path(tempfile.mkdtemp(dir=root,prefix=f'{stage}-{stamp}-'))
    write(path/'registered.json',dict(stage=stage,fingerprint=fingerprint,prior_attempts=prior,**evidence))
    wall,cpu=perf_counter(),process_time()
    def finish(status,**metadata):
        write(path/'terminal.json',dict(status=status,wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,
              outputs={f.name:sha(f) for f in path.iterdir() if f.is_file()},**metadata))
    try:
        result=dispatch(stage,path,deps)
        if any(sha(ROOT/k)!=v for k,v in pins.items()):
            raise ValueError('source changed during stage')
        write(path/'result.json',result)
    except BaseException as exc:
        status='interrupted' if isinstance(exc,(KeyboardInterrupt,SystemExit)) else 'failed'
        write(path/'result.json',dict(status=status,error=type(exc).__name__,reason=str(exc)))
        finish(status,reason=str(exc))
        raise
    finish('complete')
    print(f'{stage} complete {path}',flush=True)
    resolved[stage]=path
    return path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('dry-run',*DEPS),default='dry-run',nargs='?')
    args=parser.parse_args()
    if args.stage=='dry-run':
        print(json.dumps(dict(protocol=PROTOCOL,dependencies=DEPS,transaction_reads=0,writes=0,submissions=0)))
        return
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(args.stage,OUT,{})


if __name__=='__main__':
    main()
