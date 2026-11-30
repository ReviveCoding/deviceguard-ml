"""Hash-bound E8 phases. A single lock protects publication, reuse and interrupted attempts."""
import argparse
import csv
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from datetime import datetime,timezone
from .config import SETTINGS,ROOT,KO,PARENTS,LEDGER_SHA

STAGES=('freeze','synthetic','baseline','historical','verify','cost','report')
DEPS={'freeze':(), 'synthetic':('freeze',), 'baseline':('freeze','synthetic'),
      'historical':('freeze','baseline'), 'verify':('freeze','baseline','historical'),
      'cost':('freeze','historical'), 'report':('freeze','verify','cost')}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path,obj):
    from e7.storage import serial
    with path.open('x') as f:
        json.dump(obj,f,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2,default=serial)
        f.write('\n')


def sources():
    files=[*sorted((ROOT/'experiments/e8').glob('*.py')),*sorted((ROOT/'experiments/e7').glob('*.py')),
           ROOT/'scripts/control.py',ROOT/'scripts/start.sh',ROOT/'docs/SLOT_VALUE.md',
           ROOT/'baseline/G6_DeviceGuard_Reproduction_EN/evidence/E4/reproduce/core.py',
           ROOT/'docs/E7_INPUTS.json',ROOT/'DATA_MANIFEST.json',ROOT/'tests/test_e8_slot.py']
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def freeze():
    parents={}
    for stage,(name,digest) in PARENTS.items():
        d=KO.parent/name;s=read(d/'start.json');z=read(d/'terminal.json')
        if (z['status']!='complete' or s['stage']!=stage or s['mode']!='run'
                or z['outputs']['result.json']!=digest or not all(sha(d/k)==h for k,h in z['outputs'].items())):
            raise ValueError('invalid parent '+stage)
        parents[stage]=dict(path=str(d),terminal_sha256=sha(d/'terminal.json'),outputs=z['outputs'])
    if parents['research-ko']['outputs']['ledger_7.npz']!=LEDGER_SHA:
        raise ValueError('input contract')
    official=KO.parent/'20261128T151452Z-wn41rqo8'
    external=KO.parent/'20261128T151453Z-v7x1v_1w'
    eligibility={}
    for p in [official,external]:
        result=read(p/'result.json');term=read(p/'terminal.json')
        if term['status']!='complete' or sha(p/'result.json')!=term['outputs']['result.json']:
            raise ValueError('transfer evidence')
        stage=read(p/'start.json')['stage']
        eligibility[stage]=dict(used=True,result_sha256=term['outputs']['result.json'],rows=result.get('rows',result.get('7',{}).get('outcomes',{}).get('N')),eligible=False,
                                 reason='unlabeled' if stage=='official' else 'previously_used_separate_source')
    manifest=read(ROOT/'docs/E7_INPUTS.json'); sealed=read(ROOT/'DATA_MANIFEST.json')['sealed_evaluation']
    if sealed or 'linked' in manifest['inputs']:
        raise ValueError('new metadata requires prospective qualification before opening outcomes')
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
    return dict(settings=SETTINGS,inputs=parents,confirmation=dict(official=eligibility['official'],external=eligibility['external'],
            sealed=sealed,linked_binding=False,qualified_rows=0,history='both E7 schedules already examined'),
        branch=git('branch','--show-current'),head=git('rev-parse','HEAD'),status=git('status','--short','--branch'),
        tracked_diff_sha256=hashlib.sha256(subprocess.check_output(['git','diff','--binary'],cwd=ROOT)).hexdigest(),
        preexisting_uncommitted_files={name:sha(ROOT/name) for name in git('ls-files','--modified','--others','--exclude-standard').splitlines() if (ROOT/name).is_file()},
        sources=sources(),environment=dict(python=sys.version,executable=sys.executable,os=platform.platform(),
        packages={k:version(k) for k in ('scikit-learn','numpy','pandas','scipy','joblib')},
        threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','PYTHONHASHSEED')},
        hardware=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),platform.machine())))


def completed(root,stage):
    for p in sorted(root.glob(stage+'-*')):
        if not (p/'terminal.json').exists(): continue
        term=read(p/'terminal.json')
        if term['status']=='complete':
            if not all(sha(p/k)==v for k,v in term['outputs'].items()):
                raise ValueError('published evidence changed '+str(p))
            return p
    return None


def save_ledger(path,rows,data):
    import numpy as np
    with path.open('xb') as f:
        np.savez_compressed(f,record=rows,label=data['label'],window=data['window'],
                            available=data['available'],complete_days=list(data['complete_days']))


def historical_run(path,baseline,with_value):
    import numpy as np
    from .data import historical
    from .policy import replay
    from .analysis import headline
    from .verify import check_reference,validate
    data=historical()
    rows,stream=replay(data,with_value,path/"boundary.checkpoint" if with_value else None)
    save_ledger(path/'ledger.npz',rows,data)
    if not with_value:
        validate(rows,data,{},False)
        return check_reference(rows,data,stream.first_ready)
    with np.load(baseline/'ledger.npz') as z:
        prior=z['record']
        if not all(np.array_equal(prior[k],rows[k]) for k in ('id','time','A','B','left_A','left_B')):
            raise ValueError('baseline prefix changed')
    write(path/'fits.json',stream.fits)
    return dict(comparisons=headline(rows,data),first_ready=stream.first_ready)


def independent(path,attempt):
    import numpy as np
    from .data import historical
    from .analysis import audit
    data=historical()
    with np.load(attempt/'ledger.npz') as z:
        for k in ('window','label','available'):
            if not np.array_equal(data[k],z[k],equal_nan=True): raise ValueError('ledger source '+k)
        report,pairs=audit(z['record'],data,read(attempt/'fits.json'),read(attempt/'result.json')['comparisons'])
    for arm,events in pairs.items():
        with (path/('pairs_'+arm+'.csv')).open('x',newline='') as f:
            fields=['day','window','added_id','left','future_id','added_label','displaced_label','prior_collision_days','raw_prior_collision_days','q']
            if arm=='B':fields+=['V_reviews_added','V_preserves_displaced']
            wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(events)
    return report


def measure(attempt):
    import joblib
    import numpy as np
    from time import perf_counter
    from e7.data import ieee,binding,manifest_from
    frozen=KO/'frozen_7.joblib'
    if sha(frozen)!=read(KO/'terminal.json')['outputs'][frozen.name]:raise ValueError('model identity')
    scorer=joblib.load(frozen)['models']['rare64']
    frame=ieee(binding(manifest_from(ROOT/'docs/E7_INPUTS.json'),'ieee')).set_index('TransactionID')
    with np.load(attempt/'ledger.npz') as z:
        r=z['record'];mask=r['rare_read'];subset=frame.loc[r['id'][mask]]
        if not np.array_equal(subset.TransactionDT,r['time'][mask]):raise ValueError('timing cohort')
        begin=perf_counter()
        scores=scorer.score(subset)
        elapsed=perf_counter()-begin
        err=np.max(np.abs(scores-r['rare'][mask]))
        if err>1e-12:raise ValueError('frozen rare64 score mismatch')
        return dict(model_sha256=sha(frozen),model='rare64',rows=len(subset),batch_invocations=1,
                    wall_seconds=elapsed,seconds_per_row=elapsed/len(subset),max_error=err,
                    timing_scope='local CPU batch encoding, HGB and frozen calibration; excludes I/O',
                    replay_rare_executions=0,live_device_observations=0,unit_prices=None)


def dispatch(stage,path,deps):
    if stage=='freeze':return freeze()
    if stage=='synthetic':
        from .synthetic import exercise
        return exercise()
    if stage in ('baseline','historical'):
        return historical_run(path,deps.get('baseline'),stage=='historical')
    if stage=='verify':return independent(path,deps['historical'])
    if stage=='cost':return measure(deps['historical'])
    from .report import make_report
    return make_report(path,deps)


def main(argv=None):
    p=argparse.ArgumentParser(prog='G6 E8')
    p.add_argument('stage',choices=('dry-run',*STAGES),default='dry-run',nargs='?')
    p.add_argument('--output',type=Path,default=ROOT/'results/e8')
    args=p.parse_args(argv)
    if args.stage=='dry-run':
        print(json.dumps(dict(settings=SETTINGS,transaction_reads=0,writes=0,submissions=0),default=list))
        return
    os.umask(0o077)
    args.output.mkdir(exist_ok=True,parents=True)
    with (args.output/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        fingerprint=hashlib.sha256(json.dumps(sources(),sort_keys=True).encode()).hexdigest()
        root=args.output/('slot-'+fingerprint[:16])
        root.mkdir(exist_ok=True)
        if args.stage=='historical':
            for reg in args.output.rglob('historical-*/registered.json'):
                term=reg.parent/'terminal.json'
                if reg.parent.parent!=root and (not term.exists() or read(term)['status']=='complete'):
                    raise ValueError('a different E8 revision already opened the historical comparison')
        # A previously dead worker releases flock. Preserve any unfinished attempt.
        for reg in root.glob('*/registered.json'):
            if not (reg.parent/'terminal.json').exists():
                write(reg.parent/'terminal.json',dict(status='interrupted',reason='exclusive lock reacquired before terminal receipt'))
        deps={k:completed(root,k) for k in DEPS[args.stage]}
        if not all(deps.values()):
            raise ValueError('required earlier E8 receipts missing '+str([k for k,v in deps.items() if not v]))
        previous=completed(root,args.stage)
        freeze_path=deps.get('freeze',previous if args.stage=='freeze' else None)
        if freeze_path and sources()!=read(freeze_path/'result.json')['sources']:
            raise ValueError('frozen code/config differs; preserve existing campaign and use a new preregistration root')
        if previous:
            print(json.dumps(dict(stage=args.stage,attempt=str(previous),status='complete',reused=True)));return
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        path=Path(tempfile.mkdtemp(prefix=args.stage+'-'+stamp+'-',dir=root))
        write(path/'registered.json',dict(stage=args.stage,dependencies={k:str(v.resolve()) for k,v in deps.items()},sources=sources()))
        try:
            result=dispatch(args.stage,path,deps)
            write(path/'result.json',result)
            write(path/'terminal.json',dict(status='complete',outputs={f.name:sha(f) for f in path.iterdir() if f.is_file()}))
        except BaseException as e:
            write(path/'terminal.json',dict(status='interrupted' if isinstance(e,KeyboardInterrupt) else 'failed',reason=str(e),error=type(e).__name__))
            raise
        print(json.dumps(dict(stage=args.stage,attempt=str(path),status='complete',reused=False)))
