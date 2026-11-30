"""Read current G6 artifacts and configured manager interfaces, without dispatching jobs."""
import csv
import os
from pathlib import Path
import platform
import pandas as pd
from e8.runner import read,sha
from e8.verify import require
from .config import ROOT

FOLLOW=ROOT/'results/e7/followup-RMkQmQ3M'
EXPORT=ROOT/'results/e7/20261128T151613Z-ycg8l5ze'
PARITY=ROOT/'results/e7/20261128T082655Z-fki4b_6j'


def manager():
    state=Path.home()/'project11-control/v2_2'
    admin=Path('/mnt/project11/00_Admin')
    queue=admin/'Execution_Manager/EXPERIMENT_QUEUE.json'
    scheduler=admin/'Execution_Manager_v2_2/scheduler.py'
    jid='G6-E7-parity'
    plan=read(state/'latest.json')
    lookup=lambda values:[v for v in values if v.get('job')==jid]
    before=lookup(plan['jobs'])
    queue_source=queue if queue.is_file() else state/'staged/g1-e5-checkpoint-08e34fc/pre-activation/legacy-queue.json'
    queued=read(queue_source)
    rows=queued['jobs'] if isinstance(queued,dict) else queued
    reg=next(v for v in rows if v['id']==jid)
    start=read(PARITY/'start.json')
    terminal=read(PARITY/'terminal.json')
    require(terminal['status']=='complete' and start['stage']=='parity' and start['mode']=='run' and
            all(sha(PARITY/k)==v for k,v in terminal['outputs'].items()),'parity provenance')
    code=scheduler.read_text()
    require('("plan","tick","run","approve","recover")' in code and 'def completed(job,jobs)' in code,
            'manager API changed; inspect supported existing-result adoption')
    after=lookup(read(state/'latest.json')['jobs'])
    return dict(before=before,after=after,observed_at=plan['at'],registered=reg,
                registrations_present=(state/'registrations'/(jid+'.json')).exists(),
                manager_receipt_links=[str(p) for base in (state,state.parent) for p in (base/'receipts').glob('*.json')
                                    if read(p).get('job_id',read(p).get('job'))==jid],
                performance_experiments_allowed=plan['performance_experiments_allowed'],
                g6_placements=[v for v in plan['placements'] if 'G6' in str(v)],
                supervisor_source=str(scheduler),source_sha256=sha(scheduler),queue_source=str(queue_source),active_queue_readable=queue_source==queue,queue_sha256=sha(queue_source),
                published_parity=dict(path=str(PARITY),outputs=terminal['outputs'],terminal_sha256=sha(PARITY/'terminal.json')),
                supported_actions=['plan','tick','run','approve','recover'],existing_result_import=False,changes=0,
                handoff=dict(source_job=jid,expected_head=start['environment']['values']['git_head'],
                             original_argv=['bash','scripts/start.sh','e7','run','--stage','parity','--manifest','docs/E7_INPUTS.json'],
                             success_marker=str(PARITY/'terminal.json'),success_sha256=sha(PARITY/'terminal.json'),
                             receipt_fields=['job_id or job','head','status=complete','success_marker','success_sha256'],
                             status='requires official manager-owned receipt association; no replay'))


def check():
    from e7.deployment import native_check,device_recount
    manifest=read(FOLLOW/'native-input.json')
    fixtures=FOLLOW/'fixtures.csv'
    for k,p in [('export',EXPORT/'export.json'),('fixtures',fixtures)]:
        require(sha(p)==manifest['inputs'][k]['sha256'],'native binding '+k)
    term=read(EXPORT/'terminal.json')
    require(term['status']=='complete' and all(sha(EXPORT/k)==v for k,v in term['outputs'].items()),'export terminal')
    f=pd.read_csv(fixtures)
    require(len(f)==256 and not f.fixture_id.duplicated().any(),'fixture cohort')
    native=dict(observations=0,status='requires compatible macOS Core ML runtime')
    if platform.system()=='Darwin':
        native=native_check(EXPORT,f)
    roots=[ROOT/'results/e7',ROOT/'data',ROOT/'docs',Path.home()/'g6/runs',Path('/mnt/e/G6_DeviceGuard'),
           Path('/mnt/project11/01_Projects/G6_DeviceGuard-Review'),Path('/mnt/project11/05_Results/G6'),
           Path('/mnt/project11/02_Data/restricted'),Path('/mnt/project11/02_Data/manifests'),
           Path('/mnt/project11/08_Exports/resume'),Path('/mnt/project11/08_Exports/releases')]
    candidates=[];csv_count=0
    schema={'fixture_id','export_sha256','device','os_version','margin','action','elapsed_ms','scope'}
    for root in roots:
        for folder,sub,files in os.walk(root):
            sub[:]=[s for s in sub if not s.startswith('.')]
            for name in files:
                if not name.lower().endswith('.csv'):
                    continue
                p=Path(folder)/name
                with p.open(encoding='utf-8-sig',errors='replace') as src:
                    header=set(next(csv.reader([src.readline(16384)])))
                csv_count+=1
                if schema<=header:
                    candidates.append(p)
    device=[]
    for p in candidates:
        trace=pd.read_csv(p)
        if set(trace.export_sha256)=={sha(EXPORT/'export.json')} and set(trace.fixture_id)==set(f.fixture_id):
            device.append(dict(path=str(p),sha256=sha(p),result=device_recount(EXPORT,f,trace)))
    resume=dict(native=[
        'py=${G6_MAIN_PYTHON:-python3}',
        'tmp=$(mktemp -d)',
        '"$py" scripts/e7_bind.py --out "$tmp/native.json" --export-dir results/e7/20261128T151613Z-ycg8l5ze --fixtures results/e7/followup-RMkQmQ3M/fixtures.csv --scorer S2',
        'G6_MAIN_PYTHON="$py" bash scripts/start.sh e7 run --stage native --manifest "$tmp/native.json"'],
        device=[
        'py=${G6_MAIN_PYTHON:-$HOME/g6/envs/main/bin/python}',
        'tmp=$(mktemp -d)',
        '"$py" scripts/e7_bind.py --out "$tmp/device.json" --export-dir results/e7/20261128T151613Z-ycg8l5ze --fixtures results/e7/followup-RMkQmQ3M/fixtures.csv --device-trace "${G6_DEVICE_TRACE:?set to measured CSV path}" --scorer S2',
        'G6_MAIN_PYTHON="$py" bash scripts/start.sh e7 run --stage device --manifest "$tmp/device.json"'])
    return dict(host=platform.platform(),native=native,device=device,device_observations=sum(x['result']['rows'] for x in device),
                csv_headers_checked=csv_count,trace_candidates=len(candidates),roots=[str(p) for p in roots if p.is_dir()],
                fixture_rows=len(f),fixture_sha256=sha(fixtures),export_sha256=sha(EXPORT/'export.json'),resume=resume,manager=manager())
