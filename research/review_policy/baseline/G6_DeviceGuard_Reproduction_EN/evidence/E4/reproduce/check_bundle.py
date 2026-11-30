"""Validate the delivered aggregate evidence without the transaction datasets."""
import hashlib,json
from pathlib import Path
from zipfile import ZipFile

root=Path(__file__).resolve().parent.parent
def get(name):return json.loads((root/'data'/(name+'.json')).read_text())
for line in (root/'SHA256SUMS').read_text().splitlines():
    dig,fn=line.split('  ',1)
    assert hashlib.sha256((root/fn).read_bytes()).hexdigest()==dig,fn
n=get('native');e=get('external');r=get('routing');g=get('diagnostics');s=get('calibration_sensitivity')
w={**n['windows'],'external':e['test']}
assert len(w)==8 and g['independent_primary_replay_exact']
for name,z in w.items():
    rows=z['daily']
    assert sum(d['n'] for d in rows)==z['rows']
    assert sum(d['fraud'] for d in rows)==z['fraud']
    for arm,v in z['arms'].items():
        for key in ('review','tp','fp','fn','blocked','blocked_tp'):
            assert sum(d['arms'][arm][key] for d in rows)==v[key],(name,arm,key)
        assert v['review']==v['tp']+v['fp'] and v['tp']+v['fn']==z['fraud']
        assert v['loss']==v['fp']+5*v['fn']
        assert all(d['arms'][arm]['review']<=d['capacity'] for d in rows)
    for pair,d in z['paired'].items():
        a,b=pair.split('-')
        assert d['loss']==z['arms'][a]['loss']-z['arms'][b]['loss']==d['review']-6*d['tp']
        assert d['gained']['tp']-d['displaced']['tp']==d['tp']
        assert d['gained']['n']-d['displaced']['n']==d['review']
    for lag,a in s[name].items():
        base=z['arms']['B'];dv=a['difference_vs_B']
        assert a['tp']-base['tp']==dv['tp'] and a['reviews']-base['review']==dv['reviews']
        assert a['loss']-base['loss']==dv['loss']==dv['reviews']-6*dv['tp']
for name,z in r['roles'].items():
    assert sum(z['daily_matched_review_counts'])==z['base']['reviews']
    for cc in z['clocks'].values():
        forced=set()
        for k,v in cc['arms'].items():
            if '/selective/' not in k:forced.add(v['calls'])
            assert v['reviews']==z['base']['reviews'] and 0<=v['used']<=v['timely']<=v['calls']
            assert v['added']-v['displaced']==v['rank_tp']-z['base']['rank_tp']
        assert forced=={4724}
for k,v in r['history'].items():
    base=v['arms']['current14']
    assert all(a['k']==590 and a['tp']-base['tp']==a['gained']-a['lost'] for a in v['arms'].values())
future=g['official_future_unlabelled']
assert future['official_rows']==future['warmup']+future['evaluated']==506691
assert not future['target_available'] and sum(a['transactions'] for a in future['daily'])==future['evaluated']
for k,v in future['arms'].items():
    assert v['tp'] is None and v['fp'] is None and v['loss'] is None
    assert sum(d['review'][k] for d in future['daily'])==v['reviews'] and all(d['review'][k]<=d['cap'] for d in future['daily'])
for pair,v in future['comparisons'].items():
    a,b=pair.split('-')
    assert v['added']-v['displaced']==v['delta_review']==future['arms'][a]['reviews']-future['arms'][b]['reviews']
assert all(a['prefix_check'] for name,a in w.items() if name in ('external','refit3','refit4','refit5','final'))
assert hashlib.sha256((root/'reproduce/protocol.json').read_bytes()).hexdigest()=='93967397ee0e256122fe191b4088123eabf2979c54aa13695fd57dbc250f09e4'
print('Verified file digests, eight labelled windows, three routing windows and official future workload.')

