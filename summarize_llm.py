"""Paired estimates for the response replay. Rates in percent, differences in pp."""
from run_llm import OUT
from collections import defaultdict
import csv
import numpy as np

groups=defaultdict(dict)
measures='agree ties mae wide within across'.split()
with (OUT/'scores.csv').open() as f:
    for r in csv.DictReader(f):
        key=(r['scenario'],int(r['budget']),r['method'],int(r['round']))
        unit=(int(r['seed']),r['builders'])
        assert unit not in groups[key] and int(r['pairs'])==28
        groups[key][unit]=[100*float(r[k]) for k in measures]
assert len(groups)==85
def matrix(key):
    assert len(groups[key])==840
    a=np.array([groups[key][u] for u in sorted(groups[key])]).reshape(12,70,-1)
    assert np.isfinite(a).all()
    return a
draws=np.random.default_rng(448).integers(0,12,size=(10000,12))
def compare(d):
    low,high=np.percentile(d.mean(1)[draws].mean(1),[2.5,97.5])
    return [d.mean(),low,high]
with (OUT/'summary.csv').open('w',newline='') as f, (OUT/'paired.csv').open('w',newline='') as g:
    ws,wp=csv.writer(f,lineterminator='\n'),csv.writer(g,lineterminator='\n')
    ws.writerow('scenario budget method round'.split()+measures+['delta_random','low','high'])
    wp.writerow('scenario budget edit_minus metric mean low high positive_seeds positive_splits'.split())
    for k in sorted(groups):
        a=matrix(k)
        d=a[:,:,0]-matrix((*k[:2],'random',0))[:,:,0]
        ws.writerow([*k,*[f'{v:.6f}' for v in [*a.mean((0,1)),*compare(d)]]])
        if k[2]=='edit': continue
        diff=matrix((*k[:2],'edit',10))-a
        for j,name in enumerate(measures):
            d=diff[:,:,j]
            wp.writerow([*k[:3],name,*[f'{v:.6f}' for v in compare(d)],(d.mean(1)>0).sum(),(d.mean(0)>0).sum()])
