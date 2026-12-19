"""Recheck the original samples, compute all paired contrasts and rescore new forms."""
from revise import DEST, DEV, TEST, SPLITS, coverage, panel
from collections import defaultdict
import numpy as np
import csv, gzip
from itertools import combinations

fields='agree ties mae wide calibrated bias sweeps replacements'.split()
by=defaultdict(dict)
with gzip.open(DEST/'scores.csv.gz','rt') as f:
    for r in csv.DictReader(f):
        key=r['phase'],r['scenario'],int(r['budget']),r['policy']
        unit=int(r['seed']),r['builders']
        assert unit not in by[key] and int(r['pairs'])==28
        by[key][unit]=[float(r[k])*(100 if j<6 else 1) for j,k in enumerate(fields)]
assert len(by)==20
with open('llm_results/scores.csv') as f:
    for r in csv.DictReader(f):
        if r['scenario']=='main' and r['budget']=='70' and (r['method'],r['round']) in [('random','0'),('edit','10')]:
            pol='mixed' if r['method']=='edit' else 'random'
            actual=by['dev','main',70,pol][int(r['seed']),r['builders']]
            np.testing.assert_allclose(actual[:4],[float(r[k])*100 for k in fields[:4]],atol=1e-9,rtol=0)
def values(k):
    n=len(DEV) if k[0]=='dev' else len(TEST)
    assert len(by[k])==70*n
    a=np.array([by[k][u] for u in sorted(by[k])]).reshape(n,70,-1)
    assert np.isfinite(a).all()
    return a

with (DEST/'summary.csv').open('w',newline='') as f, (DEST/'paired.csv').open('w',newline='') as g:
    a,b=csv.writer(f,lineterminator='\n'),csv.writer(g,lineterminator='\n')
    a.writerow(['phase','scenario','budget','policy',*fields])
    b.writerow('phase scenario budget revised_minus metric mean low high positive_draws'.split())
    for k in sorted(by):
        m=values(k)
        a.writerow([*k,*[f'{v:.6f}' for v in m.mean((0,1))]])
        if k[-1]=='revised' or k[0]=='dev':continue
        d=(values((*k[:3],'revised'))-m).mean(1)
        indices=np.random.default_rng(448).integers(0,len(d),(10000,len(d)))
        lo,hi=np.percentile(d[indices].mean(1),[2.5,97.5],axis=0)
        for j,metric in enumerate(fields[:6]):
            b.writerow([*k,metric,*[f'{v:.6f}' for v in (d[:,j].mean(),lo[j],hi[j])],int((d[:,j]>1e-9).sum())])
# Reconstruct the 70-question forms, with independent loop-based pair scoring.
for seed in TEST:
    raw,ref=panel('main',seed)
    for split in SPLITS:
        flag=np.isin(np.repeat(np.arange(8),2),split)
        ids,_=coverage(raw[:,:,flag],5)
        b=raw[np.arange(14)[:,None],ids].mean((0,1))
        z=b[~flag]
        t=ref[~flag]
        s=np.mean([0.5 if z[i]==z[j] else float((z[i]>z[j])==(t[i]>t[j])) for i,j in combinations(range(8),2)])
        got=by['test','main',70,'revised'][seed,''.join(map(str,split))]
        assert abs(got[0]-s*100)<1e-9 and abs(got[2]-100*np.mean(abs(z-t)))<1e-9
print('Passed: 1,680 original controls and 4,480 revised primary forms.')
