"""Offline regression tests for the distributed measurements."""
import csv, itertools
from pathlib import Path
import numpy as np
from run import edit, targets, metrics, SPLITS, URL
root=Path("results")
with (root/"scores.csv").open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==24480
index={(r['task'],int(r['seed']),r['builders'],int(r['budget']),r['method'],int(r['round'])):r for r in rows}
assert len(index)==len(rows)
assert metrics(np.array([1.,.5,0]),np.array([.2,.2,.1]))[0]==(1+2/3)/2
for task in URL:
    for seed in range(12):
        rec=np.load(root/f'{task}-{seed}.npz')
        raw,ref=rec['responses'].astype(float),rec['audit']
        assert raw.shape==(10,60,30) and len(np.unique(rec['pool']))==600
        for fam in SPLITS:
            build=np.isin(np.repeat(np.arange(6),5),fam)
            x=raw[:,:,build]
            goal=np.mean(targets(x),axis=(0,1))
            last=np.inf
            for step,ids in enumerate(edit(x,goal,5)):
                assert all(len(set(row))==5 for row in ids)
                b=raw[np.arange(10)[:,None],ids].mean((0,1))
                loss=np.mean((b[build]-goal)**2)
                assert loss<=last+1e-12
                last=loss
                ref15=ref[~build]
                scores=b[~build]
                credits=[.5 if scores[i]==scores[j] else float((scores[i]>scores[j])==(ref15[i]>ref15[j]))
                         for i,j in itertools.combinations(range(15),2) if abs(ref15[i]-ref15[j])>1e-12]
                r=index[task,seed,''.join(map(str,fam)),50,'edit' if step else 'random',step]
                assert abs(np.mean(credits)-float(r['agree']))<1e-12
                assert abs(float(r['loss'])-loss)<1e-12
                assert len(credits)==int(r['pairs'])
print('PASS: 24,480 unique records; 5,280 primary checkpoints independently rescored.')
