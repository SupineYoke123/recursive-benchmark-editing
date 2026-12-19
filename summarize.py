"""Summarize the complete 12-seed run. All performance measures in percent."""
from pathlib import Path
import csv
from collections import defaultdict
import numpy as np
root=Path("results")
groups=defaultdict(dict)
with (root/"scores.csv").open() as f:
    for r in csv.DictReader(f):
        key=(r["task"],int(r["budget"]),r["method"],int(r["round"]))
        unit=(int(r["seed"]),r["builders"])
        assert unit not in groups[key]
        groups[key][unit]=[100*float(r[m]) for m in ("agree","ties","mae","wide")]+[1e4*float(r["loss"])]
assert len(groups)==102
def matrix(k):
    assert len(groups[k])==240
    return np.array([groups[k][u] for u in sorted(groups[k])]).reshape(12,20,5)
draws=np.random.default_rng(448).integers(0,12,size=(10000,12))
def interval(d):
    return np.percentile(d.mean(1)[draws].mean(1),[2.5,97.5])
with (root/'summary.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('task budget method round agreement ties mae wide loss_x10000 delta_random low high'.split())
    for k in sorted(groups):
        a=matrix(k)
        d=a[:,:,0]-matrix((*k[:2],"random",0))[:,:,0]
        w.writerow([*k,*[f"{v:.5f}" for v in [*a.mean((0,1)),d.mean(),*interval(d)]]])
with (root/'paired.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('task budget edit_minus mean low high positive_seeds positive_splits'.split())
    for k in sorted(groups):
        if k[2]=="edit": continue
        d=matrix((*k[:2],"edit",10))[:,:,0]-matrix(k)[:,:,0]
        w.writerow([*k[:3],*[f'{v:.5f}' for v in (d.mean(),*interval(d))],(d.mean(1)>0).sum(),(d.mean(0)>0).sum()])
