"""Locked 70-question confirmation, using 256 new random partitions."""
from revise import panel, SPLITS, DEST, coverage, edit, targets, metrics
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import csv, argparse

NAMES=['random','mixed','revised','fixed']
FIELDS=['agree','ties','mae','wide','calibrated','bias','replaced']
SEEDS=range(2000,2256)
def one(seed):
    x0,ref=panel('main',seed)
    results=[]
    row=np.arange(14)[:,None]
    for split in SPLITS:
        builders=np.isin(np.repeat(np.arange(8),2),split)
        x=x0[:,:,builders]
        u,v=targets(x)
        target=(u+v).mean(0)/2
        sets=[np.tile(np.arange(5),(14,1)),list(edit(x,target,5))[-1],
              coverage(x,5,True)[0],coverage(x,5,False)[0]]
        # Independent implementation of the fixed gate as a single stable pass.
        voters=sorted(range(8),key=lambda i:-x[:,:,i].sum())[:2]
        covered=x[:,:,voters].max(2)
        for j in range(14):
            want=list(np.flatnonzero(covered[j]))[:5]
            if len(want)==5: assert sorted(sets[-1][j])==want
        rec=[]
        for ids in sets:
            b=x0[row,ids].mean((0,1))
            a=ref[~builders]
            z=b[~builders]
            adj=np.clip(x.mean()+.8*(z-b[builders].mean()),0,1)
            agr,ties,mae,wide,count=metrics(a,z)
            assert count==28
            rec.append([agr,ties,mae,wide,np.abs(adj-a).mean(),(z-a).mean(),(ids>=5).mean()])
        results.append(rec)
    return results

def summarize(data):
    assert data.shape==(256,70,4,7) and np.isfinite(data).all()
    means=data.mean(1)*100
    draws=np.random.default_rng(448).integers(0,len(data),(10000,len(data)))
    with (DEST/'confirmation.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['policy',*FIELDS])
        for name,values in zip(NAMES,means.mean(0)):
            w.writerow([name,*[f'{v:.6f}' for v in values]])
    with (DEST/'contrasts.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('policy minus metric mean low high positive_draws'.split())
        for j,k in [(3,1),(3,0),(3,2),(2,1),(2,0),(1,0)]:
            for i,key in enumerate(FIELDS):
                d=means[:,j,i]-means[:,k,i]
                lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5])
                w.writerow([NAMES[j],NAMES[k],key,*[f'{v:.6f}' for v in (d.mean(),lo,hi)],(d>1e-9).sum()])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--summary-only',action='store_true')
    args=ap.parse_args()
    DEST.mkdir(exist_ok=True)
    path=DEST/'confirmation.npz'
    if not args.summary_only:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            data=np.array(list(ex.map(one,SEEDS)))
        np.savez_compressed(path,scores=data,seed=list(SEEDS),splits=SPLITS,policy=NAMES,metric=FIELDS)
    summarize(np.load(path)['scores'])
