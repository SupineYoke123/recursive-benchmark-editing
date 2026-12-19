"""Coverage-guided benchmark revision on the fixed MMLU-Pro response matrix."""
from run_llm import panel, SPLITS
from run import targets, edit, metrics
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import argparse, csv, gzip
from pathlib import Path

DEST=Path("revision")
DEV=range(12)
TEST=range(1000,1064)

def coverage(x,k,dynamic=True):
    """Only binary builder responses enter this function. Each row is one subject."""
    ns,n,m=x.shape
    row=np.arange(ns)
    ids=np.tile(np.arange(k),(ns,1))
    available=np.ones((ns,n),bool)
    available[:,:k]=False
    pool=x.mean((0,1))
    used=0
    for _ in range(10):
        current=x[row[:,None],ids].mean((0,1))
        quality=(pool+current)/2 if dynamic else pool
        top=np.argsort(-quality,kind='stable')[:2]
        covered=x[:,:,top].max(2)>0
        live=covered[row[:,None],ids]
        candidates=available & covered
        change=(~live.all(1)) & candidates.any(1)
        if not change.any():
            break
        selected=row[change]
        old=live.argmin(1)[change]
        new=candidates.argmax(1)[change]
        ids[selected,old]=new
        available[selected,new]=False
        used+=1
    return ids,used

def evaluate(seed):
    rows=[]
    for scenario in (['main','valid'] if seed in TEST else ['main']):
        raw,ref=panel(scenario,seed)
        for split in SPLITS:
            build=np.isin(np.repeat(np.arange(8),2),split)
            x=raw[:,:,build]
            u,v=targets(x)
            target=(u+v).mean(0)/2
            for k in ([2,5,10] if scenario=='main' and seed in TEST else [5]):
                methods={'random':(np.tile(np.arange(k),(14,1)),0),
                         'mixed':(list(edit(x,target,k))[-1],10),
                         'fixed':coverage(x,k,False),
                         'revised':coverage(x,k,True)}
                for policy,(ids,sweeps) in methods.items():
                    assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
                    b=raw[np.arange(14)[:,None],ids].mean((0,1))
                    z=b[~build]
                    audit=ref[~build]
                    adjusted=np.clip(u.mean()+.8*(z-b[build].mean()),0,1)
                    rows.append(['test' if seed in TEST else 'dev',seed,scenario,14*k,
                                 ''.join(map(str,split)),policy,*metrics(audit,z),
                                 abs(adjusted-audit).mean(),(z-audit).mean(),sweeps,(ids>=k).sum()])
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    DEST.mkdir(exist_ok=True)
    with gzip.open(DEST/'scores.csv.gz','wt',newline='') as f, ProcessPoolExecutor(max_workers=args.workers) as ex:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('phase seed scenario budget builders policy agree ties mae wide pairs calibrated bias sweeps replacements'.split())
        for seed,rows in zip([*DEV,*TEST],ex.map(evaluate,[*DEV,*TEST])):
            writer.writerows(rows)
            print(seed,len(rows),flush=True)
