"""MMLU-Pro replay. No generative inference. Run from the repository root."""
from run import forms, metrics
import itertools, csv, argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

OUT=Path('llm_results')
SPLITS=list(itertools.combinations(range(8),4))
SCENARIOS={'main':(60,(2,5,10)),'small':(20,(5,)),'valid':(20,(5,))}
def panel(scenario,seed):
    archive=np.load(OUT/'responses.npz',allow_pickle=False)
    subjects,mat=archive['subjects'],archive['matrix']
    groups=archive['groups']
    assert (groups[::2]==groups[1::2]).all() and len(set(groups))==8
    if scenario=='valid':
        ok=(mat>=0).all(1)
        mat,subjects=mat[ok],subjects[ok]
    n=SCENARIOS[scenario][0]
    rng=np.random.default_rng(202600+seed)
    blocks=[rng.permutation(np.flatnonzero(subjects==c)) for c in np.unique(subjects)]
    pool=np.stack([a[:n] for a in blocks])
    assert pool.shape==(14,n)
    audit=np.concatenate([a[n:] for a in blocks])
    assert not np.intersect1d(audit,pool).size
    assert len(np.unique(np.r_[pool.ravel(),audit]))==len(mat)
    ref=np.mean([(mat[a[n:]]==1).mean(0) for a in blocks],0)
    return (mat[pool]==1).astype(float),ref

def evaluate(job):
    scenario,seed=job
    raw,ref=panel(scenario,seed)
    rows=[]
    g=np.repeat(np.arange(8),2)
    i,j=np.triu_indices(8,1)
    for split in SPLITS:
        build=np.isin(g,split)
        x=raw[:,:,build]
        a=ref[~build]
        group=g[~build]
        same=group[i]==group[j]
        dif=a[i]-a[j]
        keep=np.abs(dif)>1e-12
        for k in SCENARIOS[scenario][1]:
            for policy,step,ids,target in forms(x,k):
                assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
                scores=raw[np.arange(len(raw))[:,None],ids].mean((0,1))
                b=scores[~build]
                credit=(1+np.sign(dif)*np.sign(b[i]-b[j]))/2
                within=credit[keep & same].mean()
                across=credit[keep & ~same].mean()
                loss=np.mean((scores[build]-target)**2)
                rows.append([scenario,seed,''.join(map(str,split)),14*k,policy,step,
                             *metrics(a,b),within,across,loss])
    return rows

def main(workers):
    jobs=list(itertools.product(SCENARIOS,range(12)))
    with ProcessPoolExecutor(max_workers=workers) as executor, (OUT/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('scenario seed builders budget method round agree ties mae wide pairs within across loss'.split())
        for job,rows in zip(jobs,executor.map(evaluate,jobs)):
            print(*job,len(rows),flush=True)
            writer.writerows(rows)
            f.flush()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    main(p.parse_args().workers)
