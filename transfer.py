"""Exploratory gap and target diagnostics; independently rescore every primary edit checkpoint."""
from run_llm import panel, OUT, SPLITS
from run import targets, edit, SPLITS as digit_splits
from pathlib import Path
import csv
import numpy as np

def check(task):
    llm=task=='mmlu'
    root=OUT if llm else Path('results')
    splits=SPLITS if llm else digit_splits
    scores={}
    with (root/'scores.csv').open() as f:
        for r in csv.DictReader(f):
            if r.get('scenario','main')!='main' or r.get('task',task)!=task: continue
            if int(r['budget'])!=(70 if llm else 50) or r['method'] not in ('random','edit'): continue
            scores[int(r['seed']),r['builders'],int(r['round'])]=float(r['agree'])
    assert len(scores)==len(splits)*12*11
    data=[]
    pairs=[]
    for seed in range(12):
        if llm:
            raw,ref=panel('main',seed)
            groups=np.repeat(np.arange(8),2)
        else:
            z=np.load(root/f'{task}-{seed}.npz')
            raw,ref=z['responses'].astype(float),z['audit']
            groups=np.repeat(np.arange(6),5)
        for split in splits:
            build=np.isin(groups,split)
            x=raw[:,:,build]
            u,v=targets(x)
            target=(u+v).mean(0)/2
            a=ref[~build]
            i,j=np.triu_indices(len(a),1)
            direction=a[i]>a[j]
            gaps=abs(a[i]-a[j])*100
            assert gaps.min()>1e-10
            previous=None
            swaps=0
            first=None
            loss=np.inf
            for step,ids in enumerate(edit(x,target,5)):
                assert all(len(set(row))==5 for row in ids)
                if previous is not None:
                    swaps+=np.sum(ids!=previous)
                previous=ids
                means=raw[np.arange(len(x))[:,None],ids].mean((0,1))
                current=np.square(means[build]-target).mean()
                assert current<=loss+1e-12
                loss=current
                b=means[~build]
                credit=np.where(b[i]==b[j],.5,(b[i]>b[j])==direction)
                assert abs(credit.mean()-scores[seed,''.join(map(str,split)),step])<1e-10
                if first is None: first=credit
            pairs.extend(zip(gaps,first,credit))
            data.append([abs(target-u.mean(0)).mean()*100,swaps,100*(1-(ids<5).mean())])
    print(task,len(scores),'checkpoints passed')
    gaps,random,last=np.asarray(pairs).T
    for lo,hi in [(0,2),(2,5),(5,10),(10,101)]:
        mask=(gaps>=lo)&(gaps<hi)
        yield [task,lo,mask.sum(),*[f'{v:.5f}' for v in (
            mask.mean()*100,random[mask].mean()*100,last[mask].mean()*100,
            (last[mask]-random[mask]).mean()*100)]]
    print(task,'target shift, swaps, replaced %:',np.mean(data,0))
    diagnostics.append([task,*np.mean(data,0)])
diagnostics=[]
with (OUT/'gap.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('task lower_gap_pp pairs share_pct random_pct edit_pct delta_pp'.split())
    for task in ('optdigits','pendigits','mmlu'):
        w.writerows(check(task))
with (OUT/'changes.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('task mean_abs_target_shift_pp mean_swaps replaced_pct'.split())
    w.writerows(diagnostics)

# Hold the four audit-gap weights fixed across tasks. This uses no fitting.
with (OUT/'gap.csv').open() as f:
    rows=list(csv.DictReader(f))
w=np.array([float(r['share_pct'])/100 for r in rows]).reshape(3,4)
d=np.array([float(r['delta_pp']) for r in rows]).reshape(3,4)
with (OUT/'standardized.csv').open('w',newline='') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow(['task','Optdigits_weights','Pendigits_weights','MMLU_weights','equal_weights'])
    for name,values in zip(('optdigits','pendigits','mmlu'),np.column_stack([d@w.T,d.mean(1)])):
        writer.writerow([name,*[f'{v:.5f}' for v in values]])
