"""Exploratory diagnostics at 50 items. Uses only saved response matrices."""
import csv
import numpy as np
from pathlib import Path
from run import SPLITS, URL, targets, edit, metrics, greedy
root=Path('results')
with (root/'diagnostics.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('task seed builders random edit greedy resolved_win resolved_loss introduced_win introduced_loss net_flip within_random within_edit cross_random cross_edit edit_calibrated_mae greedy_calibrated_mae'.split())
    for task in URL:
        for seed in range(12):
            rec=np.load(root/f'{task}-{seed}.npz')
            raw,ref=rec['responses'].astype(float),rec['audit']
            for fam in SPLITS:
                family=np.repeat(np.arange(6),5)
                build=np.isin(family,fam)
                x=raw[:,:,build]
                goal=np.mean(targets(x),axis=(0,1))
                path=list(edit(x,goal,5))
                ref15=ref[~build]
                i,j=np.triu_indices(15,1)
                r=ref15[i]-ref15[j]
                keep=np.abs(r)>1e-12
                same=(family[~build][i]==family[~build][j])[keep]
                def measure(ids):
                    b=raw[np.arange(10)[:,None],ids].mean((0,1))
                    pred=b[~build]
                    order=np.sign((pred[i]-pred[j])[keep])*np.sign(r[keep])
                    # Offset only. It cancels from every pairwise difference.
                    offset=(x.mean((0,1))-b[build]).mean()
                    return order,abs(pred+offset-ref15).mean()
                a,_=measure(path[0])
                b,error=measure(path[-1])
                c,gerror=measure(greedy(x,goal,5))
                def rate(order): return (1+order.mean())/2
                def cell(s,t): return ((a==s)&(b==t)).mean()
                changes=[cell(0,1),cell(0,-1),cell(1,0),cell(-1,0),cell(-1,1)-cell(1,-1)]
                u,v,h,l,q=changes
                assert abs((u-v-h+l)*.5+q-rate(b)+rate(a))<1e-10
                w.writerow([task,seed,''.join(map(str,fam)),rate(a),rate(b),rate(c),*changes,
                            rate(a[same]),rate(b[same]),rate(a[~same]),rate(b[~same]),error,gerror])
with (root/'diagnostics.csv').open() as f:
    rows=list(csv.DictReader(f))
with (root/'diagnostic_means.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    keys=list(rows[0])[3:]
    w.writerow(['task']+keys)
    for task in URL:
        w.writerow([task]+[f"{100*np.mean([float(r[k]) for r in rows if r['task']==task]):.5f}" for k in keys])
