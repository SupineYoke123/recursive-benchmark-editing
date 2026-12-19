"""A closed-pool experiment on recursive test-form editing. Python 3.11+, NumPy."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse, csv, hashlib, itertools, io, urllib.request, zipfile
from pathlib import Path
import numpy as np

URL = dict(optdigits="80/optical+recognition+of+handwritten+digits",
           pendigits="81/pen+based+recognition+of+handwritten+digits")
HASH = {"optdigits.tes":"6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8",
        "optdigits.tra":"e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
        "pendigits.tes":"8bd03229c5c5291fefe43e45465dd948d2645bf23328b9d993e0b777666b2015",
        "pendigits.tra":"e2b9eb9f0d0467e2b64a4816a3420edf2b8043447576f4b84337aba44a9f97d3"}
FAMILIES = ("centroid","1nn","linear","rbf","relu","lda")
SIZES = (5,10,20,40,80)
SPLITS = list(itertools.combinations(range(6),3))

def load(task, ext):
    name = task+"."+ext
    path = Path("data")/name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen("https://archive.ics.uci.edu/static/public/"+URL[task]+".zip",timeout=90) as r:
            path.write_bytes(zipfile.ZipFile(io.BytesIO(r.read())).read(name))
    assert hashlib.sha256(path.read_bytes()).hexdigest()==HASH[name], name
    a = np.loadtxt(path, delimiter=",")
    return a[:,:-1]/(16 if task=="optdigits" else 100), a[:,-1].astype(int)

def d2(x,z):
    return np.maximum((x*x).sum(1)[:,None]+(z*z).sum(1)-2*x@z.T,0)

def predict(x,y,z,rng):
    one = np.eye(10)[y]
    mean = one.T@x / (len(y)/10)
    yield d2(z,mean).argmin(1)
    dist = d2(z,x)
    yield y[dist.argmin(1)]
    def ridge(a,b):
        return (b@np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@one)).argmax(1)
    yield ridge(x,z)
    scale = np.median(d2(x,x))
    gram = np.exp(-d2(x,x)/scale)
    yield (np.exp(-dist/scale)@np.linalg.solve(gram+.1*np.eye(len(y)),one)).argmax(1)
    w = rng.normal(size=(x.shape[1],256))/np.sqrt(x.shape[1])
    yield ridge(np.maximum(x@w,0),np.maximum(z@w,0))
    e = x-mean[y]
    coef = np.linalg.solve(e.T@e/len(y)+.02*np.eye(x.shape[1]),mean.T)
    yield (z@coef-.5*(mean*coef.T).sum(1)).argmax(1)

def panel(task,seed):
    x,y=load(task,"tra")
    z,t=load(task,"tes")
    rng=np.random.default_rng(202600+seed)
    train=np.array([rng.permutation(np.where(y==c)[0])[:80] for c in range(10)])
    pool=np.array([rng.permutation(np.where(t==c)[0])[:60] for c in range(10)])
    audit=np.setdiff1d(np.arange(len(t)),pool)
    assert len(audit)==len(t)-600 and not np.intersect1d(pool,audit).size
    mats=[]
    for k in SIZES:
        ix=train[:,:k].ravel()
        mats.append(np.stack(list(predict(x[ix],y[ix],z,rng))))
    correct=(np.stack(mats,axis=1).reshape(30,-1).T==t[:,None])
    ref=np.mean([correct[audit[t[audit]==c]].mean(0) for c in range(10)],0)
    return correct[pool].astype(float),ref,pool

def targets(x):
    p=x.mean(-1)
    w=p*(1-p)
    uniform=x.mean(1)
    s=w.sum(1,keepdims=True)
    tilted=np.divide((x*w[:,:,None]).sum(1),s,out=uniform.copy(),where=s>0)
    return uniform,tilted

def greedy(x,goal,k):
    # From scratch: one candidate per class per pass, no later revision.
    ids=np.empty((len(x),k),int)
    total=np.zeros(x.shape[-1])
    for j in range(k):
        for c in range(len(x)):
            loss=((total+x[c]-(j*len(x)+c+1)*goal)**2).sum(1)
            loss[ids[c,:j]]=np.inf
            i=loss.argmin()
            ids[c,j]=i
            total+=x[c,i]
    return ids

def edit(x,goal,k,frozen=False):
    ids=np.tile(np.arange(k),(len(x),1))
    r=x[np.arange(len(x))[:,None],ids].sum((0,1))-len(x)*k*goal
    initial=r.copy()
    yield ids.copy()
    for step in range(10):
        for c in range(len(x)):
            a=x[c,ids[c]]
            # Difference in squared residual for every remove/add pair.
            g=initial if frozen else r
            change=(x[c]@(2*g+1))[None,:]+(a@(1-2*g))[:,None]-2*(a@x[c].T)
            change[:,ids[c]]=np.inf
            j,i=divmod(int(change.argmin()),x.shape[1])
            if change[j,i] < -1e-9:
                r+=x[c,i]-a[j]
                ids[c,j]=i
        yield ids.copy()

def forms(x,k):
    p=x.mean(-1)
    u,v=targets(x)
    mix=(u+v).mean(0)/2
    for name,score in [('hard',p),('disagree',-p*(1-p))]:
        yield name,10,np.argsort(score,axis=1,kind='stable')[:,:k],mix
    yield 'greedy',10,greedy(x,mix,k),mix
    for name,target in [('uniform',u.mean(0)),('tilted',v.mean(0)),('frozen',mix),('edit',mix)]:
        prev=np.inf
        for step,ids in enumerate(edit(x,target,k,name=='frozen')):
            if name!='frozen':
                loss=np.square(x[np.arange(len(x))[:,None],ids].mean((0,1))-target).mean()
                assert loss<=prev+1e-12
                prev=loss
            if name=='edit' or step==10:
                yield ('random' if step==0 else name),step,ids,target

def metrics(a,b):
    i,j=np.triu_indices(len(a),1)
    ref=a[i]-a[j]
    keep=np.abs(ref)>1e-12
    order=np.sign(ref[keep])*np.sign((b[i]-b[j])[keep])
    wide=np.abs(ref[keep])>=.02
    return [(order.mean()+1)/2,(order==0).mean(),np.abs(a-b).mean(),
            (order[wide].mean()+1)/2 if wide.any() else np.nan,keep.sum()]

def run(seeds,out):
    out.mkdir(exist_ok=True)
    with (out/'scores.csv').open('w',newline='') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow('task seed builders budget method round agree ties mae wide pairs loss'.split())
        for task in URL:
            for seed in range(seeds):
                raw,ref,pool=panel(task,seed)
                print(task,seed,flush=True)
                np.savez_compressed(out/f'{task}-{seed}.npz',responses=raw.astype(bool),audit=ref,pool=pool)
                for fam in SPLITS:
                    build=np.isin(np.repeat(np.arange(6),5),fam)
                    x=raw[:,:,build]
                    for k in (2,5,10):
                        for name,step,ids,target in forms(x,k):
                            assert all(len(set(row))==k for row in ids)
                            b=raw[np.arange(10)[:,None],ids].mean((0,1))
                            loss=np.mean((b[build]-target)**2)
                            wr.writerow([task,seed,''.join(map(str,fam)),10*k,name,step,
                                         *metrics(ref[~build],b[~build]),loss])
                f.flush()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,default=12)
    parser.add_argument('--out',type=Path,default=Path('results'))
    args=parser.parse_args()
    run(args.seeds,args.out)
