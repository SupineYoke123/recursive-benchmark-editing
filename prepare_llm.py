"""Build an aligned response matrix from the pinned public MMLU-Pro archives."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile
import numpy as np

REV='f418b116db00b065c2aea046518d8fcf74d39872'
FILES=json.loads(Path('mmlu_sources.json').read_text(encoding='utf8'))
CACHE=Path('data/mmlu')
DEST=Path('llm_results')

def valid(blob,item):
    return len(blob)==item['size'] and hashlib.sha1(
        f'blob {len(blob)}\0'.encode()+blob).hexdigest()==item['sha']

def archive(item,offline=False):
    CACHE.mkdir(parents=True,exist_ok=True)
    for suffix in ('.api','.zip'):
        path=CACHE/(item['model']+suffix)
        if path.exists() and valid(path.read_bytes(),item):
            return path
    if offline:
        raise FileNotFoundError(item['model'])
    urls=[f"https://raw.githubusercontent.com/TIGER-AI-Lab/MMLU-Pro/{REV}/{item['path']}",
          f"https://api.github.com/repos/TIGER-AI-Lab/MMLU-Pro/git/blobs/{item['sha']}"]
    for url in urls:
        try:
            request=urllib.request.Request(url,headers={'Accept':'application/vnd.github.raw+json'})
            with urllib.request.urlopen(request,timeout=90) as r:
                data=r.read()
            if valid(data,item):
                path.write_bytes(data)
                return path
        except OSError as error:
            print(error)
    raise RuntimeError('Missing or mismatched archive: '+item['model'])

def parse(item,offline):
    with zipfile.ZipFile(archive(item,offline)) as z:
        files=[p for p in z.namelist() if p.endswith('.json') and not p.startswith('__MACOSX/')]
        assert len(files)==1, files
        rows=json.loads(z.read(files[0]))
    n=len(rows)
    rows=[q for q in rows if isinstance(q,dict)]
    stems=collections.Counter(q['question'].strip() for q in rows)
    answers={}
    for q in rows:
        stem=q['question'].strip()
        if not stem or stems[stem]!=1:
            continue
        opts=tuple(q['options'])
        gold=q['answer']
        if gold!=chr(65+int(q['answer_index'])) or not 0<=int(q['answer_index'])<len(opts):
            continue
        key=(q['category'],stem,opts,gold)
        prediction=str(q['pred']).strip().upper()
        ok=len(prediction)==1 and 0<=ord(prediction)-65<len(opts)
        answers[key]=int(prediction==gold) if ok else -1
    print(item['model'],len(rows),len(answers),flush=True)
    return answers,n

def prepare(offline):
    responses=[]
    counts=[]
    for item in FILES:
        table,n=parse(item,offline)
        responses.append(table)
        counts.append(n)
    keys=sorted(set.intersection(*(set(r) for r in responses)))
    cats=np.array([k[0] for k in keys])
    assert len(set(k[1] for k in keys))==len(keys)
    assert len(set(cats))==14 and min(collections.Counter(cats).values())>60
    # Omit all prompts, options, gold labels and generated text.
    matrix=np.array([[r[k] for r in responses] for k in keys],dtype=np.int8)
    names=np.array([item['model'] for item in FILES])
    groups=np.array([item['group'] for item in FILES])
    DEST.mkdir(exist_ok=True)
    np.savez_compressed(DEST/'responses.npz',matrix=matrix,subjects=cats,names=names,groups=groups)
    with (DEST/'sources.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('group model raw eligible aligned invalid correct'.split())
        for j,item in enumerate(FILES):
            w.writerow([groups[j],names[j],counts[j],len(responses[j]),len(keys),
                        (matrix[:,j]<0).sum(),(matrix[:,j]==1).sum()])
    print('Aligned:',len(keys),'all valid:',(matrix>=0).all(1).sum(),collections.Counter(cats))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--offline',action='store_true')
    prepare(p.parse_args().offline)
