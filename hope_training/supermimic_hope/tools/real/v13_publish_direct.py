"""Publish a separate signed-by-hash teacher overlay. Preserve the source banks."""
import argparse,json
from pathlib import Path
import numpy as np
from v13_professor import OUT,ASSETS,FT48_SHA,SEED_SHA,file_sha,v
from supermimic_hope.core.ft48_v13 import validate_probes,safe_probes

def part(root,path,sha):
    with np.load(path,allow_pickle=False) as a,np.load(root/'guard'/path.name) as b,np.load(root/'diagonal'/path.name) as c:
        if str(a['source_sha256'])!=sha:raise ValueError("Wrong part")
        fixed=path.name.startswith('fixed-')
        j=np.flatnonzero(a['accepted']>=0)
        if not np.array_equal(a['row'][j],b['row']):raise ValueError("Wrong edge tests")
        ix=np.flatnonzero(b['keep'])
        j=j[ix]
        if not np.array_equal(a['row'][j],c['row']):raise ValueError("Wrong diagonal tests")
        m=c['keep']; ix=ix[m];j=j[m]
        rows=a['row'][j]
        src=rows if fixed else a['source'][j,a['accepted'][j]]
        r=dict(row=rows,family=a['family'][j],label=a['label'][j],source=src,
               probes=a['probes'][j],edge=b['guard'][ix],diagonal=c['guard'][m])
        for k in ('probes','edge','diagonal'):
            z=r[k]
            if k!='diagonal':validate_probes(z,len(j))
            elif ((z<0)|(z>6)).any() or not safe_probes(z[:,0],z[:,1]).all():raise ValueError(k)
        return r

def publish(root,out,local=False):
    if (out/'index.json').exists():raise FileExistsError(out)
    base=ASSETS/'v12_bank.json'
    index=dict(schema=1,mode='professor',bank=file_sha(base),seed=SEED_SHA,teachers={})
    shards=json.loads(base.read_text())['files']
    sources={name:(sha,[root/'verified'/name]) for name,sha in shards.items()}
    for split,count in [('train',17),('heldout',5)]:
        paths=[root/'static'/f'fixed-{split}-{i}.npz' for i in range(count)]
        sources['fixed-'+split+'.npz']=(FT48_SHA,paths)
    allrows=[]
    for name,(sha,paths) in sources.items():
        pieces=[part(root,p,sha) for p in paths]
        if local and name in shards:
            pieces.append(part(root/'local',root/'local'/'verified'/name,sha))
        joined={k:np.concatenate([x[k] for x in pieces]) for k in pieces[0]}
        order=np.argsort(joined['row']);allrows.append(joined['row'])
        v.atomic_npz(out/name,source_sha256=sha,**{k:a[order] for k,a in joined.items()})
        index['teachers'][name]=file_sha(out/name)
        print(name,len(order))
    keys=np.concatenate(allrows)
    if len(np.unique(keys))!=len(keys):raise ValueError("Duplicate direct labels")
    if file_sha(out/'direct_stroke_seed_59000.npz')!=SEED_SHA:raise ValueError('Wrong seed')
    (out/'index.json').write_text(json.dumps(index,indent=2,sort_keys=True)+'\n')
    print('Total',len(keys),'index SHA-256',file_sha(out/'index.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--local', action='store_true')
    args=p.parse_args()
    publish(args.root,OUT,local=args.local)
