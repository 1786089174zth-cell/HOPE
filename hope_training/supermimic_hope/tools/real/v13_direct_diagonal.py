"""Guard the corners of the 50 mm lateral/vertical tolerance circle.

The previous four oblique probes were reviewed, and remain diagnostic.
This pass uses symmetric signed guard pairs and an independent locked
randomized audit, which never enters the decision mask.
"""
from v13_direct_guard import *
import os
from itertools import product

DIAGONAL=np.array(list(product([-12,12],[-35,35],[-35,35])))

def assess(clock,eng,h,source,cache,guards,output):
    name=source.name
    with np.load(guards/name) as z:
        pick=np.flatnonzero(z['keep']); ids=z['row'][pick]
    with np.load(source) as z:
        take=np.flatnonzero(z['accepted']>=0)[pick]
        assert np.array_equal(z['row'][take],ids)
        fam=z['family'][take];lab=z['label'][take];held=z['held'][take]
    if name.startswith('fixed-'):
        split=name.split('-')[1]
        with np.load(cache/('fixed-'+split+'.npz')) as z:
            keys=z['row']; order=np.argsort(keys)
            i=order[np.searchsorted(keys[order],ids)]
            assert np.array_equal(keys[i],ids)
            q=z['q'][i];prm=z['original'][i];lead=z['notice'][i]
            home=np.full(len(ids),-.34,'f4')
    else:
        with np.load(ASSETS/name) as d:
            q=np.c_[d['pos'][take],d['incoming'][take],d['contact_offset'][take]]
            a=np.zeros((len(d['row']),6,17),'f4');a[d['available']]=d['params']
            prm=a[take,fam];lead=d['notice'][take];home=d['center'][take]
    n=len(ids)
    diag=np.full((n,2,8),-1,'i1')
    audit=np.full((n,2,6),-1,'i1')
    # A fixed seed per source row makes the test independent of process count.
    jh=np.flatnonzero(held)
    noise=np.zeros((n,6,3))
    for j in jh:
        rng=np.random.default_rng([1729,int(ids[j])])
        theta=rng.uniform(-np.pi,np.pi,6)
        r=.05*np.sqrt(rng.uniform(size=6))
        noise[j]=np.c_[rng.uniform(-.015,.015,6),r*np.cos(theta),r*np.sin(theta)]
    for y,solver in eng.items():
        clock.native=solver;clock.table_y=y
        for f in range(6):
            active=np.flatnonzero((fam==f)&(home==np.float32(y)))
            for start in range(0,len(active),640):
                a=active[start:start+640]
                g=final_grid(lab[a],h)
                for r in (0,1):
                    p=np.zeros((len(a),17)) if r else prm[a]
                    grid=g if r else clock.mesh_grids[f]
                    diag[a,r]=probes(clock,f,p,q[a],lead[a],grid,DIAGONAL)
                    sel=held[a]
                    if sel.any():
                        u=a[sel];gg=g[sel] if r else grid
                        for j in range(6):
                            ball=q[u].astype(float).copy()
                            ball[:,[9,1,2]]+=noise[u,j]
                            audit[u,r,j]=mesh(clock,f,p[sel],ball,lead[u],gg)[0]
    assert (diag>=0).all() and (audit[held]>=0).all()
    keep=acceptable(diag[:,0],diag[:,1])
    v.atomic_npz(output/name,row=ids,guard=diag,audit=audit,keep=keep)
    print(name,n,keep.sum(),flush=True)

if __name__=='__main__':
    from pathlib import Path
    import sys
    work=Path(sys.argv[1])
    data=work/'diagonal'
    data.mkdir(exist_ok=True)
    # Workers are CPU-only. Never fork a process that has initialized CUDA.
    clock,eng,h=worker(work/'build',work/'part/grid-0.npz',1)
    names=[work/'verified'/f'v12_{j:02d}.npz' for j in range(9)]
    names+=[work/'static'/f'fixed-{s}-{j}.npz' for s,n in [('heldout',5),('train',17)] for j in range(n)]
    pool=[]
    for i in range(14):
        pid=os.fork()
        if pid==0:
            for f in names[i::14]:
                if (data/f.name).exists():continue
                until=time.monotonic()+600
                while not (work/'guard'/f.name).exists() and time.monotonic()<until:time.sleep(1)
                assess(clock,eng,h,f,work/'fits',work/'guard',data)
            os._exit(0)
        pool.append(pid)
    rc=[os.waitpid(pid,0)[1] for pid in pool]
    if any(rc):raise RuntimeError(rc)
