"""Second contact guard and independent, oblique perturbations.

The original eight axis tests have been inspected. They are retained as
descriptive diagnostics only. No diagnostic or supervised code reads SuperGate.
"""
from v13_certify_direct import *
from types import SimpleNamespace
import time

# Independent guard: at 5 cm from the centre leave a ball radius to spare.
EDGE=np.array([[0,-50,0],[0,50,0],[0,0,-50],[0,0,50],[-16,0,0],[16,0,0]])
# Four distinct three-dimensional perturbations, never used for selection.
FRESH=np.array([[-11,-28,32],[11,28,-32],[-11,28,32],[11,-28,-32]])

def worker(build,grid_path,threads):
    native=v.compile_native(build.resolve())
    model=v.mujoco.MjModel.from_xml_path(str(v.a3.GATE3_XML))
    hull,mid=v.blade_outline(model)
    engines={y:native.Batch(str(v.a3.GATE3_XML),list(v.a3.JOINTS),list(C),hull,mid,threads,y)
             for y in (-.34,0.)}
    return SimpleNamespace(mesh_grids=np.load(grid_path)['grids']),engines,Direct().hold

def run(clock,eng,h,path,cache,dest):
    out=dest/path.name
    if out.exists():raise FileExistsError(out)
    with np.load(path) as z:
        take=np.flatnonzero(z['accepted']>=0)
        ids=z['row'][take];lab=z['label'][take];fam=z['family'][take];test=z['held'][take]
    n=len(take)
    if path.name.startswith('fixed-'):
        train='train' in path.name
        with np.load(cache/('fixed-train.npz' if train else 'fixed-heldout.npz')) as d:
            order=np.argsort(d['row']);i=order[np.searchsorted(d['row'][order],ids)]
            assert np.array_equal(d['row'][i],ids)
            q=d['q'][i];prm=d['original'][i];notice=d['notice'][i]
            home=np.full(n,-.34,'f4')
    else:
        with np.load(ASSETS/path.name) as d:
            assert np.array_equal(d['row'][take],ids)
            q=np.c_[d['pos'][take],d['incoming'][take],d['contact_offset'][take]]
            a=np.zeros((len(d['row']),6,17),'f4');a[d['available']]=d['params']
            prm=a[take,fam];notice=d['notice'][take];home=d['center'][take]
    guard=np.full((n,2,len(EDGE)),-1,'i1')
    fresh=np.full((n,2,len(FRESH)),-1,'i1')
    for y,solver in eng.items():
        clock.table_y=y;clock.native=solver
        for f in range(6):
            use=np.flatnonzero((fam==f)&(home==np.float32(y)))
            for start in range(0,len(use),768):
                j=use[start:start+768]
                g=final_grid(lab[j],h)
                for target,vec,sel in ((guard,EDGE,np.arange(len(j))),(fresh,FRESH,np.flatnonzero(test[j]))):
                    if not len(sel):continue
                    sub=j[sel]
                    # All proposed labels are scored, including every rejection.
                    target[sub,0]=probes(clock,f,prm[sub],q[sub],notice[sub],clock.mesh_grids[f],vec)
                    target[sub,1]=probes(clock,f,np.zeros((len(sel),17)),q[sub],notice[sub],g[sel],vec)
    assert (guard>=0).all() and (fresh[test]>=0).all()
    safe=acceptable(guard[:,0],guard[:,1])
    v.atomic_npz(out,row=ids,guard=guard,fresh=fresh,keep=safe)
    print(path.name,n,int(safe.sum()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('build','grid','cache','dest'):p.add_argument(k,type=Path)
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('parts',type=Path,nargs='+')
    args=p.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    clock,eng,h=worker(args.build,args.grid,args.threads)
    for source in args.parts:
        until=time.monotonic()+900
        while not source.exists() and time.monotonic()<until:time.sleep(2)
        run(clock,eng,h,source,args.cache,args.dest)
