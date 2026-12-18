"""Recover unsupported direct IK branches from local *training* teachers only.

Run after the global-seed stage. Each worker handles one V12 shard. All
kinematic and robustness checks are shared, including the independent audit.
"""
import os,sys,traceback
from v13_certify_direct import *
from v13_direct_guard import run
from v13_direct_diagonal import assess
from v13_publish_direct import part
from v13_professor import Direct


def recover(work,name,sha,clock,eng,solver,support):
    root=work/'local'
    original=part(work,work/'verified'/name,sha)
    with np.load(ASSETS/name) as data:
        ids,side,x,u=(data[k] for k in ('row','codes','pos','cmd'))
        side=side[:,0]%2
    fit=np.zeros((len(ids),2,24),dtype=np.float32)
    fit[:,:,20]=1.e3
    unfilled=~np.isin(ids,original['row'])
    for hand in (0,1):
        tree,poses,rows=support.data[hand]
        ix=np.flatnonzero(unfilled & (side==hand))
        dist,near=tree.query(support.key(x[ix],u[ix]),k=8)
        # No solution can have the required three neighbours otherwise.
        good=dist[:,2]<=1.5
        ix=ix[good]; near=near[good]
        seed=np.median(poses[near],axis=1)
        for alt in (0,1):
            goal=x[ix].astype(float)
            if alt:
                goal=goal-(.0336 if hand else .0204)*u[ix]/np.linalg.norm(u[ix],axis=1,keepdims=True)
            for j,p,t in zip(ix,goal,seed):
                fit[j,alt]=clock.native.direct_ik(solver.hold,p[None],u[j:j+1],t,solver.bounds,1-2*hand)[0]
    v.atomic_npz(root/'fits'/name,row=ids,source_sha256=sha,fit=fit,side=side)
    print(name,'fitted',int((fit[:,0,20]<100).sum()),flush=True)
    save(name,sha,root/'verified',root/'fits',clock,eng,support,solver.hold)
    src=root/'verified'/name
    run(clock,eng,solver.hold,src,root/'fits',root/'guard')
    assess(clock,eng,solver.hold,src,root/'fits',root/'guard',root/'diagonal')
    extra=part(root,src,sha)
    if np.intersect1d(original['row'],extra['row']).size:
        raise ValueError("Duplicate local solution")


if __name__=='__main__':
    work=Path(sys.argv[1])
    for folder in ('verified','fits','guard','diagonal'):
        (work/'local'/folder).mkdir(parents=True,exist_ok=True)
    clock,_,eng=engines(work/'build',1)
    solver=Direct();support=Support(solver.hold)
    pool=[]
    for name,sha in json.loads((ASSETS/'v12_bank.json').read_text())['files'].items():
        pid=os.fork()
        if pid==0:
            try:
                recover(work,name,sha,clock,eng,solver,support)
            except Exception:
                traceback.print_exc()
                os._exit(1)
            os._exit(0)
        pool.append(pid)
    rc=[os.waitpid(pid,0)[1] for pid in pool]
    if any(rc): raise RuntimeError(rc)
