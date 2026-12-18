"""FT48 direct stand teacher candidates. Offline only. No evaluation-set data."""
from pathlib import Path
import argparse,json
import numpy as np
from v13_teachers import engines, v
from supermimic_hope.core.mixed_six import BASE, ASSETS, FT48, FT48_SHA
from supermimic_hope.core.ft48_v13 import file_sha

OUT=ASSETS/'v13_professor'
SEED_SHA='1918aab70a5a974ecd863c412e9f51270fcda0e913c7d076c22728f1211b5fbb'
C=v.ADAPTED
MARGINS=np.array([[.03,.03]]*3+[[.10,.10],[.28,.03],[.05,.05],[.05,.10],[.05,.05],[.05,.05],[.05,.05]])

class Direct:
    def __init__(self):
        path=OUT/'direct_stroke_seed_59000.npz'
        if file_sha(path)!=SEED_SHA or file_sha(FT48)!=FT48_SHA:
            raise ValueError("FT48 teacher or seed mismatch")
        with np.load(path,allow_pickle=False) as src:
            self.seed=np.stack([src['forehand'],src['backhand']])
        with np.load(BASE/'stand_backhand.npz') as clip:
            self.hold=np.r_[clip['body_pos_w'][0,0],clip['body_quat_w'][0,0],clip['joint_pos'][0]].astype('f4')
        self.bounds=np.stack([v.a3.QDES_LO[C]+MARGINS[:,0],v.a3.QDES_HI[C]-MARGINS[:,1]])
        self.bounds[:,:3]=self.hold[7+C[:3]]+np.array([[-1.,-.25,-.15],[1.,.25,.40]])

    def solve(self,clock,x,vv,side,shift=False):
        pt=x.astype(float)
        if shift:
            pt=pt-(.0336 if side else .0204)*vv/np.linalg.norm(vv,axis=1,keepdims=True)
        out=clock.native.direct_ik(self.hold,pt,vv,self.seed[side],self.bounds,1-2*side)
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite direct teacher")
        return out.astype('f4')

def build(work,cache,threads):
    cache.mkdir(parents=True,exist_ok=True)
    clock,_,eng=engines(work,threads)
    direct=Direct()
    # Check against qualified published rows. Only train IDs go into this check.
    with np.load(FT48,allow_pickle=False) as b:
        rng=np.random.default_rng(17)
        train=(np.arange(len(b['family']))*2654435761%2**32)%5!=0
        for side in (0,1):
            ix=rng.choice(np.flatnonzero(train & b['qualified'] & (b['family']==side)),2048,replace=False)
            a=direct.solve(clock,b['target_position_offset'][ix],b['target_velocity'][ix],side)
            error=np.abs(a[:,:10]-direct.hold[7+C]-b['strike_q'][ix][:,C]).max(1)
            print("stand",side,np.quantile(error,[.5,.9,.95,.99,1]),flush=True)
            if np.median(error)>.01:raise RuntimeError("Seeded bank parity failed")
            np.savez(cache/f'parity{side}.npz',row=ix,error=error,solution=a)
    for name,sha in json.loads((ASSETS/'v12_bank.json').read_text())['files'].items():
        if file_sha(ASSETS/name)!=sha:raise ValueError(name)
        with np.load(ASSETS/name) as d:
            rows,x,vel,sides=d['row'],d['pos'],d['cmd'],d['codes'][:,0]%2
            target=cache/name
            if target.exists():raise FileExistsError(target)
            a=np.empty((len(rows),2,24),'f4')
            for side in range(2):
                i=np.flatnonzero(sides==side)
                for shift in (0,1):a[i,shift]=direct.solve(clock,x[i],vel[i],side,shift)
            v.atomic_npz(target,source_sha256=sha,row=rows,fit=a,side=sides)
            print(name,len(a),(a[:,:,20]<=.03).sum(0),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('build',type=Path);p.add_argument('cache',type=Path)
    p.add_argument('--threads',type=int,default=12)
    args=p.parse_args()
    build(args.build,args.cache,args.threads)
