"""Check the sequence solver at perturbed arrival times and positions.

The six inner perturbations are part of fitting each teacher. Eight different
outer perturbations are only evaluated on held-out questions, after selection.
These are kinematic sweeps, not closed-loop policy scores.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from supermimic_hope.core.ft48_v13 import safe_probes as acceptable
from v13_sequence import ASSETS, BACKHANDS, engines, read_part, v, latch

# Columns are arrival offset in ms and displacement in y/z in mm.
INNER = np.array([[-8,0,0],[8,0,0],[0,-30,0],[0,30,0],[0,0,-30],[0,0,30]])
OUTER = np.array([[-14,0,0],[14,0,0],[0,-45,0],[0,45,0],[0,0,-45],[0,0,45],
                  [-10,25,25],[10,-25,-25]])


def mesh_returns(clock,f,params,questions,notice,probes):
    n,k=len(params),len(probes)
    if not n:
        return np.empty((0,k),dtype=np.int8)
    case=np.repeat(questions.astype(float),k,axis=0)
    case[:,[9,1,2]]+=np.tile(probes,(n,1))*.001
    mesh=clock.native.mesh(clock.mesh_grids[f],np.repeat(params,k,axis=0),case,-1)
    # 0 miss, 1 valid face but illegal outcome, 2 wrong side, 3 edge,
    # 4 arm / handle before face, 5 legal return, 6 pre-notice.
    code=mesh[:,0].astype(np.int8)
    code[(code==1)&(mesh[:,13]<-np.repeat(notice,k)-1.e-7)]=6
    idx=np.flatnonzero(code==1)
    for offset in range(0,len(idx),3072):
        ii=idx[offset:offset+3072]
        m=mesh[ii]
        def tensor(x):
            return torch.as_tensor(np.ascontiguousarray(x),dtype=torch.double)
        vout,wout=v.paddle_contact(tensor(m[:,4:7]),tensor(m[:,7:10]),tensor(m[:,10:13]),
                                   tensor(case[ii,6:9]),with_spin=True)
        _,legal=v.fly(m[:,1:4],vout.numpy(),wout.numpy(),1.95,clock.table_y)
        code[ii[legal]]=5
    return code.reshape(n,k)


def read_overlay(path,sha):
    with np.load(path,allow_pickle=False) as data:
        assert str(data['source_sha256'])==sha
        return {int(r):(int(f),p) for r,f,p in zip(data['row'],data['family'],data['params'])}


def run(src,dest,build,threads,start,step,wait):
    dest.mkdir(exist_ok=True,parents=True)
    clock,_,eng=engines(build,threads)
    for name,sha in list(json.loads((ASSETS/'v12_bank.json').read_text())['files'].items())[start::step]:
        until=time.monotonic()+wait
        while not (src/name).is_file() and time.monotonic()<until:
            time.sleep(2)
        candidates=read_overlay(src/name,sha)
        previous=read_overlay(ASSETS/'v13_approach'/name,sha)
        changes=[]
        with (dest/(name+'.csv')).open('x') as fd,(dest/(name+'.stress.csv')).open('x') as stress:
            w=csv.writer(fd)
            w.writerow(['row','style','split','accepted','inner_old','inner_proposal'])
            u=csv.writer(stress)
            u.writerow(['row','home','style','R','Z','changed','probes_base','probes_approach','probes_final'])
            def codes(values):
                return ''.join(map(str,values))
            for split in ('train','heldout'):
                d=read_part(ASSETS/name,sha,split)
                _,first,_=latch(d['tables'][:,0],clock.dt)
                for home,solver in eng.items():
                    clock.table_y,clock.native=home,solver
                    for f in BACKHANDS:
                        ids=np.flatnonzero((d['center']==np.float32(home))&(d['codes'][:,0]==f))
                        if not len(ids):continue
                        orig=d['parameters'][ids,f]
                        rows=d['row'][ids]
                        q=np.column_stack((d['pos'][ids],d['incoming'][ids],d['contact_offset'][ids]))
                        notice=d['notice'][ids]
                        result=orig.copy()
                        ix=np.array([j for j,r in enumerate(rows) if int(r) in candidates],int)
                        if len(ix):
                            test=[]
                            for r in rows[ix]:
                                label,p=candidates.pop(int(r))
                                if label!=f:raise ValueError('Unexpected branch ID')
                                test.append(p)
                            test=np.array(test)
                            a=mesh_returns(clock,f,orig[ix],q[ix],notice[ix],INNER)
                            b=mesh_returns(clock,f,test,q[ix],notice[ix],INNER)
                            good=acceptable(a,b)
                            result[ix[good]]=test[good]
                            for j,r in enumerate(rows[ix]):
                                w.writerow([r,f+1,split,int(good[j]),codes(a[j]),codes(b[j])])
                                if good[j]:
                                    changes.append((r,f,test[j],a[j],b[j]))
                        if split!='heldout':continue
                        # Recheck all final held-out references, including fallbacks.
                        for lo in range(0,len(rows),512):
                            part=slice(lo,lo+512)
                            cmd=d['cmd'][ids[part]]
                            pose,vel=clock.exact_pose(f,result[part],q[part],cmd)
                            grade,_=clock.grade(f,result[part],q[part],cmd,notice[part],pose,vel)
                            if not (grade==v.PASS).all():
                                raise ValueError(f"Unverified teacher {name} {np.unique(grade,return_counts=True)}")
                        baseline=mesh_returns(clock,f,orig,q,notice,OUTER)
                        def test_changed(p):
                            out=baseline.copy()
                            z=np.any(p!=orig,axis=1)
                            out[z]=mesh_returns(clock,f,p[z],q[z],notice[z],OUTER)
                            return out
                        prior=np.stack([previous.get(int(r),(f,p))[1] for r,p in zip(rows,orig)])
                        old=test_changed(prior)
                        final=test_changed(result)
                        for j,r in enumerate(rows):
                            i=ids[j]
                            u.writerow([r,home,f+1,-100*first[i,1],100*first[i,2],
                                        int((result[j]!=orig[j]).any()),codes(baseline[j]),codes(old[j]),codes(final[j])])
                        stress.flush()
                fd.flush()
                print(name,split,len(changes),flush=True)
        if candidates:raise ValueError('Unused candidate rows')
        v.atomic_npz(dest/name,row=np.array([x[0] for x in changes],dtype='i8'),
                     family=np.array([x[1] for x in changes],dtype='i1'),
                     params=np.array([x[2] for x in changes],dtype='f4').reshape(-1,17),
                     probes=np.array([x[3:] for x in changes],dtype='i1').reshape(-1,2,6),
                     source_sha256=sha)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('build',type=Path)
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--step',type=int,default=1)
    p.add_argument('--wait',type=int,default=0)
    args=p.parse_args()
    if not (args.threads>0 and 0<=args.start<args.step):p.error('Invalid worker arguments')
    run(args.src,args.dest,args.build,args.threads,args.start,args.step,args.wait)
