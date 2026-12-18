"""Offline alternative IK for unstable *same-style* backhands.

Only public hand-latch commands set the branch preference. The terminal command and
ball are used for teacher fitting and grading, never to route the actor. This file
does not change the V12 archive. Every selected alternative must clear all gates.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from v13_teachers import engines, constrained_rates, v
from supermimic_hope.core.ft48_v13 import ASSETS, latch
from supermimic_hope.core.ft48_v12 import read_part


def fit_set(clock, seeds, f, xyz, cmd, k):
    base = clock.base[f,v.STRIKE_FRAME]
    lo = np.maximum(-v.CAP,np.asarray(v.a3.QDES_LO)[v.ADAPTED]-base[13+v.ADAPTED])
    hi = np.minimum(v.CAP,np.asarray(v.a3.QDES_HI)[v.ADAPTED]-base[13+v.ADAPTED])
    pool, tree = seeds[f]
    near = tree.query(v.features(xyz,cmd),k=k)[1].ravel()
    i = np.repeat(np.arange(len(xyz)),k)
    r = clock.native.fit_with_jacobian(base, xyz[i], cmd[i], pool[near,:10], np.stack([lo,hi]),-1,0.,0.)
    constrained_rates(r,clock,f)
    prm = r[:,:17].astype('f4')
    pose = (r[:,17]<=.04)&(r[:,18]>=.985)
    vel = r[:,19]<=.32
    return i,prm,pose,vel


def direction(clock,f,params,target):
    # Project the actual handle axis in world coordinates. Matching only the
    # face normal leaves rotation about that normal unconstrained.
    state = clock.adapted(f,params,[v.STRIKE_FRAME])[:,0]
    body = clock.task.kin(state)
    center,_,normal = clock.task.racket(body,-torch.ones(len(params)))
    wrist = (body[0][:,clock.task.wrist]-center).numpy()
    cosine = np.sum(normal.numpy()*target,1)/np.linalg.norm(target,axis=1)
    return wrist,np.degrees(np.arccos(cosine.clip(-1,1)))


def scan(d, ids, first, clock, seeds, f, count):
    start = first[ids,1:6]
    public = np.c_[np.full(len(ids),.58),start[:,:2]].astype("f4")
    _,ref,pose,vel = fit_set(clock,seeds,f,public,start[:,2:],1)
    early_ok = pose&vel&clock.check_limits(f,ref)&(np.abs(ref[:,10:]).max(1)<=10.00001)
    grip,_ = direction(clock,f,ref,start[:,2:])
    original = d["parameters"][ids,f]
    cmd = d["cmd"][ids]
    old,err = direction(clock,f,original,cmd)
    change = np.linalg.norm(old-grip,axis=1)
    # One half-handle of disagreement triggers a search. Do not force an
    # absolute wrist height: a low wrist is valid in other strike regions.
    sel = np.flatnonzero(early_ok & (change>.10))
    picked = original.copy()
    if len(sel):
        ix = ids[sel]
        i,prm,pose,vel = fit_set(clock,seeds,f,d["pos"][ix],cmd[sel],count)
        xyz = d["pos"][ix]
        questions = np.column_stack((xyz,d["incoming"][ix],d["contact_offset"][ix]))
        grade,_ = clock.grade(f,prm,questions[i],cmd[sel][i],d["notice"][ix][i],pose,vel)
        wrist,angle = direction(clock,f,prm,cmd[sel][i])
        dist = np.linalg.norm(wrist-grip[sel][i],axis=1)
        allow = (grade==v.PASS)&(dist+.03<change[sel][i])&(angle<=err[sel][i]+.25)
        cost = np.where(allow,dist,np.inf).reshape(len(sel),count)
        best = np.argmin(cost,axis=1)+np.arange(len(sel))*count
        take = allow[best]
        picked[sel[take]]=prm[best[take]]
    new,newerr = direction(clock,f,picked,cmd)
    return early_ok,grip,old,new,err,newerr,picked


def run(out,build,threads,count):
    out.mkdir(exist_ok=False,parents=True)
    clock,seeds,eng = engines(build,threads)
    writer = None
    with (out/"audit.csv").open("w",newline="") as fd:
        for name,sha in json.loads((ASSETS/"v12_bank.json").read_text())["files"].items():
            rows,styles,params = [],[],[]
            for split in ["train","heldout"]:
                d = read_part(ASSETS/name,sha,split)
                idx,first,_ = latch(d['tables'][:,0],.02)
                for home,solver in eng.items():
                    clock.table_y,clock.native = home,solver
                    for f in (1,3,5):
                        selected = np.where((d['center']==np.float32(home)) & (idx>=0) &
                                            (d['codes'][:,0]==f) & (first[:,8]<0))[0]
                        for offset in range(0,len(selected),256):
                            ids=selected[offset:offset+256]
                            ok,grip,old,new,err,newerr,pick = scan(d,ids,first,clock,seeds,f,count)
                            replaced = (pick!=d["parameters"][ids,f]).any(1)
                            for j in np.flatnonzero(replaced):
                                rows.append(d["row"][ids[j]])
                                styles.append(f)
                                params.append(pick[j])
                            for k,r in enumerate(ids):
                                obs = dict(row=d["row"][r],split=split,style=f+1,early_ok=int(ok[k]),
                                           R=-100*first[r,1],Z=100*first[r,2],early_z=100*grip[k,2],
                                           old_z=100*old[k,2],new_z=100*new[k,2],changed=int(replaced[k]),
                                           old_angle=err[k],new_angle=newerr[k])
                                if writer is None:
                                    writer=csv.DictWriter(fd,fieldnames=obs)
                                    writer.writeheader()
                                writer.writerow(obs)
            v.atomic_npz(out/name,row=np.array(rows,dtype="i8"),family=np.array(styles,dtype="i1"),
                         params=np.array(params,dtype="f4").reshape(-1,17),source_sha256=sha)
            fd.flush()
            print(name,len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("build",type=Path)
    p.add_argument("--threads",type=int,default=5)
    p.add_argument("--seeds",type=int,default=8)
    arg=p.parse_args()
    if arg.threads<1 or arg.seeds<2:
        p.error("Expected at least two seeds and one worker")
    run(arg.out,arg.build,arg.threads,arg.seeds)
