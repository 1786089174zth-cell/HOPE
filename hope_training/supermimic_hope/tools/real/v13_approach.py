"""Opt-in, offline backhand approach IK. No changes to the strike pose or strike velocity.

Optimise in the null space of the 3D strike velocity Jacobian. Early face
alignment is a design surrogate, not a guarantee of legal dynamic returns.
Only previously verified V12 rows are eligible. Do not read any test shots.
"""
from pathlib import Path
import json
import csv
import argparse

import numpy as np
import torch

from v13_teachers import engines,v
from supermimic_hope.core.ft48_v13 import ASSETS
from supermimic_hope.core.ft48_v12 import read_part

WINDOW = np.array([-5,-3,-1,0])


def sample(clock, params, family=3):
    state = clock.adapted(family,params,v.STRIKE_FRAME+WINDOW).reshape(-1,75)
    body = clock.task.kin(state)
    _,speed,normal = clock.task.racket(body,-torch.ones(len(state)))
    rate = body[2][:,clock.task.wrist].reshape(-1,4,3)
    return (normal.reshape(-1,4,3).numpy().astype(float),speed.reshape(-1,4,3)[:,-1].numpy().astype(float),
            rate[:,-1].norm(dim=1).numpy())


def run_step(clock, params, normal, speed, goal, family=3, *, yaw_weight=1.):
    # Only the seven arm rates vary. Hence the end pose is constant and
    # terminal velocity is exactly affine. A small perturbation suffices pre-strike.
    n = len(params)
    repeated = np.repeat(params,7,axis=0)
    repeated[:,10:] += np.tile(np.eye(7,dtype='f4'),(n,1))*.05
    unit,v1,_ = sample(clock,repeated,family)
    j = ((v1.reshape(n,7,3)-speed[:,None,:])/.05).transpose(0,2,1)
    d = ((unit.reshape(n,7,4,3)[:,:,:3]-normal[:,None,:3])/.05).reshape(n,7,9).transpose(0,2,1)
    proj = np.eye(7) - np.linalg.pinv(j,rcond=1e-5) @ j
    residual = (goal[:,None,:]-normal[:,:3]).reshape(n,9,1)
    if yaw_weight!=1.:
        # Penalise the horizontal tangent component symmetrically. No fixed
        # bias in the yaw target and no division by a small horizontal speed.
        t=np.column_stack((-goal[:,1],goal[:,0],np.zeros(n)))
        t/=np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1.e-6)
        weight=np.eye(3)+(yaw_weight-1)*t[:,:,None]*t[:,None,:]
        d=(weight[:,None] @ d.reshape(n,3,3,7)).reshape(n,9,7)
        residual=(weight[:,None] @ residual.reshape(n,3,3,1)).reshape(n,9,1)
    a = d @ proj
    at = a.transpose(0,2,1)
    delta = (proj @ np.linalg.solve(at @ a + .018**2*np.eye(7), at @ residual))[:,:,0]
    # Stay on the feasible segment for every 10 ms Hermite sample.
    speed0 = params[:,10:].astype(float)
    scale = np.minimum(1., 5./np.maximum(np.linalg.norm(delta,axis=1),1.e-8))
    for p,low,high in [(clock.gate_pos[family].numpy(),clock.lo.numpy()[3:],clock.hi.numpy()[3:]),
                       (clock.gate_vel[family].numpy(),-16.,16.),(None,-10.,10.)]:
        if p is None:
            start, shift = speed0[:,None],delta[:,None]
        else:
            start = p[None,:,3:10] + params[:,None,3:10]*p[None,:,10,None]+speed0[:,None]*p[None,:,11,None]
            shift = delta[:,None]*p[None,:,11,None]
        limit = np.divide(np.where(shift>0,high-start,low-start),shift,out=np.full_like(shift,np.inf),where=np.abs(shift)>1.e-7)
        scale = np.minimum(scale,limit.min((1,2))*.995)
    move = params.copy()
    move[:,10:] += scale.clip(0,1)[:,None]*delta
    return move


def angles(n,goal):
    return np.degrees(np.arccos((n * goal[:,None,:]).sum(-1).clip(-1,1)))


def improve(clock, original, cmd, questions, notice, family=3):
    goal = cmd/np.linalg.norm(cmd,axis=1,keepdims=True)
    n,vel,omega = sample(clock,original,family)
    before = angles(n,goal)
    out = original.copy()
    # Try half a step for rows rejected by the independent physics tests.
    active = np.flatnonzero(before[:,0]>15)
    updated = run_step(clock,original[active],n[active],vel[active],goal[active],family) if len(active) else None
    for factor in (1.,.5):
        if not len(active):break
        p = original[active] + factor*(updated-original[active])
        nn,vv,ww = sample(clock,p,family)
        a = angles(nn,goal[active])
        accept = ((a[:,0]+2<before[active,0]) & (a[:,1:3]<=before[active,1:3]+.25).all(1)
                  & (ww<=omega[active]+.01) & (np.linalg.norm(vv-vel[active],axis=1)<.001))
        test = active[accept]
        if len(test):
            pose,rate = clock.exact_pose(family,p[accept],questions[test],cmd[test])
            grade,_ = clock.grade(family,p[accept],questions[test],cmd[test],notice[test],pose,rate)
            accept[accept] = grade==v.PASS
            out[active[accept]]=p[accept]
        updated=updated[~accept]
        active=active[~accept]
    n2,vel2,omega2=sample(clock,out,family)
    assert np.array_equal(out[:,:10],original[:,:10])
    return out,np.column_stack((before,angles(n2,goal),omega,omega2,np.linalg.norm(vel-vel2,axis=1)))


def run(out,build,threads, family=3):
    out.mkdir(parents=True,exist_ok=False)
    clock,_,eng=engines(build,threads)
    with open(out/'audit.csv','w') as fd:
        w=csv.writer(fd)
        w.writerow('row split changed pre100 pre60 pre20 face new100 new60 new20 newface omega newomega delta_v'.split())
        for name,sha in json.loads((ASSETS/'v12_bank.json').read_text())['files'].items():
            rows=[]; params=[]
            for split in ['train','heldout']:
                d=read_part(ASSETS/name,sha,split)
                for home,engine in eng.items():
                    clock.table_y,clock.native = home,engine
                    group=np.flatnonzero((d['center']==np.float32(home)) & (d['codes'][:,0]==family))
                    for offset in range(0,len(group),384):
                        ids=group[offset:offset+384]
                        original=d['parameters'][ids,family]
                        questions=np.column_stack((d['pos'][ids],d['incoming'][ids],d['contact_offset'][ids]))
                        new,report=improve(clock,original,d['cmd'][ids],questions,d['notice'][ids],family)
                        ok=(original!=new).any(1)
                        rows.extend(d['row'][ids][ok])
                        params.extend(new[ok])
                        w.writerows((row,split,int(flag),*values) for row,flag,values in zip(d['row'][ids],ok,report))
            fd.flush()
            v.atomic_npz(out/name,row=np.array(rows,dtype='i8'),params=np.array(params,dtype='f4').reshape(-1,17),
                         family=np.full(len(rows),family,dtype='i1'),source_sha256=sha)
            print(name,len(rows),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('build',type=Path)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--style',type=int,choices=[2,4,6],default=4)
    args=parser.parse_args()
    run(args.out,args.build,args.threads,args.style-1)
