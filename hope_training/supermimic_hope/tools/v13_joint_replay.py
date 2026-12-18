"""CPU-only paired PD diagnostic on eligible held-out professor references.

No actor, score or ball. The held-out final pose is a teacher target only.
The full robot starts in HOLD, with nominal PD on the other 21 joints.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import entry_replica
import numpy as np
import torch

from evaluate import from_dict
from supermimic_hope.core.trainer import FourStrokeTask, TrainCfg
from supermimic_hope.core.ft48_direct import curve

PKG = Path(__file__).resolve().parents[1]


def sample(task, count, exclude):
    data = task.professor_labels
    stream = torch.zeros(len(data), dtype=torch.bool)
    stream[task.causal.rows[task.professor_handoff[0]]] = True
    fixed = torch.arange(len(data)) < task.professor_count
    high = (task.q_pos[:,2] >= 1.25) & (task.q_pos[:,2] < 1.4)
    rng = np.random.default_rng(17)
    picks = []
    for origin, group in [('fixed', fixed), ('stream', stream)]:
        for area, band in [('high', high), ('other', ~high)]:
            for side in range(2):
                mask = group & band & (data[:,20] > 0) & (task.q_family % 2 == side)
                ids = torch.where(mask)[0].numpy()
                if exclude:
                    ids = ids[~np.isin(task.raw_bank_rows[ids], list(exclude))]
                print(origin, area, side, 'available',len(ids),flush=True)
                picks.extend((origin, area, i) for i in rng.choice(ids, min(count,len(ids)), replace=False))
    return picks


def simulate(t, sim, labels, name):
    n = len(labels)
    j = t.stroke_joints
    at = t.hold_ref
    rest = at[13+j]
    lab = labels.clone()
    if name == 'no_shoulder':
        lab[:,21] = 0.
    peak = np.zeros(n)
    peak_joint = np.zeros(n, dtype=int)
    peak_tick = np.zeros(n, dtype=int)
    at_limit = np.zeros(n, dtype=int)
    assert sim.a3.JOINTS[int(j[-1])] == 'right_wrist_yaw_joint'
    hard = np.zeros(n,bool)
    clamped = np.zeros(n,bool)
    ids = torch.arange(n)
    sim.set_state(ids, at.expand(n,-1))
    ix, iv = sim.ix['qpos'][j], sim.ix['dof'][j]
    model = sim.model
    kp, kd, lim = sim.kp[j], sim.kd[j], t.effort[j].numpy()
    qlo, qhi = t.hard_lo[j].numpy(), t.hard_hi[j].numpy()
    # Simulate each row from the first tick at/before its own announcement.
    jj = j.numpy()
    steps = torch.ceil(lab[:,20] / t.dt - 1e-5).long()
    for tick in range(int(steps.max()),0,-1):
        remaining = torch.full((n,),tick * t.dt)
        q, v = curve(lab, remaining, rest, t.soft_lo[j], t.soft_hi[j])
        ref = at.expand(n,-1).clone()
        ref[:,13+j], ref[:,44+j] = q,v
        bodies = t.kin(ref)
        gravity = t.stroke_load(*bodies[:2]) / t.policy_kp[j]
        cmd = q.clone()
        if name != 'pose_only':
            lead = .020 if name == 'flat_lead' else t.action_lead
            if name == 'yaw_flat':
                lead = t.action_lead.clone()
                lead[-1] = .020
            cmd += lead*v
            if name != 'no_gravity':
                cmd += gravity
        sat = cmd.clamp(t.soft_lo[j], t.soft_hi[j])
        clamped |= ((sat!=cmd).any(-1)&(steps>=tick)).numpy()
        ctrl = at[13:44].expand(n,-1).clone()
        ctrl[:,j] = sat
        ctrl = ctrl.numpy()
        for i in torch.where(steps>=tick)[0].tolist():
            d = sim.data[i]
            d.ctrl[:] = ctrl[i]
            if name in ('bounded', 'yaw_guard', 'guard'):
                # Diagnostic only. Cap *extra* lag advance once per control tick,
                # not the plant, the action or the reference. Never increase lead.
                baseline = (q[i] + .020*v[i] + gravity[i]).numpy()
                base = np.clip(baseline, t.soft_lo[j].numpy(), t.soft_hi[j].numpy())
                goal = d.ctrl[jj]
                eq = d.qpos[ix] + kd / kp * d.qvel[iv]
                scale = t.cfg.torque_limit_margin if name in ('yaw_guard', 'guard') else 1.
                limited = np.clip(goal, eq-scale*lim/kp, eq+scale*lim/kp)
                projected = np.clip(limited, np.minimum(base, goal), np.maximum(base, goal))
                if name == 'yaw_guard':
                    d.ctrl[jj[-1]] = projected[-1]
                else:
                    d.ctrl[jj] = projected
            for _ in range(sim.substeps):
                request = kp*(d.ctrl[jj]-d.qpos[ix]) - kd*d.qvel[iv]
                demand = np.abs(request)/lim
                joint = demand.argmax()
                if demand[joint] > peak[i]:
                    peak[i] = demand[joint]
                    peak_joint[i] = jj[joint]
                    peak_tick[i] = tick
                sim.mj.mj_step(model,d)
                at_limit[i] += int((np.abs(d.actuator_force[jj])/lim >= 1.-1e-6).any())
                hard[i] |= np.any((d.qpos[ix]<qlo)|(d.qpos[ix]>qhi))
    state = sim.state()
    assert torch.isfinite(state).all()
    return state, peak, hard, clamped, peak_joint, peak_tick, at_limit


@torch.no_grad()
def run(a):
    os.environ.update(HOPE_EXPERIMENT_TWO_PACKET="1",HOPE_COHERENT_TWO_PACKET="1",
                      HOPE_VERIFIED_TEACHER_CACHE=str(a.inputs.resolve()/'teachers'),
                      HOPE_EXPANDED_PLANNER_BANK=str(a.inputs.resolve()/'bank'))
    cfg=from_dict(TrainCfg,json.loads((PKG/'configs/ft48_v12_fresh_s17.json').read_text()))
    for k,v in json.loads((PKG/'configs/ft48_v13_teachers.json').read_text())['task'].items():
        setattr(cfg.task,k,v)
    cfg.task.planner_replay_split='heldout'
    sim = entry_replica.CpuSim(1,'cpu',contact='training',handoff=0.)
    sim.cfg = cfg.sim
    t=FourStrokeTask(sim,cfg.task,seed=17)
    exclusion = set()
    for path in a.exclude:
        with path.open() as f:
            exclusion.update(int(x["row"]) for x in csv.DictReader(f))
    picks=sample(t,a.per_group,exclusion)
    ids=torch.tensor([x[2] for x in picks])
    lab=t.professor_labels[ids]
    n=len(ids)
    sim=entry_replica.CpuSim(n,'cpu',contact='training',handoff=0.)
    j=t.stroke_joints
    signs=1.-2*(t.q_family[ids]%2)
    target=t.hold_ref.expand(n,-1).clone()
    target[:,13+j],target[:,44+j]=lab[:,:10],lab[:,10:20]
    p0,v0,r0=t.racket(t.kin(target),signs)
    entries=[]
    for name in a.variants:
        state,peak,hard,clamped,peak_joint,peak_tick,at_limit=simulate(t,sim,lab,name)
        p,v,r=t.racket(t.kin(state),signs)
        angle=torch.rad2deg((r*r0).sum(-1).clamp(-1.,1.).acos())
        distance=torch.linalg.vector_norm(p-p0,dim=-1)*100
        dv=torch.linalg.vector_norm(v-v0,dim=-1)
        print(name,n,'angle',float(angle.mean()),'cm',float(distance.mean()),'dv',float(dv.mean()),
              'limit demand',int((peak>1.000001).sum()),'hard',int(hard.sum()),flush=True)
        for i,(source,area,k) in enumerate(picks):
            entries.append(dict(source=source,area=area,row=int(t.raw_bank_rows[k]),style=int(t.q_family[k])+1,
                                height_m=float(t.q_pos[k,2]),duration=float(lab[i,20]),front=float(lab[i,21]),
                                variant=name,angle_deg=float(angle[i]),center_cm=float(distance[i]),dv_mps=float(dv[i]),
                                limit_substeps=at_limit[i],peak_ratio=peak[i],peak_joint=peak_joint[i],peak_tick=peak_tick[i],hard=int(hard[i]),clamped=int(clamped[i]),
                                shoulder_rad=float(state[i,13+j[4]]-target[i,13+j[4]]),
                                root_dz_cm=float((state[i,2]-target[i,2])*100)))
    with a.output.open('x') as f:
        w=csv.DictWriter(f,fieldnames=entries[0])
        w.writeheader()
        w.writerows(entries)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--per-group',type=int,default=48)
    p.add_argument('--exclude',type=Path,nargs='+',default=[],help='Exclude all raw IDs in a previous paired CSV')
    variants = ['pose_only','flat_lead','no_gravity','no_shoulder','full','bounded','yaw_flat','yaw_guard','guard']
    p.add_argument('--variants',nargs='+',choices=variants,default=variants)
    run(p.parse_args())
