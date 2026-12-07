"""Align Gate3 launches to the physical racket contact and to the command seen by the policy."""
import argparse
import csv
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch


def numeric(path, fields):
    with path.open() as stream:
        first = next(csv.reader(stream))
    return np.loadtxt(path, skiprows=1, delimiter=",", usecols=[first.index(f) for f in fields], ndmin=2)


def xyz(prefix):
    return [prefix + v for v in "xyz"]


def at(time, samples, linear=True):
    # Use the last observed target. Interpolate continuously measured plant variables.
    times = samples[:, 0]
    end = np.searchsorted(times, time, side="right")
    if end == 0 or end == len(times):
        raise ValueError("Contact falls outside telemetry")
    before, after = samples[end - 1], samples[end]
    if not linear:
        return before[1:]
    a = (time - before[0]) / (after[0] - before[0])
    return (1-a)*before[1:] + a*after[1:]


def unit(v):
    return v / np.linalg.norm(v)


def plane_error(a, b):
    return np.rad2deg(np.arccos(np.clip(abs(unit(a) @ unit(b)), 0, 1)))


def analyze(folder, model, args, a3, shared, scorer):
    cfg = json.loads((folder/'run.json').read_text())
    physical = json.loads((folder/'pp_physical_ball_report.json').read_text())
    rally = json.loads((folder/'pp_rally_report.json').read_text())
    sides = {i:side for side,g in rally['physical_evidence_by_planner_side']['by_side'].items() for i in g['shot_ids']}
    launches = json.loads((folder/'pp_gate3_launch_receipt.json').read_text())['rows']
    times = np.array([r['launch_ack_wall_time_ns'] for r in launches], float)
    ids = [r['shot_id'] for r in launches]
    assert set(ids) == set(sides) == {r['shot_id'] for r in physical['rows']} and physical['trajectory_complete_count'] == 100
    plant_cols = (xyz('base_') + ['base_q'+k for k in 'wxyz'] + ['q_'+j for j in a3.JOINTS]
                  + xyz('racket_') + xyz('racket_v') + xyz('racket_w'))
    plant = numeric(folder/'pp_mujoco_plant.csv', ['wall_time_ns', *plant_cols])
    trace = numeric(folder/'pp_runner_trace.csv', ['wall_time_ns', *xyz('target_'), *xyz('target_v')])
    obs = numeric(folder/'pp_obs.csv', ['wall_time_ns', 'obs_81', 'obs_109'])
    ball = numeric(folder/'pp_ball_trajectories.csv', ['wall_time_ns','shot_id','active','racket_contact_count',
                   *list('xyz'),*xyz('v'),*xyz('w')])
    # Planner rows may use a producer flight ID unrelated to the conductor shot number.
    # Assign by physical launch times. Keep only commands published before contact.
    packet = numeric(folder/'pp_planner_debug.csv',['producer_wall_s','wire_valid','strike_deadline_wall_s',
                     *xyz('strike_'), *xyz('racket_v')])
    cmd_packets = packet[(packet[:,1]==1) & np.isfinite(packet[:,0])]
    m,d,qadr,site = shared
    def pose(t):
        state = at(t, plant)
        d.qpos[:3], d.qpos[3:7], d.qpos[qadr] = state[:3], unit(state[3:7]), state[7:38]
        mujoco.mj_kinematics(m,d)
        center, velocity, omega = state[38:41], state[41:44], state[44:47]
        return d.site_xmat[site].reshape(3,3)[:,1].copy(),center,velocity,omega,np.linalg.norm(d.site_xpos[site]-center)

    records, inputs = [], []
    for r in physical['rows']:
        i = r['shot_id']
        if len(r['racket_events']) != 1:
            continue
        e=r['racket_events'][0]
        b=ball[(ball[:,1]==i)&(ball[:,2]>0)]
        j = np.flatnonzero(b[:,3]>0)[0]
        assert j>0 and abs(b[j,0]-e['stamp_ns'])<1e4
        t=(b[j-1,0]+b[j,0])/2
        n, center,v,omega,reconstruction_error = pose(t)
        # Ball centre displacement over one logger tick is interpolated; the contact normal
        # offset, approximately one ball radius, does not affect a plane-parallel displacement.
        point=(b[j-1,4:7]+b[j,4:7])/2
        vin, spin=b[j-1,7:10],b[j-1,10:13]
        offset=point-center; surface=v+np.cross(omega,offset-n*(n@offset))
        target=at(t,trace,linear=False)
        position, cmd=target[:3],target[3:]
        pk=cmd_packets[(cmd_packets[:,0]*1e9>=times[ids.index(i)]) & (cmd_packets[:,0]*1e9<=t)]
        if not len(pk):
            raise ValueError(f'No issued command for shot {i}')
        first, last=pk[0], pk[-1]
        action,tts=at(t,obs,linear=False)
        direction=unit(cmd)
        n=n if n@direction>=0 else -n
        out=np.asarray(e['velocity_world'])
        rec=dict(model=model,shot=i,side=sides[i],legal=int(r['landing_pass']),
                 forward_contact=int(r['contact_pass']),style_code=round(action),actor_tts_s=tts,
                 plane_error_deg=plane_error(n,cmd),speed_error_mps=np.linalg.norm(v-cmd),
                 surface_speed_error_mps=np.linalg.norm(surface-cmd), actual_along_command_mps=v@direction,
                 fk_center_check_m=reconstruction_error,contact_center_offset_m=np.linalg.norm(offset),
                 sample_gap_ms=(b[j,0]-b[j-1,0])*1e-6,
                 first_notice_s=(t*1e-9-first[0]),published_commands=len(pk),
                 last_planner_clock_error_ms=(last[2]-t*1e-9)*1000)
        ref_height=0.76 # Planner debug strike_z is relative to the tabletop.
        for k,vec in dict(target=position,desired=cmd,center=center,measured=v,surface=surface,
                          face=n,ball=point,outgoing=out,first_cmd=first[6:9],final_cmd=last[6:9],
                          last_planner_target=last[3:6]+np.array([0,0,ref_height])).items():
            rec.update({k+'_'+axis:val for axis,val in zip('xyz',vec)})
        for ms in (-40,-20,20,40,60,80):
            n2,_,v2,_,_=pose(t+ms*1e6)
            rec[f'face_{ms}ms_deg']=plane_error(n2,cmd)
            rec[f'racket_{ms}ms_vx']=v2[0]
        records.append(rec)
        inputs.append((point,vin,spin,surface,n,cmd,out))
    if not inputs:
        return records
    pts,vin,spin,surface,n,cmd,observed=map(np.stack,zip(*inputs))
    wanted=cmd/np.linalg.norm(cmd,axis=1)[:,None]
    def tensor(a): return torch.as_tensor(a,dtype=torch.float64)
    for variant,vel,face in [('measured',surface,n),('speed_only',cmd,n),('face_only',surface,wanted),('speed_and_face',cmd,wanted)]:
        vo,wo=scorer.paddle_contact(tensor(vin),tensor(vel),tensor(face),tensor(spin),with_spin=True)
        xy,legal=scorer.fly(pts,vo.numpy(),wo.numpy(),1.37,-0.7625)
        for row,pred,land,ok,actual in zip(records,vo.numpy(),xy,legal,observed):
            row[f'{variant}_legal_sim']=int(ok)
            row[f'{variant}_out_vx']=pred[0]
            row[f'{variant}_landing_x']=land[0]
            if variant=='measured':
                row['replay_outgoing_error_mps']=np.linalg.norm(pred-actual)
    return records


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('pkg',type=Path)
    ap.add_argument('dest',type=Path)
    ap.add_argument('runs',nargs='+',help='label=folder')
    args=ap.parse_args()
    sys.path[:0]=[str(args.pkg),str(args.pkg/'tools/supergate')]
    import train
    from supermimic_hope import a3
    import check_window_landing as scorer
    m,_=a3.build_model()
    d=mujoco.MjData(m)
    shared=m,d,np.array([m.jnt_qposadr[m.joint(j).id] for j in a3.JOINTS]),m.site('right_racket').id
    result=[]
    for setting in args.runs:
        model,path=setting.split('=',1)
        result.extend(analyze(Path(path),model,args,a3,shared,scorer))
    with args.dest.open('w',newline='') as f:
        writer=csv.DictWriter(f,list(result[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)


if __name__=='__main__':
    main()
