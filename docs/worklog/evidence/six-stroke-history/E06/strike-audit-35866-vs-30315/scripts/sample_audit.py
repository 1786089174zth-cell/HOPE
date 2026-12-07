"""Run only the archived question generator and kinematics, with each run's own code and config."""
import sys, json
from pathlib import Path
import numpy as np
import torch
pkg, run, out = map(Path,sys.argv[1:])
sys.path.insert(0,str(pkg));sys.path.insert(0,str(pkg/'tools/supergate'))
import train
from evaluate import from_dict
from supermimic_hope.core.trainer import TrainCfg, FourStrokeTask, WarpSim

@torch.no_grad()
def main():
    cfg=from_dict(TrainCfg,json.loads((run/'config.json').read_text()))
    sim=WarpSim(512,cfg.device,cfg.sim,seed=17)
    task=FourStrokeTask(sim,cfg.task,seed=17)
    ids=torch.arange(512,device=cfg.device)
    mixed=getattr(task,'mixed_six',False)
    values={}
    for _ in range(96):
        task._new_question(ids)
        task.k.fill_(60)
        task.hold.zero_()
        task._tape=None
        if mixed and task.causal.pose_tables is not None:
            task.causal_pose[:] = (task.q0[:,None,task.causal.pose_joints]-task.causal.pose_anchors).square().sum(-1).argmin(-1)
        tape=task.tape()
        if mixed:
            stream=task.causal_active
            teacher=task.has_teacher[task.row]
            active=tape['stroke_reference']>.5
            visible=tape['idle']<.5
            lead=torch.where(stream,task.causal.notice_lead[task.causal_id],task.q_lead[task.row])
        else:
            stream=torch.zeros_like(task.direct)
            teacher=active=visible=torch.ones_like(task.direct)
            lead=task.notice
        pos,vel,normal=task.racket(task.kin(tape['ref']),tape['sign'])
        dist=(pos-tape['tpos']).norm(dim=-1)
        dv=(vel-tape['tvel']).norm(dim=-1)
        angle=torch.rad2deg(torch.acos((normal*torch.nn.functional.normalize(tape['tvel'])).sum(-1).clamp(-1,1)))
        data=dict(style=task.family+1,row=task.row,stream=stream,teacher=teacher,active=active,
                  visible=visible,lead=lead,minimum=task.T[task.family],ref_pos_err_m=dist,
                  ref_vel_err_mps=dv,ref_normal_deg=angle)
        if mixed:
            last = task._causal_tick()
            public_code=last[:,10].long()
            from_y=torch.tensor([5,3,1,2,6,4],device=cfg.device)[torch.bucketize(last[:,1].contiguous(),torch.tensor([-.58,-.44,-.275,-.12,.10],device=cfg.device))]
            data['lock_code']=torch.where(stream,public_code,task.family+1)
            data['final_y_code']=torch.where(stream,torch.where(visible,from_y,0),task.family+1)
        for k,v in data.items():values.setdefault(k,[]).append(v.detach().cpu().numpy().copy())
    np.savez_compressed(out,**{k:np.concatenate(v) for k,v in values.items()})
    if mixed:
        print('unique rows in pools',[(int(len(pool)),int((task.q_family[:task.professor_count]==f).sum())) for f,pool in enumerate(task.teacher_pools)])
        print('native unique teacher rows',[(int((task.has_teacher[task.professor_count:] & (task.q_family[task.professor_count:]==f)).sum()),
              int((task.q_family[task.professor_count:]==f).sum())) for f in range(6)])
    print('bank rows',len(task.q_family), 'mixed',mixed, 'samples',sum(len(x) for x in values['row']),flush=True)
main()
