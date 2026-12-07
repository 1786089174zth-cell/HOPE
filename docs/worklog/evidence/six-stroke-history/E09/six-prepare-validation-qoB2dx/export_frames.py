from pathlib import Path
import sys, json
import numpy as np
import torch
pkg, cfgfile, output = map(Path, sys.argv[1:])
sys.path.insert(0, str(pkg))
import train
from evaluate import from_dict
from supermimic_hope.core.trainer import TrainCfg, WarpSim, FourStrokeTask
from supermimic_hope.core.task import STRIKE_FRAME
cfg=from_dict(TrainCfg,json.loads(cfgfile.read_text()))
cfg.task.planner_replay_split='heldout'
cfg.task.causal_stream_probability=1.
sim=WarpSim(192,cfg.device,cfg.sim,seed=17)
task=FourStrokeTask(sim,cfg.task,seed=17)
ids=torch.arange(sim.N,device=cfg.device)
task.reset(ids)
task.hold.zero_()
table=task.causal.pose_tables
trace_count=table.size(1)
state=sim.state()
zero=torch.zeros_like(task.q0)
blocks=[]
with torch.no_grad():
    for pose in range(table.size(0)):
        task.causal_pose.fill_(pose)
        for start in range(0,trace_count,sim.N):
            n=min(sim.N,trace_count-start)
            traces=(ids+start).clamp_max(trace_count-1)
            task.causal_id[:]=traces
            task.row[:]=task.causal.rows[traces]
            task.family[:]=task.q_family[task.row]
            task.causal_active.fill_(True)
            for tick in range(STRIKE_FRAME+1):
                task.k.fill_(tick)
                task._tape=None
                tape=task.tape()
                public=task._causal_tick()[:n]
                code=task.frame(state,zero,tape,noise=False)[:n,81]
                blocks.append(torch.stack((public[:,9],public[:,1],public[:,8],public[:,10],code),1).cpu().numpy())
np.savetxt(output,np.concatenate(blocks),fmt=['%d','%.12g','%d','%d','%d'])
print(trace_count,'flights per posture',table.size(0),'postures',sum(map(len,blocks)),'actor ticks')
