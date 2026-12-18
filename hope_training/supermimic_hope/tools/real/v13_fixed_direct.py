"""Certify the actual ft48_137000 stand labels on unchanged fixed questions."""
from v13_certify_direct import *
from v13_professor import FT48_SHA
from entry_replica import CpuSim
from evaluate import from_dict
from supermimic_hope.core.trainer import TrainCfg
from supermimic_hope.core.task import FourStrokeTask

def dump(split,root):
    cfg=from_dict(TrainCfg,json.loads((v.PKG/'configs/ft48_v12_fresh_s17.json').read_text()))
    cfg.device='cpu'
    cfg.task.planner_replay_split=split
    sim=CpuSim(6,'cpu',contact='training',handoff=0.)
    sim.cfg=cfg.sim
    t=FourStrokeTask(sim,cfg.task,seed=17)
    n=t.professor_count
    rows=np.asarray(t.raw_bank_rows[:n])
    fam=t.q_family[:n].numpy()
    pair=t.teacher_pairs[torch.arange(n),fam].long()
    with np.load(FT48) as b:
        side=b['family'][rows]
        # Preserve repaired commands. Never substitute the direct family on
        # the opposite side, or a step teacher for a stand trajectory.
        ok=(pair.numpy()>0)&t.ik_supported[:n].numpy()&(side<2)&(side==fam%2)
        ok &= (t.q_pos[:n].numpy()==b['target_position_offset'][rows]).all(1)
        ok &= (t.q_vel[:n].numpy()==b['target_velocity'][rows]).all(1)
        ok &= (t.q_lead[:n].numpy()>=.16)&(t.q_lead[:n].numpy()<=1.)
        pos=t.q_pos[:n].numpy()
        print('fixed',split,n,ok.sum(),flush=True)
        v.atomic_npz(root/('fixed-'+split+'.npz'),row=rows[ok],family=fam[ok],
            original=t.teacher_params[pair].numpy()[ok],cmd=t.q_vel[:n].numpy()[ok],
            notice=t.q_lead[:n].numpy()[ok],q=np.c_[pos,t.q_vin[:n].numpy(),t.q_spin[:n].numpy(),np.zeros(n)][ok])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('build',type=Path);p.add_argument('cache',type=Path);p.add_argument('root',type=Path)
    p.add_argument('split',choices=('train','heldout'))
    p.add_argument('--parts',type=int,default=1);p.add_argument('--part',type=int,default=0)
    args=p.parse_args()
    target=args.root/('fixed-'+args.split+'.npz')
    cache=args.cache/target.name
    if args.parts>1:
        if not cache.exists() or not 0<=args.part<args.parts:raise ValueError("Prepare source first")
        target=target.with_name(f'{target.stem}-{args.part}.npz')
    if target.exists():raise FileExistsError(target)
    args.root.mkdir(parents=True,exist_ok=True)
    if not cache.exists():dump(args.split,args.cache)
    x=np.load(cache)
    clock,_,eng=engines(args.build,8 if args.parts==1 else 4)
    if args.parts>1:x={k:x[k][args.part::args.parts] for k in x.files}
    clock.table_y=-.34;clock.native=eng[-.34]
    h=Direct().hold
    if args.parts>1: v.atomic_npz(args.root/f'grid-{args.part}.npz',grids=np.stack(clock.mesh_grids))
    rows=x['row'];fams=x['family'];dur=x['notice'];q=x['q'];cmd=x['cmd'];orig=x['original']
    with np.load(FT48) as b:
        pose=h[7+C]+b['strike_q'][rows][:,C]
        rate=b['strike_dq'][rows][:,C]
    label=labels(np.c_[pose,rate],dur,h)
    n=len(rows)
    held=np.full(n,args.split=='heldout')
    metrics={}
    for f in range(6):
        use=np.flatnonzero(fams==f)
        for start in range(0,len(use),384):
            j=use[start:start+384]
            res=check(clock,f,orig[j],q[j],cmd[j],dur[j],label[j],h,held[j])
            for k,val in res.items():
                if k not in metrics:
                    metrics[k]=np.empty((n,)+val.shape[1:],dtype=val.dtype)
                metrics[k][j]=val
        print(f,len(use),sum(metrics['stage'][use]==6),flush=True)
    v.atomic_npz(target,row=rows,family=fams,held=held,label=label,accepted=np.where(metrics['stage']==6,0,-1),
                 source_sha256=FT48_SHA,**metrics)
