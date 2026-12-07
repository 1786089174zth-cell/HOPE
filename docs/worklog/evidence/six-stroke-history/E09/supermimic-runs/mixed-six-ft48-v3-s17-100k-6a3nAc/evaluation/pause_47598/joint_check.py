"""Change only first visibility of the same static FT48 commands from identical settled states."""
import argparse,csv,sys
from pathlib import Path
import numpy as np
import torch
ap=argparse.ArgumentParser()
ap.add_argument('package',type=Path);ap.add_argument('checkpoint',type=Path);ap.add_argument('out',type=Path)
ap.add_argument('--joint-audit',action='store_true')
args=ap.parse_args();sys.path[:0]=[str(args.package),str(args.package/'tools/supergate')]
import train
from evaluate import from_dict
from check_window_landing import score
from supermimic_hope.core.trainer import TrainCfg,FourStrokeTask,WarpSim
from supermimic_hope.core.task import STRIKE_FRAME,contacted_return
from supermimic_hope.core.nets import Actor
@torch.inference_mode()
def run():
    with (args.out/'completed_shots.csv').open() as f: rows=list(csv.DictReader(f))
    rng=np.random.default_rng(731)
    chosen=[]
    for family in (0,2,4):
        pool=[r for r in rows if int(float(r['family']))==family and float(r['stream'])==0.]
        chosen += [int(float(pool[j]['row'])) for j in rng.choice(len(pool),128,replace=False)]
    rng.shuffle(chosen)
    payload=torch.load(args.checkpoint,map_location='cpu',mmap=True,weights_only=False)
    cfg=from_dict(TrainCfg,payload['config'])
    cfg.task.stand_probability=1.
    n=96;dev=cfg.device;dt=.02
    torch.manual_seed(731)
    sim=WarpSim(n,dev,cfg.sim,seed=731)
    task=FourStrokeTask(sim,cfg.task,seed=731)
    task.set_training_iteration(payload['iteration'])
    actor=Actor(cfg.frames,cfg.actor_hidden,task.active,architecture=cfg.actor_architecture,amp=cfg.amp).to(dev)
    actor.load_state_dict(payload['actor']);del payload
    ids=torch.arange(n,device=dev)
    output=[]
    detailed=[]
    styles=('original','at_least_600ms','at_least_800ms','original_repeat')
    for start in range(0,len(chosen),n):
        rid=np.array(chosen[start:start+n],np.int64)
        idx=np.searchsorted(task.raw_bank_rows,rid)
        np.testing.assert_array_equal(task.raw_bank_rows[idx],rid)
        idx=torch.as_tensor(idx,device=dev)
        task.reset(ids)
        task.row[:]=idx;task.family[:]=task.q_family[idx]
        task.causal_active.zero_();task.causal_pose.fill_(-1);task.jit_pos.zero_();task.jit_vel.zero_()
        task.entry.fill_(-1);task.k.zero_();task.hold.fill_(1);task.since_stand.fill_(1000)
        task._tape=None
        prev=torch.zeros_like(task.q0);qprev=task.q0.clone();hist=None
        def action(s,tape,prev,hist,qprev):
            fr=task.frame(s,prev,tape,noise=False)
            hist=fr[:,None].repeat(1,cfg.frames,1) if hist is None else torch.cat((hist[:,1:],fr[:,None]),1)
            act=actor(hist);q=task.qdes(act)
            sim.step(torch.where(task.delay[:,None],qprev,q))
            return act,hist,q
        for k in range(48):
            prev,hist,qprev=action(sim.state(),task.tape(),prev,hist,qprev)
        init=sim.state().clone();p0,h0,q0=prev.clone(),hist.clone(),qprev.clone()
        orig_leads=torch.round(task.q_lead[idx]/dt).long()
        assert (orig_leads<STRIKE_FRAME).all()
        for label,floor in zip(styles[:1] if args.joint_audit else styles,(0,30,40,0)):
            lead=orig_leads.clamp_min(floor)
            sim.set_state(ids,init);task.notice[:]=lead*dt
            prev,hist,qprev=p0.clone(),h0.clone(),q0.clone()
            hit=torch.zeros(n,device=dev,dtype=torch.bool);legal=hit.clone()
            previous=None;states=[];references=[];pd_commands=[]
            for tick in range(STRIKE_FRAME+6):
                task.k.fill_(tick);task.hold[:]=((STRIKE_FRAME-tick)>lead).long();task._tape=None
                s=sim.state();tp=task.tape()
                if STRIKE_FRAME-6<=tick:
                    racket=task.racket(task.kin(s),tp['sign'])
                    if tick>=STRIKE_FRAME-5:
                        states.append(s.cpu().numpy().copy())
                        if args.joint_audit:references.append(tp['ref'].cpu().numpy().copy())
                        h,ok,_=contacted_return(task.q_pos[idx],task.q_vin[idx],task.q_spin[idx],
                            torch.full_like(task.notice,(STRIKE_FRAME-tick)*dt),previous,racket,dt)
                        legal |= ~hit & ok;hit |= h
                    previous=racket
                    if tick==STRIKE_FRAME:
                        face=racket[2];cmd=task.q_vel[idx];want=torch.nn.functional.normalize(cmd,dim=1)
                        face_at_cross=(face*want).sum(-1).abs().clamp(0,1).acos().rad2deg().cpu().numpy()
                if tick<STRIKE_FRAME+5:
                    last_q=qprev
                    prev,hist,qprev=action(s,tp,prev,hist,qprev)
                    if args.joint_audit and tick>=STRIKE_FRAME-5:
                        pd_commands.append(torch.where(task.delay[:,None],last_q,qprev).cpu().numpy().copy())
            mesh=dict(touch=np.zeros((n,1),bool),touch_time=np.full((n,1),np.nan))
            if args.joint_audit:
                from joint_audit import inspect
                audit,mesh=inspect(np.arange(-5,6)*dt,np.stack(states,axis=1),np.stack(references,axis=1),
                    np.stack(pd_commands,axis=1),task.family.cpu().numpy(),task.q_pos[idx].cpu().numpy(),
                    task.q_vin[idx].cpu().numpy(),task.q_spin[idx].cpu().numpy(),task.q_vel[idx].cpu().numpy(),
                    rid,task.has_teacher[idx].cpu().numpy(),start)
                detailed.extend(audit)
            else:
                score(np.arange(-5,6)*dt,np.stack(states,axis=1),task.family.cpu().numpy(),task.q_pos[idx].cpu().numpy(),
                    task.q_vin[idx].cpu().numpy(),task.q_spin[idx].cpu().numpy(),np.array([0.]),1.95,
                    mesh_result=mesh,table_y=-.34)
            vals=np.column_stack((task.family.cpu().numpy(),lead.cpu().numpy()*dt,hit.cpu().numpy(),legal.cpu().numpy(),
                                  mesh['touch'][:,0],mesh['legal'][:,0],face_at_cross))
            for j,(fam,lead_s,h,ok,mh,mok,angle) in enumerate(vals):
                output.append(dict(trial=start+j,raw_row=int(rid[j]),family=int(fam),timing=label,lead_s=round(lead_s,3),
                    training_contact=int(h),training_legal=int(ok),mesh_contact=int(mh),mesh_legal=int(mok),face_error_at_cross_deg=float(angle)))
        print('paired shots',start+n,flush=True)
    if args.joint_audit:
        with (args.out/'joint_substitutions.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,list(detailed[0]),lineterminator='\n');wr.writeheader();wr.writerows(detailed)
        print('joint substitutions at',len(detailed),'independent mesh contacts',flush=True)
        return
    with (args.out/'paired_notice.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,list(output[0]),lineterminator='\n');wr.writeheader();wr.writerows(output)
    base=[r for r in output if r['timing']=='original']
    for label in styles:
        g=[r for r in output if r['timing']==label]
        assert [(r['trial'],r['raw_row']) for r in base]==[(r['trial'],r['raw_row']) for r in g]
        print(label,[(k,sum(r[k] for r in g)) for k in ('training_contact','training_legal','mesh_contact','mesh_legal')],float(np.median([r['face_error_at_cross_deg'] for r in g])),
            'gained/lost',sum(b['mesh_legal']<r['mesh_legal'] for b,r in zip(base,g)),sum(b['mesh_legal']>r['mesh_legal'] for b,r in zip(base,g)),flush=True)
run()
