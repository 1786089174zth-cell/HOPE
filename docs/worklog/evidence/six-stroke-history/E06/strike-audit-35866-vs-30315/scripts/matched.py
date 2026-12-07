"""Evaluate two EMA policies on the same ball/plant/pose, with and without accurate advance information."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

pkg, old_ckpt, new_ckpt, out = map(Path, sys.argv[1:5])
fresh = len(sys.argv)>5
sys.path.insert(0, str(pkg))
sys.path.insert(0, str(pkg / "tools/supergate"))
import train
from evaluate import from_dict
from check_window_landing import score
from supermimic_hope.core.causal_stream import RADIUS_SLOT, LOCK_SLOT
from supermimic_hope.core.task import IDLE_TTS, STRIKE_FRAME
from supermimic_hope.core.nets import Actor
from supermimic_hope.core.trainer import FourStrokeTask, TrainCfg, WarpSim


@torch.inference_mode()
def run():
    seed, per_style = 37, 32
    worlds = per_style * 6
    payload = torch.load(new_ckpt, map_location="cpu", weights_only=False)
    cfg = from_dict(TrainCfg, payload["config"])
    cfg.task.planner_replay_split = "heldout"
    cfg.task.causal_stream_probability = 1.
    cfg.task.stand_probability = 1.
    sim = WarpSim(worlds, cfg.device, cfg.sim, seed=seed)
    task = FourStrokeTask(sim, cfg.task, seed=seed)
    actors = {}
    for iteration in (30315,35866):
        if iteration==35866:
            payload = torch.load(old_ckpt, map_location="cpu", weights_only=False)
        c = payload['config']
        model = Actor(c['frames'], c['actor_hidden'], task.active, architecture=c['actor_architecture']).to(cfg.device).eval()
        model.load_state_dict(payload['actor_ema'])
        actors[iteration] = model
        del payload
    bank = task.causal
    pose_tables = bank.pose_tables.detach().cpu().numpy()
    style = task.q_family[bank.rows].cpu().numpy()
    # Keep all initial posture bins eligible. The nominal plan in each must have
    # delivered at least .24 s before impact and locked the matching action by impact.
    rng = np.random.default_rng(seed)
    eligible = (pose_tables[:,:,12,9] > 0).all(0) & (pose_tables[:,:,0,10] == style[None,:] + 1).all(0)
    rows = []
    for f in range(6):
        ok = np.flatnonzero(eligible & (style==f))
        assert len(ok) >= per_style, (f,len(ok))
        rows.extend(rng.choice(ok, per_style, replace=False))
    idx = torch.tensor(rows,device=cfg.device)
    ids = torch.arange(worlds,device=cfg.device)
    task.reset(ids)
    initial = sim.state().clone()
    task.row[:] = bank.rows[idx]
    task.family[:] = task.q_family[task.row]
    task.causal_active.fill_(True)
    task.causal_id[:] = idx
    task.hold.zero_()
    task.notice[:] = bank.start[idx]
    task.jit_pos[:] = bank.intercept[idx] - task.q_pos[task.row]
    task.jit_vel.zero_()
    truth = bank.intercept[idx]
    velocity = task.q_vel[task.row]
    incoming = bank.incoming[idx].cpu().numpy()
    offsets = bank.contact_offset[idx]
    records = []
    raw_ids=bank.raw_rows[rows]
    leads=bank.notice_lead[idx].cpu().numpy()
    modes=('native_stream','truth_native_notice','truth_800ms')
    seen=np.ones(worlds,dtype=bool)
    valid_style=seen.copy()
    if fresh:
        with (out/'fresh_launches.csv').open() as f:
            new=list(csv.DictReader(f))
        def columns(keys):
            return np.array([[float(e[k]) for k in keys] for e in new],dtype=np.float32)
        np.testing.assert_array_equal([int(e['style']) for e in new],style[rows]+1)
        truth=torch.as_tensor(columns(['x','y','z']),device=cfg.device)
        velocity=torch.as_tensor(columns(['cmd_vx','cmd_vy','cmd_vz']),device=cfg.device)
        incoming=columns(['incoming_vx','incoming_vy','incoming_vz','spin_x','spin_y','spin_z'])
        arrival=columns(['arrival']).ravel()
        offsets=torch.as_tensor(arrival-np.rint(arrival/task.dt)*task.dt,device=cfg.device)
        raw_ids=np.array([int(e['launch_id']) for e in new])
        leads=.8-np.mod(.8-offsets.cpu().numpy(), task.dt)
        # Fix the Runner preparation-bin choice to the shared initial pose. This
        # gives both policies identical public packets, including the lock tick.
        probe_joints=initial[:,13:44][:,bank.pose_joints]
        latch_pose=(probe_joints[:,None]-bank.pose_anchors).square().sum(-1).argmin(-1).cpu().numpy()
        with np.load(out/'fresh_packet_table.npz') as rec:
            schedules_np=rec['tables'][latch_pose,np.arange(worlds)]
        schedules=torch.as_tensor(schedules_np,device=cfg.device)
        modes=('native_stream','native_fixed_label','truth_800ms')
    for mode in modes:
        for iteration, actor in actors.items():
            task.causal_pose.fill_(-1)
            sim.set_state(ids, initial)
            # Each ball uses the same stored initial conditions, physical randomization and command delay.
            action = torch.zeros_like(task.q0)
            last_cmd = task.q0.clone()
            history = None
            states, pos, speed = [], [], []
            for tick in range(STRIKE_FRAME+6):
                task.k.fill_(tick)
                task._tape = None
                state = sim.state()
                tape = task.tape().copy()
                if fresh and mode in ('native_stream','native_fixed_label'):
                    public=schedules[:,max(0,STRIKE_FRAME-tick)]
                    visible=(public[:,9]>0)
                    tape['obs_tpos']=torch.where(visible[:,None],public[:,:3],task._idle_pos)
                    tape['obs_tvel']=torch.where(visible[:,None],public[:,3:6],task._idle_vel)
                    tape['obs_tts']=torch.where(visible,(STRIKE_FRAME-tick)*task.dt+public[:,6],IDLE_TTS)
                    code = public[:,10]
                    if mode=='native_fixed_label':
                        code = torch.where(code!=0,task.family+1,0).float()
                    tape['hand_locked']=torch.where(visible,code,0.)
                    tape['forecast_radius']=torch.where(visible,public[:,7],0.)
                    tape['idle']=(~visible).float()
                if mode not in ('native_stream','native_fixed_label'):
                    actual_tts = (STRIKE_FRAME-tick)*task.dt + offsets
                    visible = tape['idle'] < .5 if mode == 'truth_native_notice' else actual_tts <= .8
                    tape['obs_tpos'] = torch.where(visible[:,None], truth, task._idle_pos)
                    tape['obs_tvel'] = torch.where(visible[:,None], velocity, task._idle_vel)
                    tape['obs_tts'] = torch.where(visible, actual_tts, IDLE_TTS)
                    if mode=='truth_800ms':
                        tape['hand_locked'] = torch.where(visible, task.family + 1, 0).float()
                        tape['forecast_radius'] = torch.zeros_like(actual_tts)
                    tape['idle'] = (~visible).float()
                obs = task.frame(state, action, tape, noise=False)
                if iteration==35866:
                    obs[:, [RADIUS_SLOT,LOCK_SLOT]] = 0.
                history = obs[:,None].repeat(1,cfg.frames,1) if history is None else torch.cat((history[:,1:],obs[:,None]),1)
                if tick>=STRIKE_FRAME-5:
                    states.append(state.cpu().numpy())
                    center, vel, _ = task.racket(task.kin(state),tape['sign'])
                    pos.append(center.cpu().numpy()); speed.append(vel.cpu().numpy())
                action = actor(history)
                cmd = task.qdes(action)
                sim.step(torch.where(task.delay[:,None],last_cmd,cmd))
                last_cmd = cmd
            off = offsets.cpu().numpy()
            pose = np.stack(states,1)
            mesh = dict(touch=np.zeros((worlds,1),bool), touch_time=np.full((worlds,1),np.nan))
            score(np.arange(-5,6)*task.dt,pose,style[rows],truth.cpu().numpy(),incoming[:,:3],incoming[:,3:],
                  np.array([0.]),1.95,mesh_result=mesh,arrival_offset=off,table_y=-.34)
            times = off/task.dt+5
            ia = np.floor(times).astype(int)
            al = (times-ia)[:, None]
            ids_np = np.arange(worlds)
            def at_contact(seq):
                vals=np.stack(seq,1)
                return (1-al)*vals[ids_np,ia] + al*vals[ids_np,ia+1]
            delta = at_contact(pos) - truth.cpu().numpy()
            dv = at_contact(speed) - velocity.cpu().numpy()
            if fresh:
                if mode in ('native_stream','native_fixed_label'):
                    seen=schedules_np[:,0,9]>0
                    valid_style=schedules_np[:,0,10]==(style[rows]+1)
                    vis=schedules_np[:,:,9]>0
                    leads=np.where(seen,60-np.argmax(vis[:,::-1],axis=1),0)*task.dt
                else:
                    seen=valid_style=np.ones(worlds,dtype=bool)
                    leads=.8-np.mod(.8-offsets.cpu().numpy(),task.dt)
            if fresh:
                actual_code=schedules_np[:,0,10].astype(int)
                final_y_code=np.take([5,3,1,2,6,4],np.searchsorted([-.58,-.44,-.275,-.12,.10],schedules_np[:,0,1]))
                if mode=='native_fixed_label':
                    valid_style=actual_code!=0
                    actual_code=np.where(valid_style,style[rows]+1,0)
                elif mode=='truth_800ms':
                    actual_code=final_y_code=style[rows]+1
                actual_code=np.where(seen,actual_code,0)
                final_y_code=np.where(seen,final_y_code,0)
            for j,index in enumerate(rows):
                records.append(dict(row=int(raw_ids[j]),style=int(style[index]+1),
                                    model=iteration,mode=mode,locked_code=int(actual_code[j]) if fresh else None,final_y_code=int(final_y_code[j]) if fresh else None,seen=int(seen[j]),correct_lock=int(valid_style[j]),contact=int(mesh['touch'][j,0]),legal=int(mesh['legal'][j,0]),
                                    error_m=np.linalg.norm(delta[j]),dx_m=delta[j,0],dy_m=delta[j,1],dz_m=delta[j,2],
                                    dv_mps=np.linalg.norm(dv[j]),first_lead_s=float(leads[j]),
                                    target_y=float(truth[j,1]),target_z=float(truth[j,2])))
            print(mode,iteration,'n',worlds,'touch',int(mesh['touch'].sum()),'legal',int(mesh['legal'].sum()),
                  'median error cm',round(100*np.median(np.linalg.norm(delta,axis=-1)),2),flush=True)
    with (out/('fresh_checkpoint_balls.csv' if fresh else 'paired_checkpoint_balls.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
run()
