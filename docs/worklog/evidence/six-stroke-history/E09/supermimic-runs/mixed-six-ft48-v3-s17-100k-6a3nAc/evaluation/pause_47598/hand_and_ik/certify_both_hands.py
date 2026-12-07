"""Independently grade two-hand IK candidates at the training clock using both physical scorers."""
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

p=argparse.ArgumentParser()
for name in ("package","config","out"):p.add_argument(name,type=Path)
args=p.parse_args()
sys.path[:0]=[str(args.package),str(args.package/"tools/supergate")]
import train
from evaluate import from_dict
from supermimic_hope.core import mixed_six
from supermimic_hope.core.trainer import TrainCfg, WarpSim
from supermimic_hope.core.task import FourStrokeTask, STRIKE_FRAME, contacted_return
from net_score import measured_score

def write(name,rows):
    with (args.out/name).open("w",newline="") as f:
        w=csv.DictWriter(f, list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)

@torch.inference_mode()
def main():
    with (args.out/"ik_search.csv").open() as f:
        searched={(int(r["row"]),int(r["family"])):int(r["source_candidates"]) for r in csv.DictReader(f)}
    with np.load(args.out/"ik_candidates.npz") as z:
        fields=dict(z)
    grouped=defaultdict(list)
    for i,raw in enumerate(fields.get("raw",())):
        grouped[int(raw),int(fields["family"][i])].append(("refit",*[fields[k][i] for k in ("delta_q","delta_dq","waist")]))
    cfg=from_dict(TrainCfg,json.loads(args.config.read_text()))
    bank,adapter,raw,taught,_,_=mixed_six.load_bank("train",True,True)
    for (rr,f) in searched:
        j=np.searchsorted(raw,rr)
        assert raw[j]==rr
        if taught[j] and int(adapter["family"][j])==f:
            grouped[rr,f].append(("existing",*(adapter[k][j] for k in ("delta_q","delta_dq","waist"))))
    worlds=len({i for i,f in searched})
    sim=WarpSim(worlds,cfg.device,cfg.sim,seed=17)
    task=FourStrokeTask(sim,cfg.task,seed=17)
    ids=torch.arange(worlds,device=cfg.device);task.reset(ids)
    task.causal_active.zero_();task.causal_pose.fill_(-1);task.entry.fill_(-1)
    task.hold.zero_();task.jit_pos.zero_();task.jit_vel.zero_()
    task.direct.zero_();task.free.zero_()
    grade=[];stamps=np.arange(-5,6)
    for f in range(6):
        max_count=max((len(v) for (_,g),v in grouped.items() if g==f),default=0)
        for rank in range(max_count):
            rows=sorted(rr for (rr,g),v in grouped.items() if g==f and len(v)>rank)
            if not rows:continue
            n=len(rows); rid=np.resize(rows,worlds);inds=np.searchsorted(task.raw_bank_rows,rid)
            assert np.all(task.raw_bank_rows[inds]==rid)
            ix=torch.as_tensor(inds,device=cfg.device)
            uniq=torch.as_tensor(inds[:n],device=cfg.device)
            task.family.fill_(f);task.row[:]=ix;task.has_teacher[uniq]=True
            task.notice[:]=torch.round(task.q_lead[ix]/task.dt)*task.dt
            candidates=[grouped[rr,f][rank] for rr in rows]
            for j,key in enumerate(("q_dq","q_ddq","waist_adapter"),1):
                val=getattr(task,key);val[uniq]=torch.as_tensor(np.stack([c[j] for c in candidates]),device=cfg.device,dtype=val.dtype)
            sign=torch.where(task.family%2==0,1.,-1.); seen=torch.zeros_like(ix,dtype=torch.bool);legal=seen.clone()
            states=[];previous=None
            for k in stamps:
                task.k.fill_(STRIKE_FRAME+int(k))
                state=task._reference()[0];states.append(state.cpu().numpy().copy())
                racket=task.racket(task.kin(state),sign)
                if previous is not None:
                    hit,landed,_=contacted_return(task.q_pos[ix],task.q_vin[ix],task.q_spin[ix],torch.full_like(task.notice,-float(k)*task.dt),previous,racket,task.dt)
                    legal |= ~seen&landed;seen|=hit
                previous=racket
            mesh=dict(touch=np.zeros((n,1),bool),touch_time=np.full((n,1),np.nan))
            aux=measured_score(stamps*task.dt,np.stack(states,1)[:n],task.family[:n].cpu().numpy(),task.q_pos[uniq].cpu().numpy(),task.q_vin[uniq].cpu().numpy(),task.q_spin[uniq].cpu().numpy(),np.zeros(1),1.95,mesh_result=mesh,arrival_offset=np.zeros(n),table_y=-.34)
            if rank == 0:
                frames=[]
                for k in range(-27,27):
                    task.k.fill_(STRIKE_FRAME+k)
                    state=task._reference()[0][:n]
                    frames.append(torch.cat((state[:,:7],state[:,13:44]),1).cpu().numpy().copy())
                np.savez_compressed(args.out/("ik_motion_"+mixed_six.NAMES[f]+".npz"),row=rows,rep=np.zeros(n,int),
                    pos=np.stack(frames,1),t_pose=np.arange(-27,27)*task.dt,hit=mesh["touch"][:,0],
                    t_hit=mesh["touch_time"][:,0],net_clear=aux["height"]>0,legal=mesh["legal"][:,0],
                    target=task.q_pos[uniq].cpu().numpy(),vin=task.q_vin[uniq].cpu().numpy(),spin=task.q_spin[uniq].cpu().numpy(),
                    point=aux["point"],vout=aux["vout"],wout=aux["wout"],notice=task.notice[:n].cpu().numpy())
            for j,rr in enumerate(rows):
                grade.append(dict(row=rr,family=f,candidate=rank,source=candidates[j][0],mesh_touch=int(mesh["touch"][j,0]),mesh_net=int(aux.get("height",np.full(n,np.nan))[j]>0),mesh_legal=int(mesh["legal"][j,0]),swept_touch=int(seen[j]),swept_legal=int(legal[j]),certified=int(bool(legal[j]) and mesh["legal"][j,0])))
    if grade:write("ik_graded_candidates.csv",grade)
    out=[]
    for (rr,f),count in sorted(searched.items()):
        row=[x for x in grade if x["row"]==rr and x["family"]==f]
        out.append(dict(row=rr,family=f,name=mixed_six.NAMES[f],source_candidates=count,graded=len(row),
            mesh_touch=sum(r["mesh_touch"] for r in row),mesh_net=sum(r["mesh_net"] for r in row),
            mesh_legal=sum(r["mesh_legal"] for r in row),swept_legal=sum(r["swept_legal"] for r in row),
            certified=sum(r["certified"] for r in row)))
    write("ik_by_row.csv",out)
    print("graded",len(grade),"certified",sum(i["certified"] for i in grade),"row/stroke pairs with certified candidates",sum(x["certified"]>0 for x in out))
main()
